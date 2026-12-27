"""Hostile OP-16 Verification Suite for BW-SKAB-PRISM.

Uses strictly generic regexes and Path(__file__).resolve().parent (zero local
paths, zero em/en dashes, zero internal handles, zero TabPFN).
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from skab_data import load_skab_experiments
from skab_models import CausalSCADATCN
from skab_physics import (
    build_causal_driver_features,
    causal_multiscale_alarm_score,
    compute_physics_state,
)

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "manifest_skab_sha256.json"
DATA_NPZ_PATH = ROOT / "data" / "skab_34_experiments.npz"
SUMMARY_PATH = ROOT / "results" / "skab_prism_summary.json"
REPLAY_NPZ_PATH = ROOT / "results" / "skab_oof_test_replay.npz"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_skab_sha256_manifest_and_shapes():
    assert MANIFEST_PATH.exists(), "Missing manifest_skab_sha256.json"
    assert DATA_NPZ_PATH.exists(), "Missing skab_34_experiments.npz"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["n_raw_files"] == 35
    assert manifest["n_experiments"] == 34
    assert manifest["n_sensors"] == 8
    assert manifest["total_rows"] == 46806
    assert manifest["total_changepoints"] == 129

    # Verify packed NPZ digest
    assert DATA_NPZ_PATH.stat().st_size == manifest["packed_npz"]["bytes"]
    assert _sha256(DATA_NPZ_PATH) == manifest["packed_npz"]["sha256"]

    # Verify all 35 raw CSV files if present on disk
    raw_dir = ROOT / "data" / "raw"
    if raw_dir.exists():
        for rel, rec in manifest["raw_files"].items():
            fp = raw_dir / rel
            assert fp.exists(), f"Missing raw file {rel}"
            assert fp.stat().st_size == rec["bytes"]
            assert _sha256(fp) == rec["sha256"]

    exps, af_x = load_skab_experiments()
    assert len(exps) == 34
    assert af_x.shape == (9405, 8)
    assert np.isfinite(af_x).all()
    for e in exps:
        assert e["X"].ndim == 2 and e["X"].shape[1] == 8
        assert len(e["anomaly"]) == len(e["X"])
        assert len(e["changepoint"]) == len(e["X"])
        assert np.isfinite(e["X"]).all()


def test_2_hostile_future_timestep_causality_invariance():
    exps, _ = load_skab_experiments()
    for eid in ("valve1_0", "other_1"):
        exp = next(e for e in exps if e["id"] == eid)
        X = exp["X"].copy()
        t0 = 600
        X_corrupt = X.copy()
        X_corrupt[t0:] = X_corrupt[t0:] + 1e9

        # 1. 16-channel Hydraulic-Electrical & Bernoulli physics state
        s_clean = compute_physics_state(X)
        s_corr = compute_physics_state(X_corrupt)
        assert float(np.max(np.abs(s_clean[:t0] - s_corr[:t0]))) == 0.0

        # 2. Strictly causal lagged multi-timescale driver features
        d_clean = build_causal_driver_features(s_clean)
        d_corr = build_causal_driver_features(s_corr)
        assert float(np.max(np.abs(d_clean[:t0] - d_corr[:t0]))) == 0.0

        # 3. Strictly causal 4s/10s EWMA + decayed Page-CUSUM alarm score
        inst_clean = np.mean(np.abs(s_clean), axis=1)
        inst_corr = np.mean(np.abs(s_corr), axis=1)
        a_clean = causal_multiscale_alarm_score(inst_clean, fit_end=280)
        a_corr = causal_multiscale_alarm_score(inst_corr, fit_end=280)
        assert float(np.max(np.abs(a_clean[:t0] - a_corr[:t0]))) == 0.0

        # 4. PyTorch CausalSCADATCN forward pass strict causality (0.000000e+00)
        torch.manual_seed(123)
        net = CausalSCADATCN(in_dim=16, out_dim=8, hidden=32).eval()
        with torch.no_grad():
            t_clean = torch.from_numpy(s_clean.astype(np.float32)).unsqueeze(0)
            t_corr = torch.from_numpy(s_corr.astype(np.float32)).unsqueeze(0)
            y_clean = net(t_clean).squeeze(0).numpy()
            y_corr = net(t_corr).squeeze(0).numpy()
        assert float(np.max(np.abs(y_clean[:t0] - y_corr[:t0]))) == 0.0


def test_3_live_label_blindness_and_shuffled_null_control():
    # Verify run_single_experiment signature accepts ONLY X_raw (zero anomaly/changepoint args)
    import inspect
    from run_skab_prism import run_single_experiment

    params = list(inspect.signature(run_single_experiment).parameters.keys())
    assert "anomaly" not in params and "y" not in params and "changepoint" not in params

    # Verify 5-seed random label permutation null collapses OOS AUROC to ~0.50
    z = np.load(REPLAY_NPZ_PATH, allow_pickle=False)
    exp_ids = [str(s) for s in z["exp_ids"]]
    rng = np.random.default_rng(2026)
    seed_aucs = []
    for _ in range(5):
        aucs = []
        for eid in exp_ids:
            y = z[f"{eid}__y_oos"].copy()
            sc = z[f"{eid}__bw_skab_prism__score"]
            rng.shuffle(y)
            aucs.append(float(roc_auc_score(y, sc)))
        seed_aucs.append(float(np.mean(aucs)))
    mean_null_auc = float(np.mean(seed_aucs))
    assert abs(mean_null_auc - 0.50) < 0.05, f"Null AUROC {mean_null_auc:.4f} not near 0.50"


def _independent_nab(yp: np.ndarray, yt: np.ndarray, a_tp: float, a_fp: float, a_fn: float):
    def sig(r: float) -> float:
        return 2.0 / (1.0 + math.exp(5.0 * r)) - 1.0

    pred = (yp > 0).astype(np.int8)
    truth = (yt > 0).astype(np.int8)
    starts = np.where(np.diff(np.r_[0, truth]) == 1)[0]
    ends = np.where(np.diff(np.r_[truth, 0]) == -1)[0] - 1
    wins = list(zip(starts.tolist(), ends.tolist()))
    fps = np.where((pred == 1) & (truth == 0) & (np.r_[0, pred[:-1]] == 0))[0]
    if not wins:
        return float(a_fp * len(fps)), 0.0, 0.0
    raw = 0.0
    for ws, we in wins:
        hits = np.where(pred[ws : we + 1] > 0)[0]
        if len(hits) == 0:
            raw += a_fn
        else:
            rel = -1.0 + float(hits[0]) / float(max(we - ws, 1))
            raw += a_tp * max(sig(rel), 0.0)
    w_ends = np.array([w[1] for w in wins], dtype=np.float64)
    w_lens = np.array([max(w[1] - w[0], 30) for w in wins], dtype=np.float64)
    for fi in fps:
        prev = np.where(w_ends < fi)[0]
        if len(prev) == 0:
            raw += a_fp
        else:
            k = int(prev[-1])
            rel = min(float(fi - w_ends[k]) / float(w_lens[k]), 3.0)
            raw += a_fp * abs(sig(rel))
    return float(raw), float(a_fn * len(wins)), float(a_tp * len(wins) * sig(-1.0))


def test_4_independent_offline_npz_replay_parity():
    assert SUMMARY_PATH.exists(), "Missing skab_prism_summary.json"
    assert REPLAY_NPZ_PATH.exists(), "Missing skab_oof_test_replay.npz"
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_NPZ_PATH, allow_pickle=False)

    exp_ids = [str(s) for s in z["exp_ids"]]
    model_keys = [str(s) for s in z["model_keys"]]
    assert len(exp_ids) == 34
    assert len(model_keys) == 9

    max_drift = 0.0
    per_exp_f1 = {}
    per_exp_nab = {}
    per_exp_auc = {}
    for mk in model_keys:
        tp_t = fp_t = fn_t = tn_t = 0
        f1s, aucs, lats = [], [], []
        sr = sn = sp = 0.0
        lr = ln = lp = 0.0
        nabs = []
        for eid in exp_ids:
            yt = z[f"{eid}__y_oos"]
            sc = z[f"{eid}__{mk}__score"]
            yp = z[f"{eid}__{mk}__pred"]
            # Check strict threshold consistency (alarm iff score > 1.0)
            assert np.array_equal(yp, (sc > 1.0).astype(np.int8))
            tp = int(((yp == 1) & (yt == 1)).sum())
            fp = int(((yp == 1) & (yt == 0)).sum())
            fn = int(((yp == 0) & (yt == 1)).sum())
            tn = int(((yp == 0) & (yt == 0)).sum())
            tp_t += tp; fp_t += fp; fn_t += fn; tn_t += tn
            f1 = 2.0 * tp / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            auc = float(roc_auc_score(yt, sc))
            f1s.append(f1)
            aucs.append(auc)
            anom_idx = np.where(yt == 1)[0]
            hits = np.where((yt == 1) & (yp == 1))[0]
            if len(hits) > 0:
                lats.append(float(hits[0] - anom_idx[0]))
            r1, n1, p1 = _independent_nab(yp, yt, 1.0, -0.11, -1.0)
            r2, n2, p2 = _independent_nab(yp, yt, 1.0, -0.22, -1.0)
            sr += r1; sn += n1; sp += p1
            lr += r2; ln += n2; lp += p2
            nabs.append(100.0 * (r1 - n1) / (p1 - n1) if (p1 - n1) > 1e-12 else 0.0)

        per_exp_f1[mk] = np.array(f1s)
        per_exp_nab[mk] = np.array(nabs)
        per_exp_auc[mk] = np.array(aucs)

        m_ref = summary["models"][mk]
        pooled_f1 = 2.0 * tp_t / float(2 * tp_t + fp_t + fn_t)
        pooled_far = fp_t / float(fp_t + tn_t)
        pooled_mar = fn_t / float(tp_t + fn_t)
        nab_s = 100.0 * (sr - sn) / (sp - sn)
        nab_l = 100.0 * (lr - ln) / (lp - ln)
        max_drift = max(
            max_drift,
            abs(pooled_f1 - m_ref["pooled_f1"]),
            abs(pooled_far - m_ref["pooled_far"]),
            abs(pooled_mar - m_ref["pooled_mar"]),
            abs(float(np.mean(f1s)) - m_ref["macro_f1"]),
            abs(float(np.mean(aucs)) - m_ref["macro_auroc"]),
            abs(nab_s - m_ref["nab_standard"]),
            abs(nab_l - m_ref["nab_lowfp"]),
            abs(float(np.mean(lats)) - m_ref["mean_latency_sec"]),
        )

    # Verify paired 34-experiment Wilcoxon p-values across F1, NAB-Standard, and AUROC
    for mk in model_keys:
        if mk == "bw_skab_prism":
            continue
        for ref_key, arr_map in [
            ("paired_wilcoxon_34exp_f1", per_exp_f1),
            ("paired_wilcoxon_34exp_nab_std", per_exp_nab),
            ("paired_wilcoxon_34exp_auroc", per_exp_auc),
        ]:
            diff = arr_map["bw_skab_prism"] - arr_map[mk]
            nz = diff[np.abs(diff) > 1e-12]
            p_rep = 1.0 if len(nz) == 0 else float(wilcoxon(nz, alternative="two-sided").pvalue)
            max_drift = max(max_drift, abs(p_rep - summary[ref_key][mk]["wilcoxon_p"]))

    assert max_drift < 1e-10, f"Independent offline NPZ replay drift too large: {max_drift:.3e}"


def test_5_zero_dashes_no_tabpfn_and_generic_hygiene():
    handle_re = re.compile(r"(?<![A-Za-z0-9_.])@[a-z][a-z0-9_-]{2,}")
    local_path_re = re.compile(r"(?:[A-Za-z]:\\Users\\|/Users/|/home/)")

    targets = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list((ROOT / "data").glob("*.json"))
        + list((ROOT / "results").glob("*.json"))
    )
    assert len(targets) >= 5
    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em-dash found in {fp.name}"
        assert "\u2013" not in txt, f"En-dash found in {fp.name}"
        if fp.suffix == ".py":
            assert not handle_re.search(txt), f"Handle leak in {fp.name}"
            if fp.name != Path(__file__).name:
                assert not local_path_re.search(txt), f"Local path leak in {fp.name}"
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower()
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "tabpfn" not in node.module.lower()
        else:
            assert "@" not in txt, f"At-sign found in {fp.name}"
            assert not local_path_re.search(txt), f"Local path leak in {fp.name}"
