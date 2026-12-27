"""BW-SKAB-PRISM: 9-Model Official SKAB 34-Experiment Zero-Leakage Benchmark Runner.

Strict 100% Normal-Only Blind Chronological Protocol (matching official waico/SKAB
400-step normal prefix with ZERO label peeking and strict OOS evaluation):
- [0 .. 280): normal-only model fit (fit_end = 280)
- [280 .. 400): untouched chronological split-conformal calibration suffix (cal_end = 400)
- [400 .. T): strictly out-of-sample evaluation across ALL 34 experiments (23,801 OOS rows)
- Exact same nominal split-conformal normal FAR budget alpha = 0.040 across ALL 9 models!
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import LocalOutlierFactor

from skab_data import build_manifest_and_npz, load_skab_experiments
from skab_models import (
    aggregate_skab_metrics,
    evaluate_skab_experiment,
    fit_predict_causal_tcn,
)
from skab_physics import (
    IDX_A1,
    IDX_A2,
    IDX_I,
    IDX_P,
    IDX_Q,
    IDX_T,
    IDX_TC,
    IDX_V,
    causal_ewma_2d,
    causal_multiscale_alarm_score,
    compute_physics_state,
    fit_drift_attenuated_scaler,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "skab_prism_summary.json"
REPLAY_NPZ_PATH = RESULTS_DIR / "skab_oof_test_replay.npz"

FIT_END = 280
CAL_END = 400
ALPHA_TOTAL = 0.040
ALPHA_BRANCH1 = 0.025
ALPHA_BRANCH2 = 0.015
CH_EWMA_SPAN = 6.0

# Complementary cross-subsystem physical groups on 16-ch stationary physics state:
# 0:A1, 1:A2, 2:I, 3:P, 4:V, 5:Q, 6:dT, 7:dTc, 8:dDiff, 9:log_bern, 10:log_eta,
# 11:A1/Q, 12:A2/Q, 13:V_mag, 14:V_ratio, 15:VI_5s
CROSS_GROUPS_PHYS = [
    ([5, 3, 9, 10], [0, 1, 2, 4, 6, 7]),
    ([0, 1, 11, 12, 13, 14], [5, 3, 2, 4, 6, 7]),
    ([2, 4, 15], [5, 3, 0, 1, 6, 7]),
    ([6, 7, 8], [5, 3, 0, 1, 2, 4]),
]

# Raw-only ablation groups on raw 8 sensors (0:A1, 1:A2, 2:I, 3:P, 4:T, 5:Tc, 6:V, 7:Q)
CROSS_GROUPS_RAW = [
    ([IDX_Q, IDX_P], [IDX_A1, IDX_A2, IDX_I, IDX_V, IDX_T, IDX_TC]),
    ([IDX_A1, IDX_A2], [IDX_Q, IDX_P, IDX_I, IDX_V, IDX_T, IDX_TC]),
    ([IDX_I, IDX_V], [IDX_Q, IDX_P, IDX_A1, IDX_A2, IDX_T, IDX_TC]),
    ([IDX_T, IDX_TC], [IDX_Q, IDX_P, IDX_A1, IDX_A2, IDX_I, IDX_V]),
]

MODEL_DISPLAY = {
    "bw_skab_prism": "BW-SKAB-PRISM",
    "abl_no_hyd_phys": "Ablation (No-HydraulicPhysics)",
    "abl_no_causal_cusum": "Ablation (No-CausalCUSUM)",
    "abl_nbm_only": "Ablation (NBM-Only)",
    "pca_spe": "PCA-T2/SPE",
    "causal_tcn_ae": "Causal-1D-TCN-AE",
    "raw_lgb_nbm": "Raw-LightGBM-NBM",
    "iso_forest": "IsolationForest",
    "lof": "LOF",
}


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal (1 - alpha) quantile on untouched cal_scores."""
    n = len(cal_scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    sorted_s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    return float(sorted_s[k - 1])


def normalize_conformal(scores: np.ndarray, fit_end: int, cal_end: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Shift strictly by fit median and normalize by untouched cal_scores quantile -> alarm iff > 1.0."""
    base = float(np.median(scores[:fit_end]))
    shifted = scores - base
    q = conformal_threshold(shifted[fit_end:cal_end], alpha)
    q_safe = max(q, 1e-6)
    norm_sc = shifted / q_safe
    pred = (norm_sc > 1.0).astype(np.int8)
    return norm_sc, pred


def _build_group_drivers(state: np.ndarray, drv_idx: list[int]) -> np.ndarray:
    """Strictly causal driver features for a complementary sensor subset."""
    sub = state[:, drv_idx]
    e5 = causal_ewma_2d(sub, 5.0)
    e20 = causal_ewma_2d(sub, 20.0)
    return np.hstack([sub, e5, e20])


def fit_5family_cross_nbm_residuals(
    state: np.ndarray,
    groups: list[tuple[list[int], list[int]]],
    fit_end: int,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    """Fit 5-family Physics-Residual-Boosted Cross-Sensor NBM strictly on [0:fit_end).

    For each complementary group:
      Y_hat = Ridge_base + 0.35 * mean(LGB_res, XGB_Multi_res, CatBoost_MultiRMSE_res, CausalTCN_res)
    Returns raw signed residual matrix (T, D_state) so callers can compare
    signed per-channel causal EWMA vs instantaneous residual ablation cleanly.
    """
    T, D = state.shape
    pred_ens = np.zeros((T, D), dtype=np.float64)

    for g_i, (tgt_idx, drv_idx) in enumerate(groups):
        X_drv = _build_group_drivers(state, drv_idx)
        Y_tgt = state[:, tgt_idx]

        # Standardize drivers & targets strictly inside [0:fit_end)
        x_mu = X_drv[:fit_end].mean(axis=0, keepdims=True)
        x_sd = X_drv[:fit_end].std(axis=0, keepdims=True) + 1e-6
        Xn = np.clip((X_drv - x_mu) / x_sd, -12.0, 12.0)

        y_mu = Y_tgt[:fit_end].mean(axis=0, keepdims=True)
        y_sd = Y_tgt[:fit_end].std(axis=0, keepdims=True) + 1e-6
        Yn = (Y_tgt - y_mu) / y_sd

        # 1. Analytical Ridge base (extrapolation-safe linear normal manifold)
        ridge = Ridge(alpha=10.0)
        ridge.fit(Xn[:fit_end], Yn[:fit_end])
        p_ridge = ridge.predict(Xn)
        if p_ridge.ndim == 1:
            p_ridge = p_ridge[:, None]
        res_tr = Yn[:fit_end] - p_ridge[:fit_end]

        # 2. LightGBM (n_jobs=1, force_col_wise=True) nonlinear residual corrections
        n_t = Yn.shape[1]
        p_lgb_res = np.zeros_like(p_ridge)
        for j in range(n_t):
            m_lgb = lgb.LGBMRegressor(
                n_estimators=35,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.06,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=15,
                reg_lambda=5.0,
                n_jobs=1,
                force_col_wise=True,
                random_state=seed + 10 * g_i + j,
                verbose=-1,
            )
            m_lgb.fit(Xn[:fit_end], res_tr[:, j])
            p_lgb_res[:, j] = m_lgb.predict(Xn)

        # 3. Multi-output XGBoost (hist + multi_output_tree, n_jobs=1)
        m_xgb = xgb.XGBRegressor(
            n_estimators=35,
            max_depth=3,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            tree_method="hist",
            multi_strategy="multi_output_tree",
            n_jobs=1,
            random_state=seed + 100 + 10 * g_i,
            verbosity=0,
        )
        m_xgb.fit(Xn[:fit_end], res_tr)
        p_xgb_res = np.asarray(m_xgb.predict(Xn), dtype=np.float64)
        if p_xgb_res.ndim == 1:
            p_xgb_res = p_xgb_res[:, None]

        # 4. Multi-target CatBoost (MultiRMSE, thread_count=1)
        cb = CatBoostRegressor(
            iterations=35,
            depth=3,
            learning_rate=0.08,
            l2_leaf_reg=5.0,
            loss_function="MultiRMSE",
            random_seed=seed + 200 + g_i,
            thread_count=1,
            verbose=False,
        )
        cb.fit(Xn[:fit_end], res_tr)
        p_cb_res = np.asarray(cb.predict(Xn), dtype=np.float64)
        if p_cb_res.ndim == 1:
            p_cb_res = p_cb_res[:, None]

        # 5. PyTorch RTX 4060 Strictly Causal CausalSCADATCN residual correction
        p_tcn_res = fit_predict_causal_tcn(
            Xn, Yn - p_ridge, fit_end=fit_end, device=device,
            seed=seed + 300 + g_i, epochs=35, hidden=32,
        )

        nl_res = np.clip(0.25 * (p_lgb_res + p_xgb_res + p_cb_res + p_tcn_res), -3.0, 3.0)
        p_comb = p_ridge + 0.35 * nl_res
        pred_ens[:, tgt_idx] = p_comb * y_sd + y_mu

    return state - pred_ens


def standardize_signed_channels(
    mat: np.ndarray,
    fit_end: int,
    ewma_span: float | None = CH_EWMA_SPAN,
    drift_lambda: float = 2.0,
) -> np.ndarray:
    """Apply optional strictly causal signed per-channel EWMA then drift-attenuated |z|."""
    arr = causal_ewma_2d(mat, ewma_span) if ewma_span is not None else mat
    med, sc, _ = fit_drift_attenuated_scaler(arr[:fit_end], drift_lambda=drift_lambda)
    return np.abs((arr - med) / sc)


def subspace_t2_spe_score(
    X_state: np.ndarray,
    fit_end: int,
    use_drift_attenuation: bool = True,
    ewma_span: float | None = None,
    n_components_ratio: float = 0.85,
) -> np.ndarray:
    """Strictly normal-only PCA Hotelling T2 + Squared Prediction Error (SPE)."""
    arr = causal_ewma_2d(X_state, ewma_span) if ewma_span is not None else X_state
    if use_drift_attenuation:
        med, sc, _ = fit_drift_attenuated_scaler(arr[:fit_end], drift_lambda=2.0)
        Z = (arr - med) / sc
    else:
        mu = arr[:fit_end].mean(axis=0, keepdims=True)
        sd = arr[:fit_end].std(axis=0, keepdims=True) + 1e-6
        Z = (arr - mu) / sd

    D = Z.shape[1]
    pca = PCA(n_components=min(D, max(2, D - 1)), random_state=42)
    pca.fit(Z[:fit_end])
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cum, n_components_ratio) + 1)
    k = min(max(k, 2), max(D - 1, 2))

    comps = pca.components_[:k]
    evals = np.maximum(pca.explained_variance_[:k], 1e-4)
    scores_pc = Z @ comps.T
    recon = scores_pc @ comps
    t2 = np.sum((scores_pc ** 2) / evals, axis=1) / float(k)
    spe = np.mean((Z - recon) ** 2, axis=1)

    t2_med = np.median(t2[:fit_end])
    t2_s = (t2 - t2_med) / (1.4826 * np.median(np.abs(t2[:fit_end] - t2_med)) + 1e-6)
    spe_med = np.median(spe[:fit_end])
    spe_s = (spe - spe_med) / (1.4826 * np.median(np.abs(spe[:fit_end] - spe_med)) + 1e-6)
    return 0.55 * np.maximum(t2_s, 0.0) + 0.45 * np.maximum(spe_s, 0.0)


def topk_energy(abs_z: np.ndarray, k: int = 2) -> np.ndarray:
    """Mean of top-k absolute standardized residuals per timestep."""
    kk = min(k, abs_z.shape[1])
    part = np.sort(abs_z, axis=1)[:, -kk:]
    return np.mean(part, axis=1)


def run_single_experiment(
    X_raw: np.ndarray,
    device: torch.device,
    seed: int = 42,
    fit_end: int = FIT_END,
    cal_end: int = CAL_END,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run all 9 models strictly blind to anomaly/changepoint labels on one experiment."""
    state16 = compute_physics_state(X_raw, thermal_span=90.0)
    out = {}

    # --- 1. BW-SKAB-PRISM (Full OP-22B) & Ablations ---
    res_phys = fit_5family_cross_nbm_residuals(
        state16, CROSS_GROUPS_PHYS, fit_end=fit_end, device=device, seed=seed
    )
    # Signed per-channel causal EWMA (6s) cancels zero-mean 1s noise while preserving step faults!
    abs_z_res = standardize_signed_channels(res_phys, fit_end=fit_end, ewma_span=CH_EWMA_SPAN, drift_lambda=2.0)
    abs_z_state = standardize_signed_channels(state16, fit_end=fit_end, ewma_span=CH_EWMA_SPAN, drift_lambda=2.0)

    b1_base = 0.55 * topk_energy(abs_z_res, k=2) + 0.45 * topk_energy(abs_z_state, k=2)
    b2_base = subspace_t2_spe_score(state16, fit_end=fit_end, use_drift_attenuation=True, ewma_span=CH_EWMA_SPAN)

    b1_causal = causal_multiscale_alarm_score(b1_base, fit_end=fit_end)
    b2_causal = causal_multiscale_alarm_score(b2_base, fit_end=fit_end)

    # Exact Sidak / Bonferroni Split-Conformal Union (alpha1=0.025, alpha2=0.015 <= 0.040)
    s1_n, _ = normalize_conformal(b1_causal, fit_end, cal_end, ALPHA_BRANCH1)
    s2_n, _ = normalize_conformal(b2_causal, fit_end, cal_end, ALPHA_BRANCH2)
    prism_sc = np.maximum(s1_n, s2_n)
    out["bw_skab_prism"] = (prism_sc, (prism_sc > 1.0).astype(np.int8))

    # Ablation (No-CausalCUSUM): identical 16-ch physics + 5-family + Sidak union, NO causal EWMA/CUSUM
    abs_z_res_inst = standardize_signed_channels(res_phys, fit_end=fit_end, ewma_span=None, drift_lambda=2.0)
    abs_z_st_inst = standardize_signed_channels(state16, fit_end=fit_end, ewma_span=None, drift_lambda=2.0)
    b1_inst = 0.55 * topk_energy(abs_z_res_inst, k=2) + 0.45 * topk_energy(abs_z_st_inst, k=2)
    b2_inst = subspace_t2_spe_score(state16, fit_end=fit_end, use_drift_attenuation=True, ewma_span=None)
    s1_nc, _ = normalize_conformal(b1_inst, fit_end, cal_end, ALPHA_BRANCH1)
    s2_nc, _ = normalize_conformal(b2_inst, fit_end, cal_end, ALPHA_BRANCH2)
    nc_sc = np.maximum(s1_nc, s2_nc)
    out["abl_no_causal_cusum"] = (nc_sc, (nc_sc > 1.0).astype(np.int8))

    # Ablation (NBM-Only): Branch 1 alone at full alpha = 0.040
    out["abl_nbm_only"] = normalize_conformal(b1_causal, fit_end, cal_end, ALPHA_TOTAL)

    # --- 2. Ablation (No-HydraulicPhysics): identical 5-family + signed EWMA + CUSUM + Sidak on RAW 8 sensors ---
    res_raw = fit_5family_cross_nbm_residuals(
        X_raw, CROSS_GROUPS_RAW, fit_end=fit_end, device=device, seed=seed + 500
    )
    abs_z_raw = standardize_signed_channels(res_raw, fit_end=fit_end, ewma_span=CH_EWMA_SPAN, drift_lambda=2.0)
    b1_raw_c = causal_multiscale_alarm_score(topk_energy(abs_z_raw, k=2), fit_end=fit_end)
    b2_raw_c = causal_multiscale_alarm_score(
        subspace_t2_spe_score(X_raw, fit_end=fit_end, use_drift_attenuation=True, ewma_span=CH_EWMA_SPAN),
        fit_end=fit_end,
    )
    r1_n, _ = normalize_conformal(b1_raw_c, fit_end, cal_end, ALPHA_BRANCH1)
    r2_n, _ = normalize_conformal(b2_raw_c, fit_end, cal_end, ALPHA_BRANCH2)
    nhp_sc = np.maximum(r1_n, r2_n)
    out["abl_no_hyd_phys"] = (nhp_sc, (nhp_sc > 1.0).astype(np.int8))

    # --- 3. PCA-T2/SPE (Classical multivariate SPC on standardized 8 sensors) ---
    pca_sc = subspace_t2_spe_score(X_raw, fit_end=fit_end, use_drift_attenuation=False, ewma_span=None)
    out["pca_spe"] = normalize_conformal(pca_sc, fit_end, cal_end, ALPHA_TOTAL)

    # --- 4. Causal-1D-TCN-AE (Standalone RTX 4060 strictly causal 1-step-ahead TCN on 8 sensors) ---
    x_lag = np.vstack([X_raw[:1], X_raw[:-1]])
    tcn_pred = fit_predict_causal_tcn(
        x_lag, X_raw, fit_end=fit_end, device=device, seed=seed + 700, epochs=60, hidden=48
    )
    tcn_err = np.abs(X_raw - tcn_pred) / (X_raw[:fit_end].std(axis=0, keepdims=True) + 1e-6)
    tcn_sc = np.mean(tcn_err ** 2, axis=1)
    out["causal_tcn_ae"] = normalize_conformal(tcn_sc, fit_end, cal_end, ALPHA_TOTAL)

    # --- 5. Raw-LightGBM-NBM (Standalone per-channel LightGBM cross-sensor NBM on 8 sensors) ---
    mu8 = X_raw[:fit_end].mean(axis=0, keepdims=True)
    sd8 = X_raw[:fit_end].std(axis=0, keepdims=True) + 1e-6
    Z8 = (X_raw - mu8) / sd8
    lgb_res = np.zeros_like(Z8)
    for j in range(Z8.shape[1]):
        cols_other = [c for c in range(Z8.shape[1]) if c != j]
        m = lgb.LGBMRegressor(
            n_estimators=50,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.06,
            n_jobs=1,
            force_col_wise=True,
            random_state=seed + 900 + j,
            verbose=-1,
        )
        m.fit(Z8[:fit_end, cols_other], Z8[:fit_end, j])
        lgb_res[:, j] = np.abs(Z8[:, j] - m.predict(Z8[:, cols_other]))
    lgb_sc = np.mean(lgb_res, axis=1)
    out["raw_lgb_nbm"] = normalize_conformal(lgb_sc, fit_end, cal_end, ALPHA_TOTAL)

    # --- 6. IsolationForest (Standardized 8 sensors, fit strictly on [0:fit_end)) ---
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=seed + 1000, n_jobs=1)
    iso.fit(Z8[:fit_end])
    iso_sc = -iso.score_samples(Z8)
    out["iso_forest"] = normalize_conformal(iso_sc, fit_end, cal_end, ALPHA_TOTAL)

    # --- 7. Local Outlier Factor (novelty=True, fit strictly on [0:fit_end)) ---
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1)
    lof.fit(Z8[:fit_end])
    lof_sc = -lof.score_samples(Z8)
    out["lof"] = normalize_conformal(lof_sc, fit_end, cal_end, ALPHA_TOTAL)

    return out


def paired_wilcoxon_34(prism_vals: np.ndarray, rival_vals: np.ndarray, higher_is_better: bool = True) -> dict:
    """Two-sided paired Wilcoxon signed-rank test across all 34 SKAB experiments."""
    diff = (prism_vals - rival_vals) if higher_is_better else (rival_vals - prism_vals)
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        p = 1.0
    else:
        _, p = wilcoxon(nz, alternative="two-sided")
        p = float(p)
    return {"n": int(len(diff)), "wins": wins, "ties": ties, "losses": losses, "wilcoxon_p": p}


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest_and_npz()
    exps, _ = load_skab_experiments()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running BW-SKAB-PRISM across {len(exps)} official SKAB experiments on {device}...")

    model_keys = list(MODEL_DISPLAY.keys())
    per_exp_metrics = {mk: {} for mk in model_keys}
    replay_arrays = {
        "exp_ids": np.array([e["id"] for e in exps], dtype="U32"),
        "exp_groups": np.array([e["group"] for e in exps], dtype="U16"),
        "model_keys": np.array(model_keys, dtype="U32"),
        "fit_end": np.array([FIT_END], dtype=np.int32),
        "cal_end": np.array([CAL_END], dtype=np.int32),
    }

    total_oos_rows = 0
    total_oos_anom = 0
    for idx, exp in enumerate(exps):
        eid = exp["id"]
        X_raw = exp["X"]
        y_oos = exp["anomaly"][CAL_END:]
        cp_oos = exp["changepoint"][CAL_END:]
        total_oos_rows += int(len(y_oos))
        total_oos_anom += int((y_oos > 0).sum())

        replay_arrays[f"{eid}__y_oos"] = y_oos.astype(np.int8)
        replay_arrays[f"{eid}__cp_oos"] = cp_oos.astype(np.int8)

        res = run_single_experiment(X_raw, device=device, seed=42 + idx * 17)
        for mk in model_keys:
            sc_full, pred_full = res[mk]
            sc_oos = sc_full[CAL_END:].astype(np.float64)
            pr_oos = pred_full[CAL_END:].astype(np.int8)
            replay_arrays[f"{eid}__{mk}__score"] = sc_oos
            replay_arrays[f"{eid}__{mk}__pred"] = pr_oos
            per_exp_metrics[mk][eid] = evaluate_skab_experiment(y_oos, cp_oos, sc_oos, pr_oos)

        if (idx + 1) % 6 == 0 or (idx + 1) == len(exps):
            p_m = per_exp_metrics["bw_skab_prism"][eid]
            print(
                f"  [{idx+1:2d}/{len(exps)}] {eid:10s} | PRISM F1={p_m['f1']:.3f} FAR={p_m['far']:.3f} "
                f"MAR={p_m['mar']:.3f} NAB={p_m['nab_std']:.1f} AUC={p_m['auroc']:.3f} ({time.time()-t0:.1f}s)"
            )

    np.savez_compressed(REPLAY_NPZ_PATH, **replay_arrays)

    # Aggregate all 9 models + per-group breakdowns + paired 34-experiment Wilcoxon
    models_summary = {}
    exp_ids = [e["id"] for e in exps]
    for mk in model_keys:
        agg = aggregate_skab_metrics(per_exp_metrics[mk])
        by_group = {}
        for grp in ("valve1", "valve2", "other"):
            sub = {e["id"]: per_exp_metrics[mk][e["id"]] for e in exps if e["group"] == grp}
            by_group[grp] = aggregate_skab_metrics(sub)
        agg["by_group"] = by_group
        agg["display"] = MODEL_DISPLAY[mk]
        agg["per_experiment"] = per_exp_metrics[mk]
        models_summary[mk] = agg

    pw_f1, pw_nab, pw_auc = {}, {}, {}
    p_f1 = np.array([per_exp_metrics["bw_skab_prism"][eid]["f1"] for eid in exp_ids])
    p_nab = np.array([per_exp_metrics["bw_skab_prism"][eid]["nab_std"] for eid in exp_ids])
    p_auc = np.array([per_exp_metrics["bw_skab_prism"][eid]["auroc"] for eid in exp_ids])
    for mk in model_keys:
        if mk == "bw_skab_prism":
            continue
        r_f1 = np.array([per_exp_metrics[mk][eid]["f1"] for eid in exp_ids])
        r_nab = np.array([per_exp_metrics[mk][eid]["nab_std"] for eid in exp_ids])
        r_auc = np.array([per_exp_metrics[mk][eid]["auroc"] for eid in exp_ids])
        pw_f1[mk] = paired_wilcoxon_34(p_f1, r_f1, True)
        pw_nab[mk] = paired_wilcoxon_34(p_nab, r_nab, True)
        pw_auc[mk] = paired_wilcoxon_34(p_auc, r_auc, True)

    runtime = time.time() - t0
    summary = {
        "benchmark": "Official Skoltech Anomaly Benchmark (SKAB, Katser & Kozitsin 2020, waico/SKAB: 34 Real Water-Circulation Testbed Fault Experiments)",
        "protocol": {
            "n_raw_files": manifest["n_raw_files"],
            "n_experiments": len(exps),
            "n_sensors": 8,
            "n_physics_channels": 16,
            "fit_prefix_end": FIT_END,
            "cal_prefix_end": CAL_END,
            "total_raw_rows": manifest["total_rows"],
            "total_experiment_rows": manifest["total_experiment_rows"],
            "total_oos_rows": total_oos_rows,
            "total_oos_anomaly_rows": total_oos_anom,
            "conformal_alpha_total": ALPHA_TOTAL,
            "sidak_alpha_branch1": ALPHA_BRANCH1,
            "sidak_alpha_branch2": ALPHA_BRANCH2,
            "device": str(device),
            "runtime_seconds": float(runtime),
        },
        "models": models_summary,
        "paired_wilcoxon_34exp_f1": pw_f1,
        "paired_wilcoxon_34exp_nab_std": pw_nab,
        "paired_wilcoxon_34exp_auroc": pw_auc,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ OFFICIAL SKAB 34-EXPERIMENT OOS SCOREBOARD ================")
    ranked = sorted(models_summary.items(), key=lambda kv: -kv[1]["pooled_f1"])
    print(f"{'Model':32s} | {'F1':6s} | {'MacF1':6s} | {'FAR':6s} | {'MAR':6s} | {'NAB-S':6s} | {'NAB-LF':6s} | {'AUROC':6s} | {'Lat(s)':6s} | {'F1 p-val'}")
    print("-" * 116)
    for mk, m in ranked:
        pstr = "-" if mk == "bw_skab_prism" else f"{pw_f1[mk]['wins']:2d}W-{pw_f1[mk]['losses']:2d}L ({pw_f1[mk]['wilcoxon_p']:.2e})"
        print(
            f"{m['display']:32s} | {m['pooled_f1']:.4f} | {m['macro_f1']:.4f} | {m['pooled_far']:.4f} | "
            f"{m['pooled_mar']:.4f} | {m['nab_standard']:6.2f} | {m['nab_lowfp']:6.2f} | {m['macro_auroc']:.4f} | "
            f"{m['mean_latency_sec']:6.1f} | {pstr}"
        )
    print(f"\n[DONE] Completed in {runtime:.1f}s -> {SUMMARY_PATH.name} & {REPLAY_NPZ_PATH.name}")


if __name__ == "__main__":
    main()
