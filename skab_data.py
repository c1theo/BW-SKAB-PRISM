"""Official Skoltech Anomaly Benchmark (SKAB) Data Loader & SHA-256 Manifest Builder.

Pins all 35 verbatim official CSV files from waico/SKAB (anomaly-free.csv + 34
industrial water-circulation testbed fault experiments across valve1 [16],
valve2 [4], and other [14]) into data/manifest_skab_sha256.json and packs them
into data/skab_34_experiments.npz with zero local paths.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest_skab_sha256.json"
NPZ_PATH = DATA_DIR / "skab_34_experiments.npz"

SENSOR_COLS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

GROUPS = ("valve1", "valve2", "other")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest_and_npz() -> dict:
    """Verify all 35 official SKAB CSV files, pin SHA-256 manifest, and pack NPZ."""
    raw_records = {}
    arrays = {}
    exp_ids = []
    exp_groups = []
    total_rows = 0
    total_anom_rows = 0
    total_cps = 0

    # 1. Anomaly-free baseline file
    af_path = RAW_DIR / "anomaly-free" / "anomaly-free.csv"
    if not af_path.exists():
        raise FileNotFoundError(f"Missing official SKAB file: {af_path}")
    af_df = pd.read_csv(af_path, sep=";")
    if list(af_df.columns) != ["datetime"] + SENSOR_COLS:
        raise ValueError(f"Unexpected columns in anomaly-free.csv: {list(af_df.columns)}")
    af_x = af_df[SENSOR_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(af_x).all():
        raise ValueError("Non-finite values in anomaly-free.csv")
    raw_records["anomaly-free/anomaly-free.csv"] = {
        "bytes": af_path.stat().st_size,
        "sha256": sha256_file(af_path),
        "rows": int(len(af_df)),
        "group": "anomaly-free",
        "n_anomaly": 0,
        "n_changepoint": 0,
    }
    arrays["anomaly_free_X"] = af_x
    total_rows += int(len(af_df))

    # 2. All 34 real fault experiments sorted deterministically by (group, numeric id)
    for grp in GROUPS:
        grp_dir = RAW_DIR / grp
        csvs = sorted(grp_dir.glob("*.csv"), key=lambda p: int(p.stem))
        for p in csvs:
            rel = f"{grp}/{p.name}"
            df = pd.read_csv(p, sep=";")
            expected_cols = ["datetime"] + SENSOR_COLS + ["anomaly", "changepoint"]
            if list(df.columns) != expected_cols:
                raise ValueError(f"Unexpected columns in {rel}: {list(df.columns)}")
            x = df[SENSOR_COLS].to_numpy(dtype=np.float64)
            a = df["anomaly"].to_numpy(dtype=np.int8)
            cp = df["changepoint"].to_numpy(dtype=np.int8)
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite values in {rel}")
            eid = f"{grp}_{p.stem}"
            exp_ids.append(eid)
            exp_groups.append(grp)
            arrays[f"{eid}__X"] = x
            arrays[f"{eid}__anomaly"] = a
            arrays[f"{eid}__changepoint"] = cp
            n_a = int((a > 0).sum())
            n_cp = int((cp > 0).sum())
            raw_records[rel] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "rows": int(len(df)),
                "group": grp,
                "n_anomaly": n_a,
                "n_changepoint": n_cp,
            }
            total_rows += int(len(df))
            total_anom_rows += n_a
            total_cps += n_cp

    if len(exp_ids) != 34:
        raise ValueError(f"Expected 34 fault experiments, found {len(exp_ids)}")

    arrays["exp_ids"] = np.array(exp_ids, dtype="U32")
    arrays["exp_groups"] = np.array(exp_groups, dtype="U16")
    arrays["sensor_cols"] = np.array(SENSOR_COLS, dtype="U32")

    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ_PATH, **arrays)
    npz_sha = sha256_file(NPZ_PATH)

    manifest = {
        "benchmark": "Skoltech Anomaly Benchmark (SKAB, Katser & Kozitsin 2020, waico/SKAB)",
        "source_repo": "https://github.com/waico/SKAB",
        "n_raw_files": len(raw_records),
        "n_experiments": len(exp_ids),
        "n_sensors": len(SENSOR_COLS),
        "sensor_cols": SENSOR_COLS,
        "total_rows": total_rows,
        "total_experiment_rows": total_rows - int(len(af_df)),
        "total_anomaly_rows": total_anom_rows,
        "total_changepoints": total_cps,
        "packed_npz": {
            "path": "data/skab_34_experiments.npz",
            "bytes": NPZ_PATH.stat().st_size,
            "sha256": npz_sha,
        },
        "raw_files": raw_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_skab_experiments() -> tuple[list[dict], np.ndarray]:
    """Load all 34 SKAB fault experiments + anomaly-free baseline from packed NPZ."""
    if not NPZ_PATH.exists():
        build_manifest_and_npz()
    z = np.load(NPZ_PATH, allow_pickle=False)
    exp_ids = [str(s) for s in z["exp_ids"]]
    exp_groups = [str(s) for s in z["exp_groups"]]
    exps = []
    for eid, grp in zip(exp_ids, exp_groups):
        exps.append({
            "id": eid,
            "group": grp,
            "X": z[f"{eid}__X"].astype(np.float64),
            "anomaly": z[f"{eid}__anomaly"].astype(np.int8),
            "changepoint": z[f"{eid}__changepoint"].astype(np.int8),
        })
    af_x = z["anomaly_free_X"].astype(np.float64)
    return exps, af_x


if __name__ == "__main__":
    m = build_manifest_and_npz()
    print(
        f"[DONE] Pinned {m['n_raw_files']} official SKAB CSVs ({m['n_experiments']} experiments, "
        f"{m['total_rows']:,d} rows, {m['total_changepoints']} changepoints) -> "
        f"{NPZ_PATH.name} ({m['packed_npz']['bytes']:,d} B, sha256={m['packed_npz']['sha256'][:16]}...)"
    )
