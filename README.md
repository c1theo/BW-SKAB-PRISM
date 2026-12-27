# BW-SKAB-PRISM

**Hydraulic-Electrical Conservation Physics, 5-Family Causal Cross-Sensor Normal Behavior Ensemble, and Sidak Split-Conformal Alarm Governance on Official SKAB (34 Experiments)**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
- **Website:** `https://bespokeworks.ai`
- **Preprint (Paper #233, CC-BY-4.0):** [BW_SKAB_PRISM_PREPRINT.pdf](BW_SKAB_PRISM_PREPRINT.pdf)
- **Benchmark:** Official Skoltech Anomaly Benchmark (`SKAB`, Katser & Kozitsin 2020, `waico/SKAB`, all `35/35` verbatim CSV files SHA-256 pinned in `data/manifest_skab_sha256.json`: `anomaly-free.csv` + `34` real water-circulation testbed fault experiments [`16` `valve1`, `4` `valve2`, `14` `other`], `46,806` 1-Hz rows, `129` changepoints, `23,801` strictly out-of-sample rows).

## Headline Results (All 34 Official SKAB Experiments, Strictly OOS)

| Model | Pooled F1 | Macro F1 | FAR | MAR | NAB-Std | NAB-LowFP | Mean AUROC | Lat (s) | 34-Exp F1 vs PRISM (p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW-SKAB-PRISM** | **0.8046** | **0.7667** | **33.50%** | **13.23%** | **79.22** | **61.55** | **0.8738** | **14.5** | - |
| Ablation (NBM-Only) | 0.8030 | 0.7651 | 31.68% | 14.56% | 83.70 | 70.54 | 0.8638 | 16.7 | 17W-13L (6.85e-01) |
| LOF | 0.7744 | 0.7635 | 48.68% | 10.24% | 18.78 | -62.17 | 0.7585 | 7.1 | 22W-12L (2.28e-01) |
| Causal-1D-TCN-AE | 0.7656 | 0.7391 | 34.70% | 19.40% | 25.97 | -47.13 | 0.8022 | 9.9 | 22W-12L (5.94e-02) |
| Ablation (No-CausalCUSUM) | 0.7635 | 0.6942 | 17.76% | 28.78% | 37.35 | -20.95 | 0.8305 | 14.4 | 18W-15L (4.37e-01) |
| Ablation (No-HydraulicPhysics) | 0.7626 | 0.7476 | 61.21% | 5.79% | 81.90 | 64.13 | 0.8564 | 9.9 | 22W-12L (1.96e-02) |
| PCA-T2/SPE | 0.7555 | 0.7419 | 48.20% | 14.02% | 30.33 | -39.11 | 0.7578 | 9.2 | 22W-12L (7.23e-02) |
| Raw-LightGBM-NBM | 0.7426 | 0.7143 | 39.16% | 20.97% | -1.52 | -102.74 | 0.7852 | 12.2 | 24W-10L (1.46e-02) |
| IsolationForest | 0.5318 | 0.4595 | 15.63% | 58.89% | -6.47 | -112.76 | 0.7248 | 13.2 | 29W-5L (2.76e-07) |

![BW-SKAB-PRISM Dashboard](results/bw_skab_prism_dashboard.png)

## Reproducing Offline Replay & Full Benchmark

```bash
pip install -r requirements.txt
pytest -v test_skab_op16.py
```

To re-run the entire 34-experiment benchmark from scratch:
```bash
python run_skab_prism.py
python generate_skab_report_and_plots.py
pytest -v test_skab_op16.py
```
