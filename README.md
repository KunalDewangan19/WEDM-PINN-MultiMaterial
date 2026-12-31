# Multi-Material Electro-Thermal Physics-Informed Neural Network (PINN) for Wire Electrical Discharge Machining (WEDM)

A reproducible Scientific Machine Learning (SciML) pipeline unifying **five peer-reviewed engineering alloy datasets** (`n = 99`, with complete `Source DOI` provenance), a **corrected evaporative-cooled 2D axisymmetric single-spark heat-conduction PDE solver**, **continuous PyTorch autograd PDE-PINN verification**, a **multi-task hybrid PINN** with exact chain-rule monotonicity and hard geometric boundary compliance, **six-model statistical benchmarking**, **90% cross-conformal uncertainty quantification**, **collinearity-aware grouped coalition SHAP**, and **exact Shannon-entropy-weighted TOPSIS Pareto optimization**.

![Graphical Abstract](results/figures/Graphical_Abstract.png)

## Key Quantitative Results

| Metric / Benchmark | Result |
| :--- | :--- |
| Dataset Scope | `n = 99` verbatim peer-reviewed runs, 5 alloys, 217× MRR span (`0.204–44.242 mm³/min`) |
| Continuous 2D PDE-PINN vs. FD (`Ti-6Al-4V`, `t = 20 µs`) | `R² = 0.9984`, `MAE = 11.7 K`, `Rel. L₂ = 3.39%` |
| Full-Fit 3-Seed Ensemble PINN (`n = 99`) | MRR `R² = 0.9705` \| `Ra` `R² = 0.9488` \| `KW` `R² = 0.9144` |
| 5-Fold Stratified CV PINN (3-Seed Ensemble) | MRR `R² = 0.9140` \| `Ra` `R² = 0.8318` \| **`KW` `R² = 0.8092` (`MAPE = 4.09%`, #1 of 6 models)** |
| Physical Consistency Audit (`+10%` coupled perturbation) | **PINN: `96.3%`** (`100%` `KW > dw`, `99.6%` MRR & `Ra` mono., `98.8%` `KW` mono.) vs. RF: `80.5%`, XGB: `89.5%` |
| Zero-Shot LOAO Kerf Boundary (`KW > dw`) | **PINN: `100.0%` across all 5 alloys** vs. ANN-MLP: `0.0%` on Nimonic 263 & Mg-4Li-0.5Sr |
| 90% Cross-Conformal Prediction Coverage | MRR: `90.91%` \| `Ra`: `91.92%` \| `KW`: `90.91%` |
| Exact Equal-Weight TOPSIS (`Ti-6Al-4V`) | `MRR = 4.613 mm³/min` (+15.1% vs. best exp.), `Ra = 1.666 µm`, `KW = 0.2413 mm` |

## Repository Structure

```text
.
├── wedm_pinn_multimaterial.py      # Standalone reproducible end-to-end Python pipeline
├── WEDM-MultiMaterial-Dataset.csv  # Harmonized n = 99 dataset WITH Source DOI provenance
├── requirements.txt                # Python package dependencies
├── CITATION.cff                    # Machine-readable citation metadata
├── LICENSE                         # MIT License
├── .gitignore
└── results/
    ├── figures/                    # 16 publication-grade 300-DPI PNG figures + Graphical Abstract
    ├── animations/                 # 2D spark & 3D kerf cutting animations (.gif and .mp4)
    └── tables/                     # 16 CSV tables, multi-sheet Excel workbook & metrics_summary.json
```

## Quick Start

```bash
pip install -r requirements.txt
python wedm_pinn_multimaterial.py
```

All outputs (figures, animations, CSV tables, Excel workbook, and JSON summary) are regenerated deterministically inside `results/` with fixed seeds.

## Dataset Provenance (5 Source DOIs)

Every experimental observation in `WEDM-MultiMaterial-Dataset.csv` originates verbatim from five peer-reviewed open-access studies:

1. **LM5 Aluminum** (`n = 9`, Taguchi L9) — Juliyana et al., *PLOS ONE* (2024): `10.1371/journal.pone.0308203`
2. **Nimonic 263** (`n = 16`, Taguchi L16) — Dereje et al., *Materials* (2023): `10.3390/ma16155440`
3. **Mg-4Li-0.5Sr** (`n = 27`, Taguchi L27) — Kavimani et al., *Heliyon* (2024): `10.1016/j.heliyon.2024.e35194`
4. **Pure Tungsten** (`n = 18`, Taguchi L18) — Choudhary et al., *Sādhanā* (2023): `10.1007/s12046-023-02189-x`
5. **Ti-6Al-4V** (`n = 29`, Box–Behnken RSM) — Nagadeepan et al., *Sādhanā* (2026): `10.1007/s12046-026-03171-z`

## Key Features

- **Physics-Corrected Single-Spark PDE Solver**: Exact Ikai–Hashiguchi plasma channel radius (`Rp = 2.04 * Ip^0.43 * t_us^0.44` µm), exact Gaussian normalization (`4.5 / (1 - exp(-4.5)) = 4.5506`), apparent heat-capacity latent heat of fusion (`Lf`), L'Hôpital `r = 0` symmetry, and implicit evaporative Robin cooling above boiling temperature `Tb`.
- **Zero-Leakage Multi-Task Hybrid PINN**: Global sign-constrained OLS electro-thermal scaling laws fitted strictly inside each training fold, exact chain-rule coupled perturbations (`Ton -> eta_d, Ed`; `Ip -> Ed`), and hard `KW > dw + 0.004 mm` boundary projection.
- **Rigorous Statistical Validation**: Six models (`PINN`, `ANN-MLP`, `SVR-RBF`, `Random Forest`, `XGBoost`, `GPR`), 5-fold stratified CV, repeated 3×5 CV (15 folds), Friedman omnibus and Holm–Bonferroni Wilcoxon tests, 4-variant ablation, low-data learning curves, and zero-shot LOAO transfer.
- **Explainable AI & UQ**: Physical-unit KernelSHAP and native exact TreeSHAP with collinearity-aware grouped coalition aggregation, plus heteroskedasticity-normalized cross-conformal 90% prediction intervals.

## License

Released under the [MIT License](LICENSE).
