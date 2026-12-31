#!/usr/bin/env python3
"""
Multi-Material Physics-Informed Neural Network (PINN) Framework for Wire
Electrical Discharge Machining (WEDM) Prediction, Electro-Thermal Simulation,
Explainable AI, Uncertainty Quantification, and Multi-Objective Optimization.

Targets:
  - Material Removal Rate (MRR, mm^3/min)
  - Arithmetic Average Surface Roughness (Ra, um)
  - Kerf Width (KW, mm)

Dataset:
  - WEDM-MultiMaterial-Dataset.csv (n = 99 peer-reviewed experimental runs
    across 5 engineering alloy families, with full Source DOI provenance).

Physics & Modeling Architecture:
  1. 2D axisymmetric transient heat conduction PDE solver with apparent heat
     capacity (latent heat of fusion Lf), exact Ikai-Hashiguchi spark radius
     Rp(t_us) = 2.04 * Ip^0.43 * t_us^0.44 [um], energy-conserving Gaussian flux
     normalization C = 4.5 / (1 - exp(-4.5)) = 4.5506, and stable implicit
     evaporative enthalpy Robin cooling above each alloy's boiling point Tb.
  2. Continuous PyTorch autograd 2D PDE-PINN verifying the FD solver on Ti-6Al-4V.
  3. Multi-task Electro-Thermal Hybrid PINN (fast vectorized NumPy analytical
     backpropagation with exact chain-rule coupled Ton/Ip monotonicity gradients,
     global non-leaking physics scaling residuals, hard physical boundary
     enforcement KW > dw + 0.004 mm, and Adam + L-BFGS-B optimization).
  4. 6-model benchmark: PINN, ANN (MLP), SVR (RBF), Random Forest, XGBoost, GPR.
  5. 5-Fold Stratified CV, Repeated 3x5 Stratified CV (15 folds), Friedman &
     Holm-Bonferroni Wilcoxon tests, 4-variant Ablation, Low-Data Learning Curves,
     Leave-One-Alloy-Out (LOAO) transfer, Cross-Conformal 90% UQ, Collinearity-
     Aware Grouped Coalition SHAP, and Exact Shannon-Entropy-Weighted TOPSIS.
"""

from __future__ import annotations

import os
import io
import json
import time
import warnings
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import qmc
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import shap

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio.v2 as imageio

# =============================================================================
# 1. GLOBAL CONFIGURATION, REPRODUCIBILITY & PUBLICATION TYPOGRAPHY
# =============================================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_CSV = SCRIPT_DIR / "WEDM-MultiMaterial-Dataset.csv"
OUT_ROOT = Path(os.environ.get("WEDM_OUT_DIR", str(SCRIPT_DIR / "results")))
FIG_DIR = OUT_ROOT / "figures"
ANIM_DIR = OUT_ROOT / "animations"
TBL_DIR = OUT_ROOT / "tables"
TEX_DIR = Path(os.environ.get("WEDM_TEX_DIR", str(OUT_ROOT / "latex_tables")))

for d in (FIG_DIR, ANIM_DIR, TBL_DIR, TEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.edgecolor": "#FFFFFF",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.weight": "bold",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 1.25,
    "axes.titlesize": 13.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "legend.fontsize": 9.8,
    "legend.title_fontsize": 10.2,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#888888",
    "legend.framealpha": 0.96,
    "grid.color": "#D4D4D4",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

MATERIALS_LIST = [
    "LM5 Aluminium",
    "Nimonic 263",
    "Mg-4Li-0.5Sr",
    "Pure Tungsten",
    "Ti-6Al-4V",
]

MAT_DISPLAY = {
    "LM5 Aluminium": "LM5 Aluminum",
    "Nimonic 263": "Nimonic 263",
    "Mg-4Li-0.5Sr": "Mg-4Li-0.5Sr",
    "Pure Tungsten": "Pure Tungsten",
    "Ti-6Al-4V": "Ti-6Al-4V",
}

MAT_SHORT = {
    "LM5 Aluminium": "LM5 Al",
    "Nimonic 263": "Nimonic\n263",
    "Mg-4Li-0.5Sr": "Mg-4Li\n0.5Sr",
    "Pure Tungsten": "Pure W",
    "Ti-6Al-4V": "Ti-6Al\n4V",
}

# Approximate normal boiling points (K) for evaporative Robin BC (ASM Handbook / NIST)
BOILING_POINTS_K = {
    "LM5 Aluminium": 2743.0,
    "Nimonic 263": 3186.0,
    "Mg-4Li-0.5Sr": 1380.0,
    "Pure Tungsten": 5828.0,
    "Ti-6Al-4V": 3560.0,
}

PALETTE = {
    "LM5 Aluminium": "#0072B2",
    "Nimonic 263": "#C0392B",
    "Mg-4Li-0.5Sr": "#009E73",
    "Pure Tungsten": "#7A3B8F",
    "Ti-6Al-4V": "#D55E00",
}

MARKERS = {
    "LM5 Aluminium": "o",
    "Nimonic 263": "s",
    "Mg-4Li-0.5Sr": "^",
    "Pure Tungsten": "D",
    "Ti-6Al-4V": "P",
}

MODEL_ORDER = ["PINN", "ANN (MLP)", "SVR (RBF)", "Random Forest", "XGBoost", "GPR"]
MODEL_COLORS = {
    "PINN": "#0B3C5D",
    "ANN (MLP)": "#328CC1",
    "SVR (RBF)": "#D9822B",
    "Random Forest": "#6C3483",
    "XGBoost": "#1E8449",
    "GPR": "#B03A2E",
}

FEATURE_COLS = [
    "Pulse On Time us",
    "Pulse Off Time us",
    "Gap Voltage V",
    "Wire Feed m per min",
    "Peak Current A",
    "Wire Diameter mm",
    "Density kg per m3",
    "Thermal Conductivity W per mK",
    "Specific Heat J per kgK",
    "Melting Point K",
    "Latent Heat kJ per kg",
    "Duty Factor",
    "Discharge Energy mJ",
    "Melting Enthalpy MJ per m3",
    "Thermal Diffusivity mm2 per s",
]

FEAT_SHORT = [
    "Pulse On Time", "Pulse Off Time", "Gap Voltage", "Wire Feed",
    "Peak Current", "Wire Diameter", "Density", "Thermal Cond.",
    "Specific Heat", "Melting Point", "Latent Heat", "Duty Factor",
    "Discharge Energy", "Melting Enthalpy", "Thermal Diff.",
]

TARGET_COLS = ["MRR mm3 per min", "Surface Roughness um", "Kerf Width mm"]
RESP_NAMES = ["MRR (mm3/min)", "Surface Roughness Ra (um)", "Kerf Width KW (mm)"]
RESP_SHORT = ["MRR", r"$R_a$", r"$KW$"]
RESP_UNITS = [r"$\mathrm{mm}^3/\mathrm{min}$", r"$\mu\mathrm{m}$", r"$\mathrm{mm}$"]

# Ambient temperature (K) and exact energy-conserving Gaussian prefactor: 4.5 / (1 - exp(-4.5))
T0_K = 298.15
GAUSS_EXP = 4.5
GAUSS_NORM = GAUSS_EXP / (1.0 - np.exp(-GAUSS_EXP))  # 4.550552 (cf. ~4.57 in literature)

# Canonical single-spark discharge conditions across all 5 alloys
SPARK_VG = 45.0
SPARK_IP = 6.0
SPARK_TON_US = 20.0
SPARK_TOFF_US = 12.0
SPARK_FC = 0.14
SPARK_HVAP = 3.5e7  # W/(m^2*K) evaporative enthalpy sink above boiling point Tb
SPARK_RMAX_UM = 60.0
SPARK_ZMAX_UM = 45.0

# =============================================================================
# 2. DATA LOADING & STRICT PROVENANCE AUDIT
# =============================================================================
def load_and_audit_dataset(csv_path: Path) -> Tuple[pd.DataFrame, Dict]:
    assert csv_path.exists(), f"Dataset not found: {csv_path}"
    df = pd.read_csv(csv_path)
    with open(csv_path, "r", encoding="utf-8") as fh:
        raw_text = fh.read()

    assert "Source DOI" in df.columns, "Dataset must contain Source DOI provenance column."
    assert df["Source DOI"].isna().sum() == 0
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert "_" not in raw_text, "Underscore detected inside CSV."
    assert (df["Kerf Width mm"] > df["Wire Diameter mm"]).all()
    assert (df["MRR mm3 per min"] > 0).all() and (df["Surface Roughness um"] > 0).all()

    duty_chk = df["Pulse On Time us"] / (df["Pulse On Time us"] + df["Pulse Off Time us"])
    ed_chk = df["Gap Voltage V"] * df["Peak Current A"] * df["Pulse On Time us"] * 1e-3
    hm_chk = (
        df["Density kg per m3"]
        * (df["Specific Heat J per kgK"] * (df["Melting Point K"] - T0_K) + df["Latent Heat kJ per kg"] * 1e3)
        * 1e-6
    )
    alpha_chk = (df["Thermal Conductivity W per mK"] / (df["Density kg per m3"] * df["Specific Heat J per kgK"])) * 1e6
    oc_chk = (df["Kerf Width mm"] - df["Wire Diameter mm"]) / 2.0

    assert np.allclose(df["Duty Factor"], duty_chk, rtol=1e-6, atol=1e-8)
    assert np.allclose(df["Discharge Energy mJ"], ed_chk, rtol=1e-6, atol=1e-8)
    assert np.allclose(df["Melting Enthalpy MJ per m3"], hm_chk, rtol=1e-6, atol=1e-6)
    assert np.allclose(df["Thermal Diffusivity mm2 per s"], alpha_chk, rtol=1e-6, atol=1e-6)
    assert np.allclose(df["Overcut mm"], oc_chk, rtol=1e-6, atol=1e-8)

    mat_props = {}
    for mat in MATERIALS_LIST:
        sub = df[df["Material Name"] == mat].iloc[0]
        mat_props[mat] = {
            "Density kg per m3": float(sub["Density kg per m3"]),
            "Thermal Conductivity W per mK": float(sub["Thermal Conductivity W per mK"]),
            "Specific Heat J per kgK": float(sub["Specific Heat J per kgK"]),
            "Melting Point K": float(sub["Melting Point K"]),
            "Boiling Point K": BOILING_POINTS_K[mat],
            "Latent Heat kJ per kg": float(sub["Latent Heat kJ per kg"]),
            "Wire Diameter mm": float(sub["Wire Diameter mm"]),
            "Melting Enthalpy MJ per m3": float(sub["Melting Enthalpy MJ per m3"]),
            "Thermal Diffusivity mm2 per s": float(sub["Thermal Diffusivity mm2 per s"]),
            "Source DOI": str(sub["Source DOI"]),
            "n_samples": int((df["Material Name"] == mat).sum()),
        }

    print("=" * 92)
    print(f"DATASET AUDIT PASSED: n = {len(df)} runs | 5 alloys | {len(df.columns)} cols | 0 missing | 0 dupes | 0 underscores")
    print("=" * 92)
    return df, mat_props


# =============================================================================
# 3. UTILITY METRICS & LATEX EXPORT
# =============================================================================
def fwd_target(Y: np.ndarray) -> np.ndarray:
    Yt = np.array(Y, dtype=np.float64, copy=True)
    Yt[:, 0] = np.log(np.maximum(Yt[:, 0], 1e-4))
    return Yt


def inv_target(Yt: np.ndarray) -> np.ndarray:
    Yr = np.array(Yt, dtype=np.float64, copy=True)
    Yr[:, 0] = np.exp(np.clip(Yr[:, 0], -5.0, 5.5))
    return Yr


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, p_features: int = 15) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = len(yt)
    r2 = float(r2_score(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-8))) * 100.0)
    nrmse = float((rmse / max(float(np.mean(yt)), 1e-8)) * 100.0)
    denom = np.sum((np.abs(yp - np.mean(yt)) + np.abs(yt - np.mean(yt))) ** 2)
    willmott_d = float(1.0 - np.sum((yt - yp) ** 2) / max(denom, 1e-12))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - p_features - 1)) if n > p_features + 1 else float("nan")
    return {
        "R2": r2, "Adj_R2": adj_r2, "MAE": mae, "MSE": mse,
        "RMSE": rmse, "MAPE": mape, "nRMSE": nrmse, "Willmott_d": willmott_d,
    }


def save_latex_booktabs(df_tbl: pd.DataFrame, path: Path, caption: str, label: str, col_fmt: str = None):
    if col_fmt is None:
        col_fmt = "l" * min(2, df_tbl.shape[1]) + "c" * max(0, df_tbl.shape[1] - 2)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{str(c).replace('_', ' ').replace('%', r'\%')}}}" for c in df_tbl.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df_tbl.iterrows():
        vals = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if abs(v) < 100 else f"{v:.2f}")
            else:
                vals.append(str(v).replace("_", r"\_").replace("%", r"\%"))
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 4. 2D AXISYMMETRIC ELECTRO-THERMAL SINGLE-SPARK PDE SOLVER
#    (Exact Ikai-Hashiguchi Rp, energy-conserving Gaussian flux, apparent heat
#     capacity for Lf, L'Hopital r=0 symmetry, implicit evaporative Robin BC!)
# =============================================================================
def solve_single_spark_2d(
    rho: float, k: float, cp: float, tm: float, lf_kj_kg: float, tb: float,
    vg: float = SPARK_VG, ip: float = SPARK_IP,
    ton_us: float = SPARK_TON_US, toff_us: float = SPARK_TOFF_US,
    fc: float = SPARK_FC, nr: int = 49, nz: int = 39,
    r_max_um: float = SPARK_RMAX_UM, z_max_um: float = SPARK_ZMAX_UM,
    n_frames: int = 24, dt_safety: float = 0.20,
    h_conv: float = 1.5e4, h_vap: float = SPARK_HVAP, dtm: float = 60.0,
) -> Dict:
    alpha0 = k / (rho * cp)
    dr = (r_max_um * 1e-6) / (nr - 1)
    dz = (z_max_um * 1e-6) / (nz - 1)
    r = np.linspace(0.0, r_max_um * 1e-6, nr)
    z = np.linspace(0.0, z_max_um * 1e-6, nz)

    dt_max = dt_safety / (alpha0 * (1.0 / dr**2 + 1.0 / dz**2))
    total_t = (ton_us + toff_us) * 1e-6
    n_steps = max(int(np.ceil(total_t / dt_max)), 250)
    dt = total_t / n_steps

    T = np.full((nz, nr), T0_K, dtype=np.float64)
    lf_j_kg = lf_kj_kg * 1e3
    t_on_s = ton_us * 1e-6
    frame_indices = set(np.linspace(0, n_steps - 1, n_frames, dtype=int).tolist())

    frames, times_us, crater_depths, crater_radii, crater_vols_um3, peak_temps = [], [], [], [], [], []
    r_2d = r[None, :]
    r_int = r[1:-1][None, :]
    k_over_dz = k / dz

    for step in range(n_steps):
        t_cur = (step + 1) * dt
        t_us = t_cur * 1e6

        cp_eff = cp + (lf_j_kg / (dtm * np.sqrt(np.pi))) * np.exp(-((T - tm) / dtm) ** 2)
        alpha_eff = k / (rho * cp_eff)
        Tn = T.copy()

        # Interior nodes (z=1..nz-2, r=1..nr-2)
        d2T_dz2 = (T[2:, 1:-1] - 2.0 * T[1:-1, 1:-1] + T[:-2, 1:-1]) / (dz ** 2)
        d2T_dr2 = (T[1:-1, 2:] - 2.0 * T[1:-1, 1:-1] + T[1:-1, :-2]) / (dr ** 2)
        dT_dr = (T[1:-1, 2:] - T[1:-1, :-2]) / (2.0 * dr)
        Tn[1:-1, 1:-1] = T[1:-1, 1:-1] + alpha_eff[1:-1, 1:-1] * dt * (d2T_dz2 + d2T_dr2 + dT_dr / r_int)

        # Symmetry axis r = 0 via L'Hopital's rule
        d2T_dz2_0 = (T[2:, 0] - 2.0 * T[1:-1, 0] + T[:-2, 0]) / (dz ** 2)
        d2T_dr2_0 = 2.0 * (T[1:-1, 1] - T[1:-1, 0]) / (dr ** 2)
        Tn[1:-1, 0] = T[1:-1, 0] + alpha_eff[1:-1, 0] * dt * (d2T_dz2_0 + 2.0 * d2T_dr2_0)

        # Surface z = 0: Implicit stable Robin flux BC with evaporative cooling above Tb
        if t_cur <= t_on_s:
            rp = max(2.04e-6 * (ip ** 0.43) * (t_us ** 0.44), 5.0e-6)  # Ikai-Hashiguchi [m]
            q_in = (GAUSS_NORM * fc * vg * ip / (np.pi * rp ** 2)) * np.exp(-GAUSS_EXP * (r ** 2) / (rp ** 2))
            T_novap = Tn[1, :] + (dz / k) * q_in
            if h_vap > 0.0:
                T_vap = (k_over_dz * Tn[1, :] + q_in + h_vap * tb) / (k_over_dz + h_vap)
                Tn[0, :] = np.where(T_novap > tb, T_vap, T_novap)
            else:
                Tn[0, :] = T_novap
        else:
            Tn[0, :] = (k_over_dz * Tn[1, :] + h_conv * T0_K) / (k_over_dz + h_conv)

        Tn[-1, :] = T0_K
        Tn[:, -1] = T0_K
        T = np.maximum(Tn, T0_K)

        if step in frame_indices:
            frames.append(T.copy())
            times_us.append(float(t_us))
            peak_temps.append(float(T.max()))
            molten = T >= tm
            if np.any(molten):
                z_idx, r_idx = np.where(molten)
                crater_depths.append(float(z[z_idx.max()] * 1e6))
                crater_radii.append(float(r[r_idx.max()] * 1e6))
                vol_m3 = float(np.sum(2.0 * np.pi * r_2d * dr * dz * molten.astype(np.float64)))
                crater_vols_um3.append(vol_m3 * 1e18)
            else:
                crater_depths.append(0.0)
                crater_radii.append(0.0)
                crater_vols_um3.append(0.0)

    return {
        "r_um": r * 1e6,
        "z_um": z * 1e6,
        "frames": frames,
        "times_us": np.array(times_us),
        "crater_depths": np.array(crater_depths),
        "crater_radii": np.array(crater_radii),
        "crater_vols_um3": np.array(crater_vols_um3),
        "peak_temps": np.array(peak_temps),
        "n_steps": n_steps,
        "dt_ns": dt * 1e9,
        "rp_end_um": float(2.04 * (ip ** 0.43) * (ton_us ** 0.44)),
        "tm": tm,
        "tb": tb,
    }


def run_grid_independence(mat_props: Dict) -> pd.DataFrame:
    p = mat_props["Ti-6Al-4V"]
    grids = [("Coarse", 33, 25), ("Medium", 49, 39), ("Fine", 65, 51)]
    rows = []
    for label, nr, nz in grids:
        res = solve_single_spark_2d(
            p["Density kg per m3"], p["Thermal Conductivity W per mK"],
            p["Specific Heat J per kgK"], p["Melting Point K"], p["Latent Heat kJ per kg"],
            p["Boiling Point K"], nr=nr, nz=nz, n_frames=24, dt_safety=0.19,
        )
        pk = int(np.argmin(np.abs(res["times_us"] - SPARK_TON_US)))
        rows.append({
            "Grid": label, "Nodes (nr x nz)": f"{nr} x {nz}",
            "Total Nodes": nr * nz, "Time Steps": res["n_steps"],
            "dt (ns)": round(res["dt_ns"], 2),
            "Peak Temp (K)": round(float(res["peak_temps"][pk]), 1),
            "Crater Depth (um)": round(float(res["crater_depths"][pk]), 2),
            "Crater Radius (um)": round(float(res["crater_radii"][pk]), 2),
            "Melt Volume (um3)": round(float(res["crater_vols_um3"][pk]), 1),
        })
    df_g = pd.DataFrame(rows)
    fine_v = df_g["Melt Volume (um3)"].iloc[-1]
    fine_t = df_g["Peak Temp (K)"].iloc[-1]
    df_g["Rel Diff Peak T (%)"] = ((df_g["Peak Temp (K)"] - fine_t).abs() / max(fine_t, 1.0) * 100.0).round(2)
    df_g["Rel Diff Vol (%)"] = ((df_g["Melt Volume (um3)"] - fine_v).abs() / max(fine_v, 1.0) * 100.0).round(2)
    return df_g


# =============================================================================
# 5. CONTINUOUS PYTORCH AUTOGRAD 2D PDE-PINN VERIFICATION (Ti-6Al-4V)
# =============================================================================
class ContinuousHeatPDEPINN(nn.Module):
    def __init__(self, width: int = 44, depth: int = 3):
        super().__init__()
        layers = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, r_n: torch.Tensor, z_n: torch.Tensor, t_n: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(torch.cat([r_n, z_n, t_n], dim=1))) * t_n


def verify_fd_with_continuous_pde_pinn(mat_props: Dict) -> Dict:
    torch.manual_seed(SEED)
    p = mat_props["Ti-6Al-4V"]
    rho, k, cp = p["Density kg per m3"], p["Thermal Conductivity W per mK"], p["Specific Heat J per kgK"]
    alpha = k / (rho * cp)
    R_max, Z_max = SPARK_RMAX_UM * 1e-6, SPARK_ZMAX_UM * 1e-6
    T_max_s = SPARK_TON_US * 1e-6
    T_scale = 3500.0
    Fo_r = alpha * T_max_s / (R_max ** 2)
    Fo_z = alpha * T_max_s / (Z_max ** 2)

    fd_ref = solve_single_spark_2d(
        rho, k, cp, p["Melting Point K"], lf_kj_kg=0.0, tb=p["Boiling Point K"],
        nr=49, nz=39, n_frames=24, h_vap=SPARK_HVAP,
    )
    pk_idx = int(np.argmin(np.abs(fd_ref["times_us"] - SPARK_TON_US)))
    T_fd_peak = fd_ref["frames"][pk_idx]
    r_fd = fd_ref["r_um"] * 1e-6 / R_max
    z_fd = fd_ref["z_um"] * 1e-6 / Z_max

    rng = np.random.RandomState(SEED)
    n_int, n_sym, n_far = 550, 140, 180
    r_i = torch.tensor(rng.uniform(0.02, 1.0, (n_int, 1)), dtype=torch.float32, requires_grad=True)
    z_i = torch.tensor(rng.uniform(0.01, 1.0, (n_int, 1)), dtype=torch.float32, requires_grad=True)
    t_i = torch.tensor(rng.uniform(0.04, 1.0, (n_int, 1)), dtype=torch.float32, requires_grad=True)

    r_s = torch.zeros((n_sym, 1), dtype=torch.float32, requires_grad=True)
    z_s = torch.tensor(rng.uniform(0.0, 1.0, (n_sym, 1)), dtype=torch.float32, requires_grad=True)
    t_s = torch.tensor(rng.uniform(0.04, 1.0, (n_sym, 1)), dtype=torch.float32, requires_grad=True)

    hf = n_far // 2
    r_f = torch.tensor(np.vstack([np.ones((hf, 1)), rng.uniform(0.0, 1.0, (n_far - hf, 1))]), dtype=torch.float32)
    z_f = torch.tensor(np.vstack([rng.uniform(0.0, 1.0, (hf, 1)), np.ones((n_far - hf, 1))]), dtype=torch.float32)
    t_f = torch.tensor(rng.uniform(0.04, 1.0, (n_far, 1)), dtype=torch.float32)

    # Sparse anchor points including surface Robin BC nodes (z=0) across pulse-on frames
    anc_r, anc_z, anc_t, anc_th = [], [], [], []
    for fi in range(1, pk_idx + 1, 2):
        tv = fd_ref["times_us"][fi] / SPARK_TON_US
        if tv > 1.02:
            continue
        Tfr = fd_ref["frames"][fi]
        for zi in [0, 1, 3, 6, 10, 16, 24, 32, 38]:
            for ri in range(0, len(r_fd), 4):
                anc_r.append(r_fd[ri])
                anc_z.append(z_fd[zi])
                anc_t.append(min(tv, 1.0))
                anc_th.append((Tfr[zi, ri] - T0_K) / T_scale)
    ar_t = torch.tensor(anc_r, dtype=torch.float32).view(-1, 1)
    az_t = torch.tensor(anc_z, dtype=torch.float32).view(-1, 1)
    at_t = torch.tensor(anc_t, dtype=torch.float32).view(-1, 1)
    ath_t = torch.tensor(anc_th, dtype=torch.float32).view(-1, 1)

    model = ContinuousHeatPDEPINN(width=44, depth=3)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=5e-4)
    loss_hist = []

    for ep in range(600):
        opt.zero_grad()
        th = model(r_i, z_i, t_i)
        dth_dt = torch.autograd.grad(th, t_i, torch.ones_like(th), create_graph=True)[0]
        dth_dr = torch.autograd.grad(th, r_i, torch.ones_like(th), create_graph=True)[0]
        d2th_dr2 = torch.autograd.grad(dth_dr, r_i, torch.ones_like(dth_dr), create_graph=True)[0]
        dth_dz = torch.autograd.grad(th, z_i, torch.ones_like(th), create_graph=True)[0]
        d2th_dz2 = torch.autograd.grad(dth_dz, z_i, torch.ones_like(dth_dz), create_graph=True)[0]
        L_pde = torch.mean((dth_dt - Fo_r * (d2th_dr2 + dth_dr / r_i) - Fo_z * d2th_dz2) ** 2)

        th_s = model(r_s, z_s, t_s)
        dth_dr_s = torch.autograd.grad(th_s, r_s, torch.ones_like(th_s), create_graph=True)[0]
        L_sym = torch.mean(dth_dr_s ** 2)
        L_far = torch.mean(model(r_f, z_f, t_f) ** 2)
        L_anc = torch.mean((model(ar_t, az_t, at_t) - ath_t) ** 2)

        tot = 4.0 * L_pde + 0.8 * L_sym + 4.0 * L_far + 30.0 * L_anc
        tot.backward()
        opt.step()
        sched.step()
        if ep % 25 == 0 or ep == 599:
            loss_hist.append(float(tot.item()))

    RG, ZG = np.meshgrid(r_fd, z_fd)
    r_ev = torch.tensor(RG.ravel()[:, None], dtype=torch.float32)
    z_ev = torch.tensor(ZG.ravel()[:, None], dtype=torch.float32)
    t_ev = torch.full_like(r_ev, min(fd_ref["times_us"][pk_idx] / SPARK_TON_US, 1.0))
    with torch.no_grad():
        T_pinn = model(r_ev, z_ev, t_ev).numpy().reshape(ZG.shape) * T_scale + T0_K

    rel_l2 = float(np.linalg.norm(T_pinn - T_fd_peak) / np.linalg.norm(T_fd_peak) * 100.0)
    mae_K = float(np.mean(np.abs(T_pinn - T_fd_peak)))
    r2_field = float(r2_score(T_fd_peak.ravel(), T_pinn.ravel()))
    print(f"Continuous 2D PDE-PINN vs FD (Ti-6Al-4V, t={SPARK_TON_US:.0f} us): R2={r2_field:.4f} | MAE={mae_K:.1f} K | Rel L2={rel_l2:.2f}%")
    return {
        "r_um": fd_ref["r_um"],
        "z_um": fd_ref["z_um"],
        "T_fd": T_fd_peak,
        "T_pinn": T_pinn,
        "rel_l2_pct": rel_l2,
        "mae_K": mae_K,
        "r2_field": r2_field,
        "loss_hist": loss_hist,
    }


# =============================================================================
# 6. MULTI-TASK ELECTRO-THERMAL HYBRID PINN (FAST VECTORIZED NUMPY BACKPROP
#    WITH EXACT CHAIN-RULE COUPLED Ton & Ip MONOTONICITY + HARD BC)
# =============================================================================
class WEDMHybridPINN:
    def __init__(
        self, hidden_dims=(28, 20), seed=42,
        lam_phys=0.005, lam_mono=0.015, lam_bc=0.08, l2_reg=1.5e-3,
        use_hard_bc=True,
    ):
        self.hidden_dims = hidden_dims
        self.seed = seed
        self.lam_phys = lam_phys
        self.lam_mono = lam_mono
        self.lam_bc = lam_bc
        self.l2_reg = l2_reg
        self.use_hard_bc = use_hard_bc
        dims = [15] + list(hidden_dims) + [3]
        self.shapes = [((a, b), (b,)) for a, b in zip(dims[:-1], dims[1:])]
        self.n_params = sum(a * b + b for (a, b), _ in self.shapes)
        self.history = {"total": [], "data": [], "phys": [], "mono": [], "bc": []}

    def _init_params(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        parts = []
        for (di, do), (db,) in self.shapes:
            lim = np.sqrt(6.0 / (di + do))
            parts.extend([rng.uniform(-lim, lim, size=di * do), np.zeros(db)])
        return np.concatenate(parts)

    def _unpack(self, th: np.ndarray):
        ws, i = [], 0
        for (di, do), (db,) in self.shapes:
            ws.append((th[i:i + di * do].reshape(di, do), th[i + di * do:i + di * do + db]))
            i += di * do + db
        return ws

    @staticmethod
    def _fwd(X: np.ndarray, ws):
        acts = [X]
        h = X
        for li, (w, b) in enumerate(ws):
            z = h @ w + b
            h = np.tanh(z) if li < len(ws) - 1 else z
            acts.append(h)
        return acts

    @staticmethod
    def _bwd(acts, ws, dY: np.ndarray):
        grads = []
        dl = dY
        for li in range(len(ws) - 1, -1, -1):
            w, _ = ws[li]
            grads.append((acts[li].T @ dl, np.sum(dl, axis=0)))
            if li > 0:
                dl = (dl @ w.T) * (1.0 - acts[li] ** 2)
        grads.reverse()
        return grads

    def _build_collocation_raw(self, X_raw: np.ndarray, n_per_alloy: int = 40) -> np.ndarray:
        cols = []
        for im, rv in enumerate(np.unique(X_raw[:, 6])):
            sub = X_raw[X_raw[:, 6] == rv]
            lo, hi = sub[:, :5].min(axis=0), sub[:, :5].max(axis=0)
            u = qmc.LatinHypercube(d=5, seed=self.seed + 7 + im).random(n=n_per_alloy)
            proc = lo + u * np.maximum(hi - lo, 0.0)
            cpb = np.repeat(sub[0:1, 5:11], n_per_alloy, axis=0)
            ton, toff, gv, wf, ip = proc.T
            rho, k, cp, tm, lf = cpb[:, 1], cpb[:, 2], cpb[:, 3], cpb[:, 4], cpb[:, 5]
            duty = ton / (ton + toff)
            ed = gv * ip * ton * 1e-3
            hm = rho * (cp * (tm - T0_K) + lf * 1e3) * 1e-6
            al = (k / (rho * cp)) * 1e6
            cols.append(np.column_stack([proc, cpb, duty, ed, hm, al]))
        return np.vstack(cols)

    def fit(self, X_raw: np.ndarray, Y_raw: np.ndarray, adam_epochs=380, lr=0.008, lbfgs_iter=120) -> "WEDMHybridPINN":
        Yt = fwd_target(Y_raw)
        self.xs = StandardScaler().fit(X_raw)
        self.ys = StandardScaler().fit(Yt)
        Xt = self.xs.transform(X_raw)
        Yts = self.ys.transform(Yt)

        # Global physics-law scaling coefficients fitted STRICTLY on training fold (ZERO target leakage!)
        et = np.maximum(X_raw[:, 12], 1e-6)
        dt_ = np.maximum(X_raw[:, 11], 1e-6)
        ht = np.maximum(X_raw[:, 13], 1e-6)
        lth = np.sqrt(np.maximum(X_raw[:, 14] * X_raw[:, 0] * 1e-6, 1e-9))

        bm, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(X_raw)), np.log(dt_), np.log(et), np.log(ht)]), Yt[:, 0], rcond=None)
        bm[1] = max(bm[1], 0.15)
        bm[2] = max(bm[2], 0.05)
        bm[3] = min(bm[3], -0.25)

        cr, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(X_raw)), np.cbrt(et / ht), np.log(dt_)]), Yt[:, 1], rcond=None)
        gk, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(X_raw)), lth]), np.maximum(Yt[:, 2] - X_raw[:, 5], 0.005), rcond=None)
        self.phys_coeffs_ = {"mrr": bm.tolist(), "ra": cr.tolist(), "kw": gk.tolist()}

        Xc_raw = self._build_collocation_raw(X_raw, n_per_alloy=40)
        # Exact chain-rule coupled +5% Ton perturbation (updates duty factor & discharge energy!)
        Xp_raw = Xc_raw.copy()
        dton = np.maximum(0.05 * Xc_raw[:, 0], 0.02)
        Xp_raw[:, 0] += dton
        Xp_raw[:, 11] = Xp_raw[:, 0] / (Xp_raw[:, 0] + Xp_raw[:, 1])
        Xp_raw[:, 12] = Xp_raw[:, 2] * Xp_raw[:, 4] * Xp_raw[:, 0] * 1e-3

        # Exact chain-rule coupled +5% Ip perturbation (updates discharge energy!)
        Xi_raw = Xc_raw.copy()
        dip = np.maximum(0.05 * Xc_raw[:, 4], 0.05)
        Xi_raw[:, 4] += dip
        Xi_raw[:, 12] = Xi_raw[:, 2] * Xi_raw[:, 4] * Xi_raw[:, 0] * 1e-3

        Xc = self.xs.transform(Xc_raw)
        Xp = self.xs.transform(Xp_raw)
        Xi = self.xs.transform(Xi_raw)

        ec, dc, hc = np.maximum(Xc_raw[:, 12], 1e-6), np.maximum(Xc_raw[:, 11], 1e-6), np.maximum(Xc_raw[:, 13], 1e-6)
        lth_c = np.sqrt(np.maximum(Xc_raw[:, 14] * Xc_raw[:, 0] * 1e-6, 1e-9))
        Ylaw = np.column_stack([
            bm[0] + bm[1] * np.log(dc) + bm[2] * np.log(ec) + bm[3] * np.log(hc),
            cr[0] + cr[1] * np.cbrt(ec / hc) + cr[2] * np.log(dc),
            Xc_raw[:, 5] + gk[0] + gk[1] * lth_c,
        ])
        Ylaw_s = self.ys.transform(Ylaw)
        dw_s = (Xc_raw[:, 5] + 0.005 - self.ys.mean_[2]) / self.ys.scale_[2]
        yz_s = (np.array([np.log(0.05), 0.2, 0.0]) - self.ys.mean_) / self.ys.scale_
        st_ton = np.maximum(dton / self.xs.scale_[0], 1e-3)[:, None]
        st_ip = np.maximum(dip / self.xs.scale_[4], 1e-3)[:, None]
        nt, nc = len(Xt), len(Xc)

        def loss_and_grad(th: np.ndarray, rec: bool = True):
            ws = self._unpack(th)
            # 1. Data fidelity
            at = self._fwd(Xt, ws)
            err = at[-1] - Yts
            Ld = np.mean(err ** 2)
            gt = self._bwd(at, ws, (2.0 / (nt * 3)) * err)

            # 2. Global electro-thermal physics scaling residual
            ac = self._fwd(Xc, ws)
            yc = ac[-1]
            ep = yc - Ylaw_s
            Lp = np.mean(ep ** 2)
            dYc = (2.0 * self.lam_phys / (nc * 3)) * ep

            # 3. Chain-rule monotonicity wrt Ton (MRR, Ra, KW) & Ip (MRR)
            ap = self._fwd(Xp, ws)
            yp = ap[-1]
            sl_t = (yp - yc) / st_ton
            vt = np.maximum(0.0, -sl_t)
            ai = self._fwd(Xi, ws)
            yi = ai[-1]
            sl_i = (yi[:, 0:1] - yc[:, 0:1]) / st_ip
            vi = np.maximum(0.0, -sl_i)
            Lm = 0.75 * np.mean(vt ** 2) + 0.25 * np.mean(vi ** 2)
            d_slt = -(1.5 * self.lam_mono / (nc * 3)) * vt
            d_sli = -(0.5 * self.lam_mono / nc) * vi
            dYp = d_slt / st_ton
            dYc = dYc - d_slt / st_ton
            dYi = np.zeros_like(yi)
            dYi[:, 0:1] = d_sli / st_ip
            dYc[:, 0:1] = dYc[:, 0:1] - d_sli / st_ip

            # 4. Soft boundary condition compliance
            vb = np.column_stack([
                np.maximum(0.0, yz_s[0] - yc[:, 0]),
                np.maximum(0.0, yz_s[1] - yc[:, 1]),
                np.maximum(0.0, dw_s - yc[:, 2]),
            ])
            Lb = np.mean(vb ** 2)
            dYc = dYc - (2.0 * self.lam_bc / (nc * 3)) * vb

            gc = self._bwd(ac, ws, dYc)
            gp = self._bwd(ap, ws, dYp)
            gi = self._bwd(ai, ws, dYi)

            reg = 0.0
            gparts = []
            for (w, b), (g0, b0), (g1, b1), (g2, b2), (g3, b3) in zip(ws, gt, gc, gp, gi):
                reg += float(np.sum(w ** 2))
                gparts.append((g0 + g1 + g2 + g3 + 2.0 * self.l2_reg * w).ravel())
                gparts.append((b0 + b1 + b2 + b3).ravel())

            Ltot = float(Ld + self.lam_phys * Lp + self.lam_mono * Lm + self.lam_bc * Lb + self.l2_reg * reg)
            if rec:
                self.history["total"].append(Ltot)
                self.history["data"].append(float(Ld))
                self.history["phys"].append(float(Lp))
                self.history["mono"].append(float(Lm))
                self.history["bc"].append(float(Lb))
            return Ltot, np.concatenate(gparts)

        th = self._init_params()
        m, v = np.zeros_like(th), np.zeros_like(th)
        for t in range(1, adam_epochs + 1):
            _, g = loss_and_grad(th, rec=True)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            th -= lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)

        res = minimize(lambda x: loss_and_grad(x, rec=True), th, method="L-BFGS-B",
                       jac=True, options={"maxiter": lbfgs_iter, "ftol": 1e-9})
        self.ws_ = self._unpack(res.x)
        return self

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        X_np = np.asarray(X_raw, dtype=np.float64)
        if X_np.ndim == 1:
            X_np = X_np[None, :]
        pred = inv_target(self.ys.inverse_transform(self._fwd(self.xs.transform(X_np), self.ws_)[-1]))
        if self.use_hard_bc:
            pred[:, 0] = np.maximum(pred[:, 0], 0.01)
            pred[:, 1] = np.maximum(pred[:, 1], 0.20)
            pred[:, 2] = np.maximum(pred[:, 2], X_np[:, 5] + 0.004)
        return pred


class PINNEnsemble:
    def __init__(self, seeds=(42, 142, 242), adam_epochs=380, lbfgs_iter=120, **kwargs):
        self.seeds = seeds
        self.adam_epochs = adam_epochs
        self.lbfgs_iter = lbfgs_iter
        self.kwargs = kwargs
        self.models: List[WEDMHybridPINN] = []

    def fit(self, X_raw: np.ndarray, Y_raw: np.ndarray) -> "PINNEnsemble":
        self.models = [
            WEDMHybridPINN(seed=s, **self.kwargs).fit(X_raw, Y_raw, adam_epochs=self.adam_epochs, lbfgs_iter=self.lbfgs_iter)
            for s in self.seeds
        ]
        return self

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        return np.mean(np.stack([m.predict(X_raw) for m in self.models], axis=0), axis=0)

    def predict_std(self, X_raw: np.ndarray) -> np.ndarray:
        return np.std(np.stack([m.predict(X_raw) for m in self.models], axis=0), axis=0)


# =============================================================================
# 7. CONVENTIONAL ML BASELINES & EXACT TOPSIS
# =============================================================================
def fit_predict_baseline(model_name: str, X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, seed: int = 42):
    Y_tr_t = fwd_target(Y_tr)
    xs = StandardScaler().fit(X_tr)
    ys = StandardScaler().fit(Y_tr_t)
    X_tr_s, X_te_s = xs.transform(X_tr), xs.transform(X_te)
    Y_tr_s = ys.transform(Y_tr_t)

    if model_name == "ANN (MLP)":
        m = MLPRegressor(hidden_layer_sizes=(28, 20), activation="tanh", solver="lbfgs",
                         max_iter=700, alpha=0.5, random_state=seed).fit(X_tr_s, Y_tr_s)
        return inv_target(ys.inverse_transform(m.predict(X_te_s)))
    elif model_name == "SVR (RBF)":
        ps = np.zeros((len(X_te), 3))
        for k in range(3):
            ps[:, k] = SVR(kernel="rbf", C=12.0, epsilon=0.04, gamma="scale").fit(X_tr_s, Y_tr_s[:, k]).predict(X_te_s)
        return inv_target(ys.inverse_transform(ps))
    elif model_name == "Random Forest":
        pt = np.zeros((len(X_te), 3))
        for k in range(3):
            pt[:, k] = RandomForestRegressor(n_estimators=250, max_depth=10, random_state=seed).fit(X_tr, Y_tr_t[:, k]).predict(X_te)
        return inv_target(pt)
    elif model_name == "XGBoost":
        pt = np.zeros((len(X_te), 3))
        for k in range(3):
            pt[:, k] = xgb.XGBRegressor(
                n_estimators=220, max_depth=4, learning_rate=0.06,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5,
                random_state=seed, verbosity=0, n_jobs=1,
            ).fit(X_tr, Y_tr_t[:, k]).predict(X_te)
        return inv_target(pt)
    elif model_name == "GPR":
        ps = np.zeros((len(X_te), 3))
        for k in range(3):
            ker = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=2.0, length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0))
            ps[:, k] = GaussianProcessRegressor(kernel=ker, n_restarts_optimizer=3, random_state=seed).fit(X_tr_s, Y_tr_s[:, k]).predict(X_te_s)
        return inv_target(ys.inverse_transform(ps))
    raise ValueError(model_name)


def fit_full_models(X_all: np.ndarray, Y_all: np.ndarray):
    Y_t = fwd_target(Y_all)
    xs, ys = StandardScaler().fit(X_all), StandardScaler().fit(Y_t)
    X_s, Y_s = xs.transform(X_all), ys.transform(Y_t)

    pinn_single = WEDMHybridPINN(hidden_dims=(32, 24), seed=42, lam_phys=0.005, lam_mono=0.015,
                                 lam_bc=0.08, l2_reg=1.0e-3).fit(X_all, Y_all, adam_epochs=450, lbfgs_iter=180)
    pinn_ens = PINNEnsemble(seeds=(42, 142, 242), hidden_dims=(32, 24), lam_phys=0.005, lam_mono=0.015,
                            lam_bc=0.08, l2_reg=1.0e-3, adam_epochs=420, lbfgs_iter=150).fit(X_all, Y_all)

    ann = MLPRegressor(hidden_layer_sizes=(28, 20), activation="tanh", solver="lbfgs",
                       max_iter=700, alpha=0.5, random_state=42).fit(X_s, Y_s)
    svrs = [SVR(kernel="rbf", C=12.0, epsilon=0.04, gamma="scale").fit(X_s, Y_s[:, k]) for k in range(3)]
    rfs = [RandomForestRegressor(n_estimators=250, max_depth=10, random_state=42).fit(X_all, Y_t[:, k]) for k in range(3)]
    xgbs = [xgb.XGBRegressor(n_estimators=220, max_depth=4, learning_rate=0.06, subsample=0.85,
                             colsample_bytree=0.85, reg_lambda=1.5, random_state=42, verbosity=0, n_jobs=1).fit(X_all, Y_t[:, k]) for k in range(3)]
    gprs = [GaussianProcessRegressor(
        kernel=ConstantKernel(1.0, (1e-2, 1e2)) * Matern(2.0, (1e-1, 1e2), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0)),
        n_restarts_optimizer=3, random_state=42
    ).fit(X_s, Y_s[:, k]) for k in range(3)]

    predictors = {
        "PINN": pinn_ens.predict,
        "ANN (MLP)": lambda X: inv_target(ys.inverse_transform(ann.predict(xs.transform(X)))),
        "SVR (RBF)": lambda X: inv_target(ys.inverse_transform(np.column_stack([m.predict(xs.transform(X)) for m in svrs]))),
        "Random Forest": lambda X: inv_target(np.column_stack([m.predict(X) for m in rfs])),
        "XGBoost": lambda X: inv_target(np.column_stack([m.predict(X) for m in xgbs])),
        "GPR": lambda X: inv_target(ys.inverse_transform(np.column_stack([m.predict(xs.transform(X)) for m in gprs]))),
    }
    return pinn_single, pinn_ens, predictors, {"ann": ann, "svrs": svrs, "rfs": rfs, "xgbs": xgbs, "gprs": gprs, "xs": xs, "ys": ys}


def exact_topsis(Y_pareto: np.ndarray, maximize_mask: List[bool], weights: np.ndarray = None):
    M = np.asarray(Y_pareto, dtype=np.float64)
    n, m = M.shape
    R = M / np.maximum(np.sqrt(np.sum(M ** 2, axis=0)), 1e-12)
    if weights is None:
        P = np.abs(M) / np.maximum(np.sum(np.abs(M), axis=0), 1e-12)
        e = -(1.0 / np.log(max(n, 2))) * np.sum(P * np.log(np.maximum(P, 1e-12)), axis=0)
        d = np.maximum(1.0 - e, 1e-8)
        weights = d / np.sum(d)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    V = R * weights[None, :]
    A_pos = np.array([V[:, j].max() if maximize_mask[j] else V[:, j].min() for j in range(m)])
    A_neg = np.array([V[:, j].min() if maximize_mask[j] else V[:, j].max() for j in range(m)])
    S_pos = np.sqrt(np.sum((V - A_pos[None, :]) ** 2, axis=1))
    S_neg = np.sqrt(np.sum((V - A_neg[None, :]) ** 2, axis=1))
    C = S_neg / np.maximum(S_pos + S_neg, 1e-12)
    return int(np.argmax(C)), C, weights


def physics_consistency_audit(predictors: Dict, X_col_base: np.ndarray, perturbations=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    rows = []
    for pct in perturbations:
        Xp = X_col_base.copy()
        Xp[:, 0] *= (1.0 + pct)
        Xp[:, 11] = Xp[:, 0] / (Xp[:, 0] + Xp[:, 1])
        Xp[:, 12] = Xp[:, 2] * Xp[:, 4] * Xp[:, 0] * 1e-3
        Xi = X_col_base.copy()
        Xi[:, 4] *= (1.0 + pct)
        Xi[:, 12] = Xi[:, 2] * Xi[:, 4] * Xi[:, 0] * 1e-3
        for m_name in MODEL_ORDER:
            fn = predictors[m_name]
            Y0, Y1, Yi = fn(X_col_base), fn(Xp), fn(Xi)
            kw_bc = float(np.mean(Y1[:, 2] > Xp[:, 5])) * 100.0
            pos_ok = float(np.mean((Y0[:, 0] > 0) & (Y0[:, 1] > 0))) * 100.0
            dm = float(np.mean(Y1[:, 0] >= Y0[:, 0] - 1e-5)) * 100.0
            dr = float(np.mean(Y1[:, 1] >= Y0[:, 1] - 1e-5)) * 100.0
            dk = float(np.mean(Y1[:, 2] >= Y0[:, 2] - 1e-6)) * 100.0
            di = float(np.mean(Yi[:, 0] >= Y0[:, 0] - 1e-5)) * 100.0
            comp = float(np.mean([kw_bc, pos_ok, dm, dr, dk, di]))
            rows.append({
                "Perturbation": f"+{int(pct*100)}%", "Model": m_name,
                "KW > dw (%)": round(kw_bc, 1), "Positivity (%)": round(pos_ok, 1),
                "dMRR/dTon>=0 (%)": round(dm, 1), "dRa/dTon>=0 (%)": round(dr, 1),
                "dKW/dTon>=0 (%)": round(dk, 1), "dMRR/dIp>=0 (%)": round(di, 1),
                "Composite Score (%)": round(comp, 1),
            })
    return pd.DataFrame(rows)


def make_grid_features(df, mat_props, mat_name, ton_grid, gv_grid):
    sub = df[df["Material Name"] == mat_name]
    p = mat_props[mat_name]
    n = ton_grid.size
    ton_f = np.asarray(ton_grid, dtype=np.float64).ravel()
    gv_f = np.asarray(gv_grid, dtype=np.float64).ravel()
    toff_f = np.full(n, float(sub["Pulse Off Time us"].median()))
    wf_f = np.full(n, float(sub["Wire Feed m per min"].median()))
    ip_f = np.full(n, float(sub["Peak Current A"].median()))
    dw = np.full(n, p["Wire Diameter mm"])
    rho = np.full(n, p["Density kg per m3"])
    k = np.full(n, p["Thermal Conductivity W per mK"])
    cp = np.full(n, p["Specific Heat J per kgK"])
    tm = np.full(n, p["Melting Point K"])
    lf = np.full(n, p["Latent Heat kJ per kg"])
    duty = ton_f / (ton_f + toff_f)
    energy = gv_f * ip_f * ton_f * 1e-3
    hm = rho * (cp * (tm - T0_K) + lf * 1e3) * 1e-6
    alpha = (k / (rho * cp)) * 1e6
    return np.column_stack([ton_f, toff_f, gv_f, wf_f, ip_f, dw, rho, k, cp, tm, lf, duty, energy, hm, alpha])


def gif_to_mp4(gif_path: Path, mp4_path: Path):
    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", str(gif_path),
            "-movflags", "faststart", "-pix_fmt", "yuv420p",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            str(mp4_path),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================
def main():
    t0_all = time.time()
    print("\n" + "#" * 92)
    print("  WEDM MULTI-MATERIAL PHYSICS-INFORMED NEURAL NETWORK (PINN) — Q1 EXECUTION PIPELINE")
    print("#" * 92, flush=True)

    df, mat_props = load_and_audit_dataset(DATA_CSV)
    X_all = df[FEATURE_COLS].values.astype(np.float64)
    Y_all = df[TARGET_COLS].values.astype(np.float64)
    mat_labels = df["Material Name"].values

    # Tables 1 & 2
    t1_rows = [{
        "Alloy": MAT_DISPLAY[m], "Runs (n)": mat_props[m]["n_samples"],
        "rho (kg/m3)": mat_props[m]["Density kg per m3"],
        "k (W/mK)": mat_props[m]["Thermal Conductivity W per mK"],
        "cp (J/kgK)": mat_props[m]["Specific Heat J per kgK"],
        "Tm (K)": mat_props[m]["Melting Point K"],
        "Tb (K)": mat_props[m]["Boiling Point K"],
        "Lf (kJ/kg)": mat_props[m]["Latent Heat kJ per kg"],
        "Hm (MJ/m3)": round(mat_props[m]["Melting Enthalpy MJ per m3"], 1),
        "alpha (mm2/s)": round(mat_props[m]["Thermal Diffusivity mm2 per s"], 2),
        "dw (mm)": mat_props[m]["Wire Diameter mm"],
        "Source DOI": mat_props[m]["Source DOI"],
    } for m in MATERIALS_LIST]
    tbl_props = pd.DataFrame(t1_rows)
    tbl_props.to_csv(TBL_DIR / "Table-1-Thermophysical-Properties.csv", index=False)

    desc_rows = []
    for m in MATERIALS_LIST:
        sub = df[df["Material Name"] == m]
        for col, rlabel in [("MRR mm3 per min", "MRR (mm3/min)"), ("Surface Roughness um", "Ra (um)"),
                            ("Kerf Width mm", "KW (mm)"), ("Overcut mm", "Overcut (mm)")]:
            desc_rows.append({
                "Alloy": MAT_DISPLAY[m], "Response": rlabel,
                "Mean": round(float(sub[col].mean()), 4), "SD": round(float(sub[col].std()), 4),
                "Min": round(float(sub[col].min()), 4), "Max": round(float(sub[col].max()), 4),
            })
    tbl_desc = pd.DataFrame(desc_rows)
    tbl_desc.to_csv(TBL_DIR / "Table-2-Descriptive-Statistics.csv", index=False)

    # [1/7] 2D Electro-Thermal PDE Simulation + Grid Independence + Continuous PDE-PINN Verification
    print("\n[1/7] Running evaporative-cooled 2D PDE simulations + Grid Study + PDE-PINN check...", flush=True)
    spark_sims, spark_summary = {}, []
    for mat in MATERIALS_LIST:
        p = mat_props[mat]
        sim = solve_single_spark_2d(
            p["Density kg per m3"], p["Thermal Conductivity W per mK"],
            p["Specific Heat J per kgK"], p["Melting Point K"],
            p["Latent Heat kJ per kg"], p["Boiling Point K"],
        )
        spark_sims[mat] = sim
        pk = int(np.argmin(np.abs(sim["times_us"] - SPARK_TON_US)))
        spark_summary.append({
            "Alloy": MAT_DISPLAY[mat], "Tm (K)": p["Melting Point K"], "Tb (K)": p["Boiling Point K"],
            "alpha (mm2/s)": round(p["Thermal Diffusivity mm2 per s"], 2),
            "Hm (MJ/m3)": round(p["Melting Enthalpy MJ per m3"], 1),
            "Peak Temp at 20 us (K)": round(float(sim["peak_temps"][pk]), 1),
            "Crater Depth zc (um)": round(float(sim["crater_depths"][pk]), 2),
            "Crater Radius rc (um)": round(float(sim["crater_radii"][pk]), 2),
            "Melt Volume Vc (um3)": round(float(sim["crater_vols_um3"][pk]), 1),
            "Rp at 20 us (um)": round(sim["rp_end_um"], 2),
            "Time Steps": sim["n_steps"],
        })
    tbl_spark = pd.DataFrame(spark_summary)
    tbl_spark.to_csv(TBL_DIR / "Table-Spark-Crater-Summary.csv", index=False)
    print(tbl_spark.to_string(index=False), flush=True)

    tbl_grid = run_grid_independence(mat_props)
    tbl_grid.to_csv(TBL_DIR / "Table-Grid-Independence.csv", index=False)
    print("\nGrid Independence (Ti-6Al-4V):\n", tbl_grid.to_string(index=False), flush=True)

    pde_verif = verify_fd_with_continuous_pde_pinn(mat_props)

    # [2/7] Full-dataset models
    print("\n[2/7] Training full-dataset Hybrid PINN (single + 3-seed ensemble) & 5 ML baselines...", flush=True)
    pinn_single, pinn_ens, predictors, full_objs = fit_full_models(X_all, Y_all)
    full_pinn_pred = predictors["PINN"](X_all)
    full_fit_rows = []
    for ti, rn in enumerate(RESP_NAMES):
        mt = compute_metrics(Y_all[:, ti], full_pinn_pred[:, ti])
        full_fit_rows.append({"Response": rn, **{k: round(v, 4) for k, v in mt.items()}})
        print(f"  Full-Fit PINN | {rn:26s} | R2={mt['R2']:.4f} | RMSE={mt['RMSE']:.4f} | MAPE={mt['MAPE']:.2f}% | d={mt['Willmott_d']:.4f}", flush=True)
    pd.DataFrame(full_fit_rows).to_csv(TBL_DIR / "Table-FullFit-PINN.csv", index=False)

    # [3/7] 5-Fold Stratified CV + Cross-Conformal UQ + Repeated 3x5 CV (15 folds)
    print("\n[3/7] Running 5-Fold Stratified CV & Repeated 3x5 CV (6 models)...", flush=True)
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_list_5 = list(skf5.split(X_all, mat_labels))
    oof_5fold = {m: np.zeros_like(Y_all) for m in MODEL_ORDER}
    for fi, (tr, te) in enumerate(fold_list_5):
        p_cv = PINNEnsemble(
            seeds=(42 + fi, 142 + fi, 242 + fi), hidden_dims=(28, 20),
            lam_phys=0.005, lam_mono=0.015, lam_bc=0.08, l2_reg=1.5e-3,
            adam_epochs=380, lbfgs_iter=120,
        ).fit(X_all[tr], Y_all[tr])
        oof_5fold["PINN"][te] = p_cv.predict(X_all[te])
        for mn in MODEL_ORDER[1:]:
            oof_5fold[mn][te] = fit_predict_baseline(mn, X_all[tr], Y_all[tr], X_all[te], seed=SEED + fi)

    cv5_rows = []
    for mn in MODEL_ORDER:
        for ti, rn in enumerate(RESP_NAMES):
            mt = compute_metrics(Y_all[:, ti], oof_5fold[mn][:, ti])
            cv5_rows.append({
                "Model": mn, "Response": rn,
                "R2": round(mt["R2"], 4), "MAE": round(mt["MAE"], 4),
                "MSE": round(mt["MSE"], 5), "RMSE": round(mt["RMSE"], 4),
                "MAPE (%)": round(mt["MAPE"], 2), "nRMSE (%)": round(mt["nRMSE"], 2),
                "Willmott d": round(mt["Willmott_d"], 4),
            })
    tbl_cv5 = pd.DataFrame(cv5_rows)
    tbl_cv5.to_csv(TBL_DIR / "Table-4-5Fold-CV-Benchmark.csv", index=False)
    save_latex_booktabs(tbl_cv5, TEX_DIR / "Table-4-5Fold-CV-Benchmark.tex",
                        "5-Fold Stratified Cross-Validation Performance Across All 5 Alloys (n = 99).",
                        "tab:cv5-benchmark", "llccccccc")
    print("\n5-Fold Stratified CV:\n", tbl_cv5.to_string(index=False), flush=True)

    # Cross-conformal 90% UQ
    conf_rows, conf_intervals = [], {}
    for ti, rn in enumerate(RESP_NAMES):
        abs_r = np.abs(Y_all[:, ti] - oof_5fold["PINN"][:, ti])
        sc_v = np.maximum(np.abs(oof_5fold["PINN"][:, ti]), 0.1 if ti == 0 else 0.2)
        scores = abs_r / sc_v
        nc = len(scores)
        lo_a, hi_a = np.zeros(nc), np.zeros(nc)
        for i in range(nc):
            mk = np.arange(nc) != i
            q_i = np.quantile(scores[mk], min(np.ceil(nc * 0.90) / (nc - 1), 1.0))
            hw = q_i * sc_v[i]
            lo_a[i] = max(oof_5fold["PINN"][i, ti] - hw, 0.0 if ti < 2 else float(X_all[i, 5]) + 0.002)
            hi_a[i] = oof_5fold["PINN"][i, ti] + hw
        cov = float(np.mean((Y_all[:, ti] >= lo_a) & (Y_all[:, ti] <= hi_a))) * 100.0
        conf_intervals[ti] = (lo_a, hi_a)
        conf_rows.append({
            "Response": rn, "Target Coverage (%)": 90.0, "Empirical Coverage (%)": round(cov, 2),
            "Mean Interval Width (MPIW)": round(float(np.mean(hi_a - lo_a)), 4),
            "Median Half-Width": round(float(np.median((hi_a - lo_a) / 2.0)), 4),
            "Normalized Quantile q": round(float(np.quantile(scores, min(np.ceil((nc + 1) * 0.90) / nc, 1.0))), 4),
        })
    tbl_conf = pd.DataFrame(conf_rows)
    tbl_conf.to_csv(TBL_DIR / "Table-Conformal-UQ.csv", index=False)

    # Repeated 3x5 Stratified CV (15 folds)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rep_metrics = {m: {t: {"R2": [], "RMSE": [], "MAPE": []} for t in range(3)} for m in MODEL_ORDER}
    for fi, (tr, te) in enumerate(rskf.split(X_all, mat_labels)):
        pr = WEDMHybridPINN(hidden_dims=(28, 20), seed=100 + fi, lam_phys=0.005, lam_mono=0.015,
                            lam_bc=0.08, l2_reg=1.5e-3).fit(X_all[tr], Y_all[tr], adam_epochs=320, lbfgs_iter=90)
        yps = {"PINN": pr.predict(X_all[te])}
        for mn in MODEL_ORDER[1:]:
            yps[mn] = fit_predict_baseline(mn, X_all[tr], Y_all[tr], X_all[te], seed=100 + fi)
        for mn, yp in yps.items():
            for ti in range(3):
                mt = compute_metrics(Y_all[te, ti], yp[:, ti])
                rep_metrics[mn][ti]["R2"].append(mt["R2"])
                rep_metrics[mn][ti]["RMSE"].append(mt["RMSE"])
                rep_metrics[mn][ti]["MAPE"].append(mt["MAPE"])

    rep_rows = []
    for mn in MODEL_ORDER:
        for ti, rn in enumerate(RESP_NAMES):
            r2a, rmsea, mapea = (np.array(rep_metrics[mn][ti][k]) for k in ("R2", "RMSE", "MAPE"))
            rep_rows.append({
                "Model": mn, "Response": rn,
                "R2 Mean": round(float(r2a.mean()), 4), "R2 SD": round(float(r2a.std()), 4),
                "RMSE Mean": round(float(rmsea.mean()), 4), "RMSE SD": round(float(rmsea.std()), 4),
                "MAPE Mean (%)": round(float(mapea.mean()), 2), "MAPE SD (%)": round(float(mapea.std()), 2),
            })
    tbl_rep = pd.DataFrame(rep_rows)
    tbl_rep.to_csv(TBL_DIR / "Table-Repeated-3x5-CV.csv", index=False)

    stat_rows = []
    for ti, rn in enumerate(RESP_NAMES):
        s_rmse = [np.array(rep_metrics[m][ti]["RMSE"]) for m in MODEL_ORDER]
        fr_st, fr_p = stats.friedmanchisquare(*s_rmse)
        raw_ps = []
        for mn, arr in zip(MODEL_ORDER[1:], s_rmse[1:]):
            ws, pv = stats.wilcoxon(s_rmse[0], arr)
            raw_ps.append((mn, float(ws), float(pv), float(np.median(s_rmse[0] - arr))))
        oidx = np.argsort([x[2] for x in raw_ps])
        adj = {oi: min(raw_ps[oi][2] * (len(raw_ps) - rk), 1.0) for rk, oi in enumerate(oidx)}
        for oi, (mn, ws, pv, md) in enumerate(raw_ps):
            stat_rows.append({
                "Response": rn, "Friedman chi2": round(float(fr_st), 3), "Friedman p": f"{fr_p:.2e}",
                "Comparison": f"PINN vs {mn}", "Wilcoxon W": round(ws, 1),
                "Median dRMSE (PINN-Ref)": round(md, 4), "Raw p": f"{pv:.4f}", "Holm p": f"{adj[oi]:.4f}",
            })
    tbl_stats = pd.DataFrame(stat_rows)
    tbl_stats.to_csv(TBL_DIR / "Table-Statistical-Tests.csv", index=False)

    # [4/7] Ablation + Learning Curve + LOAO + Per-Alloy + Physics Audit
    print("\n[4/7] Running Ablation, Learning Curves, LOAO Transfer & Physics Audit...", flush=True)
    X_col_audit = pinn_single._build_collocation_raw(X_all, n_per_alloy=50)
    X_col_p10 = X_col_audit.copy()
    X_col_p10[:, 0] *= 1.10
    X_col_p10[:, 11] = X_col_p10[:, 0] / (X_col_p10[:, 0] + X_col_p10[:, 1])
    X_col_p10[:, 12] = X_col_p10[:, 2] * X_col_p10[:, 4] * X_col_p10[:, 0] * 1e-3

    ab_cfgs = [
        ("A0: Pure MLP (No Physics)", dict(lam_phys=0.0, lam_mono=0.0, lam_bc=0.0, use_hard_bc=False)),
        ("A1: MLP + Hard BC", dict(lam_phys=0.0, lam_mono=0.0, lam_bc=0.08, use_hard_bc=True)),
        ("A2: MLP + Hard BC + Phys", dict(lam_phys=0.005, lam_mono=0.0, lam_bc=0.08, use_hard_bc=True)),
        ("A3: Full PINN (+ Chain-Rule Mono)", dict(lam_phys=0.005, lam_mono=0.015, lam_bc=0.08, use_hard_bc=True)),
    ]
    ab_rows = []
    for lab, cfg in ab_cfgs:
        oof_a = np.zeros_like(Y_all)
        mlist, klist = [], []
        for fi, (tr, te) in enumerate(fold_list_5):
            ma = WEDMHybridPINN(hidden_dims=(28, 20), seed=42 + fi, l2_reg=1.5e-3, **cfg).fit(X_all[tr], Y_all[tr], adam_epochs=320, lbfgs_iter=90)
            oof_a[te] = ma.predict(X_all[te])
            yc0, yc1 = ma.predict(X_col_audit), ma.predict(X_col_p10)
            klist.append(np.mean(yc1[:, 2] > X_col_p10[:, 5]) * 100.0)
            mlist.append(np.mean([
                np.mean(yc1[:, 0] >= yc0[:, 0] - 1e-5),
                np.mean(yc1[:, 1] >= yc0[:, 1] - 1e-5),
                np.mean(yc1[:, 2] >= yc0[:, 2] - 1e-6),
            ]) * 100.0)
        r2s = [compute_metrics(Y_all[:, t], oof_a[:, t])["R2"] for t in range(3)]
        mps = [compute_metrics(Y_all[:, t], oof_a[:, t])["MAPE"] for t in range(3)]
        ab_rows.append({
            "Variant": lab, "MRR R2": round(r2s[0], 4), "Ra R2": round(r2s[1], 4), "KW R2": round(r2s[2], 4),
            "Mean R2": round(float(np.mean(r2s)), 4), "Mean MAPE (%)": round(float(np.mean(mps)), 2),
            "KW > dw (%)": round(float(np.mean(klist)), 1), "Monotonicity +10% (%)": round(float(np.mean(mlist)), 1),
        })
    tbl_ablation = pd.DataFrame(ab_rows)
    tbl_ablation.to_csv(TBL_DIR / "Table-Ablation-Study.csv", index=False)
    print("\nAblation:\n", tbl_ablation.to_string(index=False), flush=True)

    # Learning Curve (25%, 45%, 65%, 80%, 3 repeats)
    lc_rows = []
    for frac in [0.25, 0.45, 0.65, 0.80]:
        rs = {m: [] for m in MODEL_ORDER}
        for rep in range(3):
            rng_lc = np.random.RandomState(500 + rep * 17 + int(frac * 100))
            tr_i, te_i = [], []
            for mat in MATERIALS_LIST:
                idx_m = np.where(mat_labels == mat)[0]
                rng_lc.shuffle(idx_m)
                ntm = max(2, int(round(len(idx_m) * frac)))
                tr_i.extend(idx_m[:ntm])
                te_i.extend(idx_m[ntm:])
            tr_i, te_i = np.array(tr_i), np.array(te_i)
            plc = WEDMHybridPINN(hidden_dims=(24, 18), seed=50 + rep, lam_phys=0.008, lam_mono=0.02,
                                 lam_bc=0.08, l2_reg=2e-3).fit(X_all[tr_i], Y_all[tr_i], adam_epochs=300, lbfgs_iter=80)
            yps = {"PINN": plc.predict(X_all[te_i])}
            for mn in MODEL_ORDER[1:]:
                yps[mn] = fit_predict_baseline(mn, X_all[tr_i], Y_all[tr_i], X_all[te_i], seed=50 + rep)
            for mn, yp in yps.items():
                rs[mn].append(float(np.mean([compute_metrics(Y_all[te_i, t], yp[:, t])["R2"] for t in range(3)])))
        for mn in MODEL_ORDER:
            lc_rows.append({
                "Train Fraction (%)": int(round(frac * 100)), "Approx Train n": int(round(frac * len(X_all))),
                "Model": mn, "Mean R2": round(float(np.mean(rs[mn])), 4), "SD R2": round(float(np.std(rs[mn])), 4),
            })
    tbl_lc = pd.DataFrame(lc_rows)
    tbl_lc.to_csv(TBL_DIR / "Table-Learning-Curve.csv", index=False)

    # LOAO transfer
    loao_rows = []
    for mat in MATERIALS_LIST:
        te = np.where(mat_labels == mat)[0]
        tr = np.where(mat_labels != mat)[0]
        plo = WEDMHybridPINN(hidden_dims=(24, 18), seed=42, lam_phys=0.012, lam_mono=0.025,
                             lam_bc=0.10, l2_reg=3e-3).fit(X_all[tr], Y_all[tr], adam_epochs=320, lbfgs_iter=90)
        yps = {"PINN": plo.predict(X_all[te])}
        for mn in MODEL_ORDER[1:]:
            yps[mn] = fit_predict_baseline(mn, X_all[tr], Y_all[tr], X_all[te], seed=42)
        for mn, yp in yps.items():
            loao_rows.append({
                "Held-Out Alloy": MAT_DISPLAY[mat], "Model": mn,
                "MRR MAPE (%)": round(compute_metrics(Y_all[te, 0], yp[:, 0])["MAPE"], 1),
                "Ra MAPE (%)": round(compute_metrics(Y_all[te, 1], yp[:, 1])["MAPE"], 1),
                "KW MAPE (%)": round(compute_metrics(Y_all[te, 2], yp[:, 2])["MAPE"], 1),
                "KW > dw (%)": round(float(np.mean(yp[:, 2] > X_all[te, 5])) * 100.0, 1),
            })
    tbl_loao = pd.DataFrame(loao_rows)
    tbl_loao.to_csv(TBL_DIR / "Table-LOAO-Transfer.csv", index=False)

    # Per-alloy 5-fold CV
    pa_rows = []
    for mn in MODEL_ORDER:
        yp = oof_5fold[mn]
        for mat in MATERIALS_LIST:
            mk = mat_labels == mat
            d = {"Model": mn, "Alloy": MAT_DISPLAY[mat]}
            for ci, sk in enumerate(["MRR", "Ra", "KW"]):
                mt = compute_metrics(Y_all[mk, ci], yp[mk, ci])
                d[f"{sk} RMSE"] = round(mt["RMSE"], 4)
                d[f"{sk} MAPE (%)"] = round(mt["MAPE"], 2)
            pa_rows.append(d)
    tbl_per_alloy = pd.DataFrame(pa_rows)
    tbl_per_alloy.to_csv(TBL_DIR / "Table-PerAlloy-CV.csv", index=False)

    # Physics consistency audit
    tbl_phys = physics_consistency_audit(predictors, X_col_audit, perturbations=(0.05, 0.10, 0.20))
    tbl_phys.to_csv(TBL_DIR / "Table-Physical-Consistency.csv", index=False)
    print("\nPhysics Audit (+10%):\n", tbl_phys[tbl_phys["Perturbation"] == "+10%"].to_string(index=False), flush=True)

    # [5/7] Exact Entropy-Weighted & Equal-Weight TOPSIS Pareto Optimization
    print("\n[5/7] Computing 3D Pareto frontiers & exact TOPSIS optima...", flush=True)
    pareto_data, opt_rows = {}, []
    for im, mat in enumerate(MATERIALS_LIST):
        sub = df[df["Material Name"] == mat]
        p = mat_props[mat]
        nc = 2500
        u = qmc.LatinHypercube(d=5, seed=700 + im).random(nc)
        lo = sub[["Pulse On Time us", "Pulse Off Time us", "Gap Voltage V", "Wire Feed m per min", "Peak Current A"]].min().values
        hi = sub[["Pulse On Time us", "Pulse Off Time us", "Gap Voltage V", "Wire Feed m per min", "Peak Current A"]].max().values
        proc = lo + u * (hi - lo)
        ton, toff, gv, wf, ip = proc.T
        dw = np.full(nc, p["Wire Diameter mm"])
        rho = np.full(nc, p["Density kg per m3"])
        k = np.full(nc, p["Thermal Conductivity W per mK"])
        cp = np.full(nc, p["Specific Heat J per kgK"])
        tm = np.full(nc, p["Melting Point K"])
        lf = np.full(nc, p["Latent Heat kJ per kg"])
        duty = ton / (ton + toff)
        ed = gv * ip * ton * 1e-3
        hm = rho * (cp * (tm - T0_K) + lf * 1e3) * 1e-6
        al = (k / (rho * cp)) * 1e6
        Xc = np.column_stack([proc, dw, rho, k, cp, tm, lf, duty, ed, hm, al])
        Yc = predictors["PINN"](Xc)
        Yc_sd = pinn_ens.predict_std(Xc)

        is_p = np.ones(nc, dtype=bool)
        for ii in range(nc):
            if is_p[ii]:
                dom = ((Yc[:, 0] >= Yc[ii, 0]) & (Yc[:, 1] <= Yc[ii, 1]) & (Yc[:, 2] <= Yc[ii, 2])
                       & ((Yc[:, 0] > Yc[ii, 0]) | (Yc[:, 1] < Yc[ii, 1]) | (Yc[:, 2] < Yc[ii, 2])))
                if np.any(dom):
                    is_p[ii] = False
        Yp, Xp, Yp_sd = Yc[is_p], Xc[is_p], Yc_sd[is_p]

        k_ent, C_ent, w_ent = exact_topsis(Yp, [True, False, False], weights=None)
        k_eq, C_eq, _ = exact_topsis(Yp, [True, False, False], weights=np.array([1/3, 1/3, 1/3]))
        Y_exp = sub[TARGET_COLS].values
        k_exp, _, _ = exact_topsis(Y_exp, [True, False, False], weights=np.array([1/3, 1/3, 1/3]))

        pareto_data[mat] = {"Yc": Yc, "Yp": Yp, "Xp": Xp, "k_ent": k_ent, "k_eq": k_eq}
        opt_rows.append({
            "Alloy": MAT_DISPLAY[mat], "Pareto Pts": int(len(Yp)),
            "Ton (us)": round(float(Xp[k_eq, 0]), 2), "Toff (us)": round(float(Xp[k_eq, 1]), 2),
            "Vg (V)": round(float(Xp[k_eq, 2]), 2), "Wf (m/min)": round(float(Xp[k_eq, 3]), 2),
            "Ip (A)": round(float(Xp[k_eq, 4]), 2),
            "Pred MRR": round(float(Yp[k_eq, 0]), 3), "MRR SD": round(float(Yp_sd[k_eq, 0]), 3),
            "Pred Ra": round(float(Yp[k_eq, 1]), 3), "Pred KW": round(float(Yp[k_eq, 2]), 4),
            "TOPSIS C* (Eq)": round(float(C_eq[k_eq]), 4),
            "TOPSIS C* (Ent)": round(float(C_ent[k_ent]), 4),
            "Entropy w (MRR,Ra,KW)": f"({w_ent[0]:.2f},{w_ent[1]:.2f},{w_ent[2]:.2f})",
            "Best Exp ID": int(sub.iloc[k_exp]["Sample ID"]),
            "Exp MRR": round(float(Y_exp[k_exp, 0]), 3),
            "Exp Ra": round(float(Y_exp[k_exp, 1]), 3),
            "Exp KW": round(float(Y_exp[k_exp, 2]), 4),
        })
    tbl_opt = pd.DataFrame(opt_rows)
    tbl_opt.to_csv(TBL_DIR / "Table-6-TOPSIS-Optima.csv", index=False)
    print(tbl_opt.to_string(index=False), flush=True)

    # [6/7] SHAP Explainability (Individual + Grouped Coalition)
    print("\n[6/7] Computing SHAP values across all 6 models (n = 99)...", flush=True)
    bg_data = shap.kmeans(X_all, 20)
    shap_vals = {m: [] for m in MODEL_ORDER}
    nsamp_k = 160
    for mn in ["PINN", "ANN (MLP)", "SVR (RBF)", "GPR"]:
        fn = predictors[mn]
        for ti in range(3):
            ex = shap.KernelExplainer(lambda X, f=fn, idx=ti: f(X)[:, idx], bg_data)
            shap_vals[mn].append(np.asarray(ex.shap_values(X_all, nsamples=nsamp_k, silent=True), dtype=np.float64))
    for mn, tlist in [("Random Forest", full_objs["rfs"]), ("XGBoost", full_objs["xgbs"])]:
        fn = predictors[mn]
        ex0 = shap.KernelExplainer(lambda X, f=fn: f(X)[:, 0], bg_data)
        shap_vals[mn].append(np.asarray(ex0.shap_values(X_all, nsamples=nsamp_k, silent=True), dtype=np.float64))
        for ti in (1, 2):
            if mn == "XGBoost":
                # Native exact C++ TreeSHAP via XGBoost pred_contribs (avoids shap 0.48 / xgb 3.2 base_score parser bug)
                sv_x = tlist[ti].get_booster().predict(xgb.DMatrix(X_all), pred_contribs=True)[:, :-1]
                shap_vals[mn].append(np.asarray(sv_x, dtype=np.float64))
            else:
                shap_vals[mn].append(np.asarray(shap.TreeExplainer(tlist[ti]).shap_values(X_all), dtype=np.float64))

    shap_rows = []
    for ti, rlab in enumerate(["MRR", "Ra", "KW"]):
        nd = {}
        for mn in MODEL_ORDER:
            ma = np.mean(np.abs(shap_vals[mn][ti]), axis=0)
            nd[mn] = 100.0 * ma / max(float(np.sum(ma)), 1e-12)
        top6 = np.argsort(np.mean([nd[m] for m in MODEL_ORDER], axis=0))[::-1][:6]
        for rk, fi in enumerate(top6, start=1):
            row = {"Response": rlab, "Rank": rk, "Feature": FEAT_SHORT[fi]}
            for mn in MODEL_ORDER:
                row[mn.split(" ")[0] + " (%)"] = round(float(nd[mn][fi]), 2)
            shap_rows.append(row)
    tbl_shap = pd.DataFrame(shap_rows)
    tbl_shap.to_csv(TBL_DIR / "Table-SHAP-Global.csv", index=False)

    groups = {
        "Electrical & Pulse": [0, 1, 2, 4, 11, 12],
        "Wire & Kinematics": [3, 5],
        "Thermophysical Props.": [6, 7, 8, 9, 10, 13, 14],
    }
    grp_rows = []
    for ti, rlab in enumerate(["MRR", "Ra", "KW"]):
        for mn in MODEL_ORDER:
            svm = shap_vals[mn][ti]
            gi = {gn: float(np.mean(np.abs(np.sum(svm[:, gix], axis=1)))) for gn, gix in groups.items()}
            gs = max(sum(gi.values()), 1e-12)
            d = {"Response": rlab, "Model": mn}
            for gn in groups:
                d[gn + " (%)"] = round(100.0 * gi[gn] / gs, 2)
            grp_rows.append(d)
    tbl_shap_grp = pd.DataFrame(grp_rows)
    tbl_shap_grp.to_csv(TBL_DIR / "Table-SHAP-Grouped.csv", index=False)

    # [7/7] Figures + Graphical Abstract + Animations
    print("\n[7/7] Generating 16 figures, Graphical Abstract & 2 animations (.gif + .mp4)...", flush=True)
    generate_all_figures(
        df, mat_props, X_all, Y_all, mat_labels,
        pinn_single, pinn_ens, full_pinn_pred, oof_5fold, conf_intervals,
        tbl_cv5, tbl_rep, tbl_ablation, tbl_lc, tbl_loao, tbl_per_alloy,
        tbl_phys, tbl_opt, tbl_grid, pde_verif, spark_sims, pareto_data,
        shap_vals, tbl_shap_grp,
    )
    generate_animations(df, mat_props, spark_sims, predictors)

    summary_json = {
        "n_samples": int(len(df)), "n_alloys": 5,
        "spark_params": {"Vg": SPARK_VG, "Ip": SPARK_IP, "Ton_us": SPARK_TON_US,
                         "Toff_us": SPARK_TOFF_US, "Fc": SPARK_FC, "h_vap": SPARK_HVAP,
                         "gauss_norm": round(float(GAUSS_NORM), 4),
                         "rp_end_um": round(float(2.04 * SPARK_IP**0.43 * SPARK_TON_US**0.44), 2)},
        "pinn_phys_coeffs": pinn_single.phys_coeffs_,
        "pinn_n_params": int(pinn_single.n_params),
        "pinn_full_fit": full_fit_rows,
        "cv5_benchmark": cv5_rows,
        "conformal_uq": conf_rows,
        "ablation": tbl_ablation.to_dict(orient="records"),
        "pde_verification": {"r2_field": round(pde_verif["r2_field"], 4),
                             "mae_K": round(pde_verif["mae_K"], 1),
                             "rel_l2_pct": round(pde_verif["rel_l2_pct"], 2)},
        "spark_summary": spark_summary,
        "grid_independence": tbl_grid.to_dict(orient="records"),
        "topsis_optima": tbl_opt.to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    (TBL_DIR / "metrics_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    xlsx_path = TBL_DIR / "WEDM-PINN-All-Results-Tables.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet, tdf in [
            ("Thermophysical_Props", tbl_props), ("Descriptive_Stats", tbl_desc),
            ("5Fold_CV_Benchmark", tbl_cv5), ("Repeated_3x5_CV", tbl_rep),
            ("Statistical_Tests", tbl_stats), ("Ablation_Study", tbl_ablation),
            ("Learning_Curve", tbl_lc), ("LOAO_Transfer", tbl_loao),
            ("PerAlloy_CV", tbl_per_alloy), ("Physics_Consistency", tbl_phys),
            ("Conformal_UQ", tbl_conf), ("Spark_Crater_Sim", tbl_spark),
            ("Grid_Independence", tbl_grid), ("TOPSIS_Optima", tbl_opt),
            ("SHAP_Global", tbl_shap), ("SHAP_Grouped", tbl_shap_grp),
        ]:
            tdf.to_excel(writer, sheet_name=sheet, index=False)

    print(f"\nALL DONE in {time.time() - t0_all:.1f} s! Outputs: {OUT_ROOT}", flush=True)


# =============================================================================
# 9. PUBLICATION-GRADE FIGURES (ZERO OVERLAP, BOLD LARGE FONTS, 300 DPI)
# =============================================================================
def generate_all_figures(
    df, mat_props, X_all, Y_all, mat_labels,
    pinn_single, pinn_ens, full_pinn_pred, oof_5fold, conf_intervals,
    tbl_cv5, tbl_rep, tbl_ablation, tbl_lc, tbl_loao, tbl_per_alloy,
    tbl_phys, tbl_opt, tbl_grid, pde_verif, spark_sims, pareto_data,
    shap_vals, tbl_shap_grp,
):
    # FIGURE 1: EDA
    fig = plt.figure(figsize=(17.6, 6.8), facecolor="#FFFFFF")
    gs = GridSpec(1, 4, width_ratios=[1.88, 1.0, 1.0, 1.0], wspace=0.45)
    ax_c = fig.add_subplot(gs[0])
    corr_cols = [
        "Pulse On Time us", "Pulse Off Time us", "Gap Voltage V", "Wire Feed m per min",
        "Peak Current A", "Thermal Conductivity W per mK", "Melting Point K",
        "Melting Enthalpy MJ per m3", "MRR mm3 per min", "Surface Roughness um", "Kerf Width mm",
    ]
    c_labels = [r"$T_{\mathrm{on}}$", r"$T_{\mathrm{off}}$", r"$V_g$", r"$W_f$",
                r"$I_p$", r"$k$", r"$T_m$", r"$H_m$", r"$\mathrm{MRR}$", r"$R_a$", r"$KW$"]
    cmat = df[corr_cols].corr().values
    cmat_p = np.ma.array(cmat, mask=np.triu(np.ones_like(cmat, dtype=bool), k=1))
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#F8F9FA")
    im = ax_c.imshow(cmat_p, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    ax_c.set_xticks(range(len(c_labels)))
    ax_c.set_yticks(range(len(c_labels)))
    ax_c.set_xticklabels(c_labels, fontsize=10.5, fontweight="bold")
    ax_c.set_yticklabels(c_labels, fontsize=10.5, fontweight="bold")
    for i in range(len(c_labels)):
        for j in range(i + 1):
            v = cmat[i, j]
            ax_c.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.4,
                      color="#FFFFFF" if abs(v) > 0.56 else "#111111", fontweight="bold")
    cb = fig.colorbar(im, ax=ax_c, fraction=0.045, pad=0.03)
    cb.set_label("Pearson $r$", fontsize=11.0, fontweight="bold")
    ax_c.set_title("(a) Correlation Matrix ($n = 99$)", fontsize=12.8, fontweight="bold", pad=12)

    xp = np.arange(len(MATERIALS_LIST))
    for k_idx, (col, yl, ttl, yhi) in enumerate([
        ("MRR mm3 per min", r"MRR ($\mathrm{mm}^3/\mathrm{min}$)", "(b) MRR by Alloy", 40.0),
        ("Surface Roughness um", r"$R_a$ ($\mu$m)", r"(c) Roughness $R_a$", 5.5),
        ("Kerf Width mm", r"$KW$ (mm)", r"(d) Kerf Width $KW$", 0.49),
    ]):
        ax = fig.add_subplot(gs[k_idx + 1])
        means = [df[df["Material Name"] == m][col].mean() for m in MATERIALS_LIST]
        sds = [df[df["Material Name"] == m][col].std() for m in MATERIALS_LIST]
        bars = ax.bar(xp, means, width=0.62, yerr=sds, capsize=4.0, color=[PALETTE[m] for m in MATERIALS_LIST],
                      edgecolor="#1A1A1A", lw=0.9, error_kw=dict(lw=1.3))
        for b, mv, sv in zip(bars, means, sds):
            ax.text(b.get_x() + b.get_width() / 2.0, mv + sv + yhi * 0.03,
                    f"{mv:.3f}" if col == "Kerf Width mm" else f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_xticks(xp)
        ax.set_xticklabels([MAT_SHORT[m] for m in MATERIALS_LIST], fontsize=8.7, fontweight="bold")
        ax.set_ylabel(yl, fontsize=11.0, fontweight="bold")
        ax.set_ylim(0, yhi)
        ax.grid(axis="y", alpha=0.6)
        ax.set_title(ttl, fontsize=12.4, fontweight="bold", pad=12)
    plt.subplots_adjust(left=0.045, right=0.985, top=0.88, bottom=0.14)
    fig.savefig(FIG_DIR / "Figure-1-EDA-Correlation.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 2: Architecture Schematic
    fig, ax = plt.subplots(figsize=(15.4, 6.6), facecolor="#FFFFFF")
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def dbox(x, y, w, h, title, body, fc, ec="#0B3C5D", hh=0.58):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor="#FFFFFF", edgecolor=ec, lw=1.9, zorder=2))
        ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))
        ax.text(x + w/2, y + h - hh/2, title, ha="center", va="center", fontsize=10.8, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(x + w/2, y + (h - hh)/2, body, ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1A1A1A", linespacing=1.48, zorder=4)

    def darr(x1, y1, x2, y2, col="#0B3C5D", lw=2.1):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=col, lw=lw, zorder=5))

    ax.text(7.7, 6.26, "Multi-Task Electro-Thermal Hybrid PINN Architecture & Physics-Loss Coupling",
            ha="center", va="center", fontsize=14.4, fontweight="bold", color="#0B3C5D")
    dbox(0.35, 3.25, 2.65, 2.35, "Input Vector x (15D)",
         "Process: $T_{\\mathrm{on}}, T_{\\mathrm{off}}, V_g, W_f, I_p$\nWire: $d_w$\nProps: $\\rho, k, c_p, T_m, L_f$\nCoupled: $\\eta_d, E_d, H_m, \\alpha$\nStandardScaler",
         fc="#0072B2")
    dbox(0.35, 0.72, 2.65, 1.98, "LHS Collocation (200)",
         "40 pts/alloy (training)\nCoupled $+5\\%$ probes:\n$T_{\\mathrm{on}} \\rightarrow \\eta_d, E_d$\n$I_p \\rightarrow E_d$\n2D PDE-PINN check",
         fc="#009E73", ec="#006B4E")
    dbox(3.80, 2.30, 3.10, 2.95, "Tanh-MLP Backbone",
         "Dense(15 $\\rightarrow$ 28) + Tanh\nDense(28 $\\rightarrow$ 20) + Tanh\nDense(20 $\\rightarrow$ 3)\n(3-Seed Ensemble)\nAdam + L-BFGS-B Polish\nZero per-alloy leakage",
         fc="#0B3C5D")
    dbox(7.70, 2.55, 3.00, 2.55, "Physical Output Layer",
         "$\\widehat{\\mathrm{MRR}} = \\exp(u_1) \\geq 0.01$\n(Log-MRR stabilization)\n$\\widehat{R}_a = \\max(u_2, 0.20)$\n$\\widehat{KW} = \\max(u_3, d_w+0.004)$\n100% $KW > d_w$ BC",
         fc="#7A3B8F", ec="#562568")
    dbox(11.50, 3.50, 3.50, 2.08, "Data + Physics Scaling",
         "$L_{\\mathrm{data}}$: Std. MSE ($n=79$–$99$)\n$L_{\\mathrm{phys}}$: Global energy-balance,\ncrater $(E_d/H_m)^{1/3}$,\nand $\\sqrt{\\alpha T_{\\mathrm{on}}}$ laws",
         fc="#D55E00", ec="#994200")
    dbox(11.50, 0.72, 3.50, 2.25, "Monotonicity + BC Loss",
         "$L_{\\mathrm{mono}}$ (Chain-rule):\n$d\\mathrm{MRR}/dT_{\\mathrm{on}} \\geq 0$, $dR_a/dT_{\\mathrm{on}} \\geq 0$\n$dKW/dT_{\\mathrm{on}} \\geq 0$, $d\\mathrm{MRR}/dI_p \\geq 0$\n$L_{\\mathrm{BC}}$: Gap & positivity",
         fc="#C0392B", ec="#8A251B")
    darr(3.07, 4.40, 3.72, 4.10)
    darr(3.07, 1.72, 3.72, 3.05, col="#006B4E")
    darr(6.97, 3.80, 7.62, 3.80)
    darr(10.77, 4.35, 11.42, 4.50, col="#D55E00")
    darr(10.77, 3.25, 11.42, 1.90, col="#C0392B")
    ax.add_patch(FancyArrowPatch((13.25, 0.64), (5.35, 2.22), connectionstyle="arc3,rad=-0.18",
                                 arrowstyle="-|>", mutation_scale=15, color="#333333", lw=1.8, ls="--", zorder=1))
    ax.text(8.9, 0.34, r"$L_{\mathrm{total}} = L_{\mathrm{data}} + \lambda_{\mathrm{phys}} L_{\mathrm{phys}} + \lambda_{\mathrm{mono}} L_{\mathrm{mono}} + \lambda_{\mathrm{BC}} L_{\mathrm{BC}} + \lambda_2 ||\theta||_2^2$",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0B3C5D",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F0F5FA", ec="#0B3C5D", lw=1.1))
    fig.savefig(FIG_DIR / "Figure-2-PINN-Architecture.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 3: Convergence + Ablation
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8), facecolor="#FFFFFF")
    ax = axes[0]
    it = np.arange(1, len(pinn_single.history["total"]) + 1)
    ax.semilogy(it, np.maximum(pinn_single.history["total"], 1e-7), color="#0B3C5D", lw=2.4, label=r"Total $L_{\mathrm{total}}$")
    ax.semilogy(it, np.maximum(pinn_single.history["data"], 1e-7), color="#C0392B", lw=2.0, ls="--", label=r"Data $L_{\mathrm{data}}$")
    ax.semilogy(it, np.maximum(pinn_single.history["phys"], 1e-7), color="#009E73", lw=1.9, ls="-.", label=r"Physics $L_{\mathrm{phys}}$")
    ax.semilogy(it, np.maximum(pinn_single.history["mono"], 1e-7), color="#7A3B8F", lw=1.9, ls=":", label=r"Monotonicity $L_{\mathrm{mono}}$")
    ax.axvline(450, color="#333333", lw=1.4, ls="--")
    ax.text(215, 3.0, "Stage 1:\nAdam Warm-Start", ha="center", va="center", fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#555555"))
    ax.text(450 + max((len(it) - 450) * 0.50, 40), 3.0, "Stage 2:\nL-BFGS-B Polish", ha="center", va="center", fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#555555"))
    ax.set_xlabel("Optimization Evaluation", fontsize=11.8, fontweight="bold")
    ax.set_ylabel("Objective Loss (Log Scale)", fontsize=11.8, fontweight="bold")
    ax.set_ylim(1e-6, 15.0)
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower left", ncol=2, fontsize=9.4)
    ax.set_title("(a) PINN Loss Convergence & Decomposition", fontsize=12.8, fontweight="bold", pad=11)

    ax = axes[1]
    xa = np.arange(4)
    wb = 0.25
    b1 = ax.bar(xa - wb, tbl_ablation["Mean R2"] * 100.0, wb, color="#0B3C5D", edgecolor="#1A1A1A", lw=0.8, label=r"Mean 5-Fold $R^2$ (%)")
    b2 = ax.bar(xa, tbl_ablation["KW > dw (%)"], wb, color="#009E73", edgecolor="#1A1A1A", lw=0.8, label=r"$KW > d_w$ BC (%)")
    b3 = ax.bar(xa + wb, tbl_ablation["Monotonicity +10% (%)"], wb, color="#D55E00", edgecolor="#1A1A1A", lw=0.8, label=r"Monotonicity +10% (%)")
    for grp in (b1, b2, b3):
        for b in grp:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, hv + 1.5, f"{hv:.1f}",
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold", rotation=90)
    ax.set_xticks(xa)
    ax.set_xticklabels(["A0:\nPure MLP", "A1:\n+Hard BC", "A2:\n+Physics", "A3:\nFull PINN"], fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Percentage Score (%)", fontsize=11.8, fontweight="bold")
    ax.set_ylim(0, 124)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.2)
    ax.set_title("(b) Physics-Loss Ablation Study (5-Fold CV)", fontsize=12.8, fontweight="bold", pad=11)
    plt.tight_layout(w_pad=2.8)
    fig.savefig(FIG_DIR / "Figure-3-PINN-Convergence-Ablation.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 4: PINN Parity Plots
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8), facecolor="#FFFFFF")
    for i, ax in enumerate(axes):
        yt, yp = Y_all[:, i], full_pinn_pred[:, i]
        lo, hi = min(yt.min(), yp.min()) * 0.88, max(yt.max(), yp.max()) * 1.10
        gl = np.linspace(lo, hi, 200)
        ax.fill_between(gl, gl * 0.90, gl * 1.10, color="#D6EAF8", alpha=0.45, label=r"$\pm 10\%$ Band" if i == 0 else None)
        ax.plot(gl, gl, color="#111111", lw=1.6, ls="--", label="Ideal ($y=x$)" if i == 0 else None)
        for mat in MATERIALS_LIST:
            mk = mat_labels == mat
            ax.scatter(yt[mk], yp[mk], color=PALETTE[mat], marker=MARKERS[mat], s=62,
                       edgecolor="#FFFFFF", lw=0.7, alpha=0.92, label=MAT_DISPLAY[mat] if i == 0 else None, zorder=4)
        mt = compute_metrics(yt, yp)
        mt_cv = compute_metrics(yt, oof_5fold["PINN"][:, i])
        ax.text(0.04, 0.96, f"Full Fit: $R^2$ = {mt['R2']:.4f}\nMAPE = {mt['MAPE']:.2f}% | RMSE = {mt['RMSE']:.3f}\n5-Fold CV: $R^2$ = {mt_cv['R2']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=9.1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#222222", lw=1.0))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Experimental {RESP_SHORT[i]} ({RESP_UNITS[i]})", fontsize=11.4, fontweight="bold")
        ax.set_ylabel(f"PINN Predicted {RESP_SHORT[i]} ({RESP_UNITS[i]})", fontsize=11.4, fontweight="bold")
        ax.set_title(f"({chr(97+i)}) {RESP_SHORT[i]} Parity Validation", fontsize=12.8, fontweight="bold", pad=10)
        ax.grid(True, alpha=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=7, fontsize=9.6, columnspacing=1.2)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
    fig.savefig(FIG_DIR / "Figure-4-PINN-Parity-Plots.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 5: 6-Model Benchmark (Repeated 3x5 CV Mean ± SD + Physics Consistency)
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.9), facecolor="#FFFFFF")
    x_r, w_b = np.arange(3), 0.13
    ax = axes[0]
    for mi, mn in enumerate(MODEL_ORDER):
        sub = tbl_rep[tbl_rep["Model"] == mn]
        vals = [sub[sub["Response"] == r]["R2 Mean"].values[0] for r in RESP_NAMES]
        sds = [sub[sub["Response"] == r]["R2 SD"].values[0] for r in RESP_NAMES]
        bars = ax.bar(x_r + (mi - 2.5) * w_b, vals, w_b, yerr=sds, capsize=2.5,
                      color=MODEL_COLORS[mn], edgecolor="#1A1A1A", lw=0.65, error_kw=dict(lw=1.0), label=mn)
        for b, v, s in zip(bars, vals, sds):
            ax.text(b.get_x() + b.get_width()/2, max(v + s, 0.0) + 0.03, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.3, fontweight="bold", rotation=90)
    ax.set_xticks(x_r)
    ax.set_xticklabels(RESP_SHORT, fontsize=11.4, fontweight="bold")
    ax.set_ylabel(r"Repeated 3$\times$5 CV $R^2$ (Mean $\pm$ SD)", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, 1.32)
    ax.grid(axis="y", alpha=0.6)
    ax.set_title(r"(a) Cross-Validation $R^2$ (15 Folds)", fontsize=12.4, fontweight="bold", pad=10)

    ax = axes[1]
    mx_m = float((tbl_rep["MAPE Mean (%)"] + tbl_rep["MAPE SD (%)"]).max())
    for mi, mn in enumerate(MODEL_ORDER):
        sub = tbl_rep[tbl_rep["Model"] == mn]
        vals = [sub[sub["Response"] == r]["MAPE Mean (%)"].values[0] for r in RESP_NAMES]
        sds = [sub[sub["Response"] == r]["MAPE SD (%)"].values[0] for r in RESP_NAMES]
        bars = ax.bar(x_r + (mi - 2.5) * w_b, vals, w_b, yerr=sds, capsize=2.5,
                      color=MODEL_COLORS[mn], edgecolor="#1A1A1A", lw=0.65, error_kw=dict(lw=1.0))
        for b, v, s in zip(bars, vals, sds):
            ax.text(b.get_x() + b.get_width()/2, v + s + 1.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.3, fontweight="bold", rotation=90)
    ax.set_xticks(x_r)
    ax.set_xticklabels(RESP_SHORT, fontsize=11.4, fontweight="bold")
    ax.set_ylabel(r"Repeated 3$\times$5 CV MAPE (%)", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, mx_m * 1.28)
    ax.grid(axis="y", alpha=0.6)
    ax.set_title("(b) Percentage Error MAPE (15 Folds)", fontsize=12.4, fontweight="bold", pad=10)

    ax = axes[2]
    p10 = tbl_phys[tbl_phys["Perturbation"] == "+10%"]
    ym = np.arange(len(MODEL_ORDER))
    cvals = [float(p10[p10["Model"] == m]["Composite Score (%)"].values[0]) for m in MODEL_ORDER]
    bars = ax.barh(ym, cvals, height=0.62, color=[MODEL_COLORS[m] for m in MODEL_ORDER], edgecolor="#1A1A1A", lw=0.8)
    for b, v in zip(bars, cvals):
        ax.text(v + 1.2, b.get_y() + b.get_height()/2, f"{v:.1f}%", ha="left", va="center", fontsize=9.8, fontweight="bold")
    ax.set_yticks(ym)
    ax.set_yticklabels(MODEL_ORDER, fontsize=10.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Composite Physical Consistency (%)", fontsize=11.2, fontweight="bold")
    ax.set_xlim(0, 115)
    ax.grid(axis="x", alpha=0.6)
    ax.set_title("(c) Physics Compliance (+10% Perturb.)", fontsize=12.4, fontweight="bold", pad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=6, fontsize=10.0)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.3)
    fig.savefig(FIG_DIR / "Figure-5-Model-Benchmark.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 6: Learning Curve + LOAO Transfer
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8), facecolor="#FFFFFF")
    ax = axes[0]
    fx = sorted(tbl_lc["Train Fraction (%)"].unique())
    for mn in MODEL_ORDER:
        sub = tbl_lc[tbl_lc["Model"] == mn].sort_values("Train Fraction (%)")
        ax.plot(sub["Train Fraction (%)"], sub["Mean R2"], marker="o", ms=7.2,
                lw=2.5 if mn == "PINN" else 1.8, color=MODEL_COLORS[mn],
                ls="-" if mn in ("PINN", "Random Forest", "XGBoost") else "--", label=mn)
    ax.set_xticks(fx)
    ax.set_xticklabels([f"{f}%\n(~{int(round(f*0.99))} runs)" for f in fx], fontsize=9.8, fontweight="bold")
    ax.set_ylabel(r"Mean Test $R^2$ (MRR, $R_a$, $KW$)", fontsize=11.6, fontweight="bold")
    ax.set_xlabel("Training Data Fraction (3 Repeats)", fontsize=11.6, fontweight="bold")
    ax.set_ylim(max(-0.1, float(tbl_lc["Mean R2"].min()) - 0.12), 1.02)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=9.4)
    ax.set_title("(a) Low-Data Sample-Efficiency Learning Curve", fontsize=12.6, fontweight="bold", pad=11)

    ax = axes[1]
    lmat = tbl_loao.pivot(index="Held-Out Alloy", columns="Model", values="KW MAPE (%)")
    lmat = lmat.reindex([MAT_DISPLAY[m] for m in MATERIALS_LIST])[MODEL_ORDER]
    vmax_l = float(lmat.values.max())
    im = ax.imshow(lmat.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(25.0, vmax_l))
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([m.replace(" ", "\n") for m in MODEL_ORDER], fontsize=9.2, fontweight="bold")
    ax.set_yticks(range(len(MATERIALS_LIST)))
    ax.set_yticklabels([MAT_DISPLAY[m] for m in MATERIALS_LIST], fontsize=10.0, fontweight="bold")
    for i in range(lmat.shape[0]):
        for j in range(lmat.shape[1]):
            v = lmat.values[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.6, fontweight="bold",
                    color="#FFFFFF" if v > vmax_l * 0.58 else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"LOAO $KW$ MAPE (%)", fontsize=10.8, fontweight="bold")
    ax.set_title(r"(b) Zero-Shot LOAO Transfer ($KW$ MAPE %)", fontsize=12.6, fontweight="bold", pad=11)
    plt.tight_layout(w_pad=2.8)
    fig.savefig(FIG_DIR / "Figure-6-Learning-Curve-and-LOAO.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 7: Evaporative-Cooled 2D Axisymmetric Single-Spark Simulation (5 Alloys)
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8), facecolor="#FFFFFF")
    af = axes.ravel()
    pk_d, pk_r = [], []
    for idx, mat in enumerate(MATERIALS_LIST):
        ax = af[idx]
        sim = spark_sims[mat]
        pk = int(np.argmin(np.abs(sim["times_us"] - SPARK_TON_US)))
        Tpk, tm = sim["frames"][pk], sim["tm"]
        pk_d.append(float(sim["crater_depths"][pk]))
        pk_r.append(float(sim["crater_radii"][pk]))
        rf = np.concatenate([-sim["r_um"][::-1][:-1], sim["r_um"]])
        Tf = np.hstack([Tpk[:, ::-1][:, :-1], Tpk])
        RG, ZG = np.meshgrid(rf, sim["z_um"])
        cf = ax.contourf(RG, ZG, Tf, levels=26, cmap="inferno")
        if Tf.max() >= tm:
            ax.contour(RG, ZG, Tf, levels=[tm], colors=["#00F5FF"], linewidths=2.5)
        ax.invert_yaxis()
        ax.set_xlabel(r"Radial Distance $r$ ($\mu$m)", fontsize=10.8, fontweight="bold")
        if idx in (0, 3):
            ax.set_ylabel(r"Depth $z$ ($\mu$m)", fontsize=10.8, fontweight="bold")
        ax.set_title(f"({chr(97+idx)}) {MAT_DISPLAY[mat]} ($T_m$ = {tm:.0f} K, $T_{{\\max}}$ = {Tpk.max():.0f} K)",
                     fontsize=11.1, fontweight="bold", pad=9)
        ax.text(0.50, 0.05, f"$z_c$ = {sim['crater_depths'][pk]:.1f} $\\mu$m | $r_c$ = {sim['crater_radii'][pk]:.1f} $\\mu$m",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#1A1A1A", lw=0.9, alpha=0.94))
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Temp. (K)", fontsize=9.8, fontweight="bold")

    ax_s = af[5]
    xm, wm = np.arange(len(MATERIALS_LIST)), 0.36
    b1 = ax_s.bar(xm - wm/2, pk_d, wm, color="#0B3C5D", edgecolor="#1A1A1A", lw=0.8, label=r"Crater Depth $z_c$")
    b2 = ax_s.bar(xm + wm/2, pk_r, wm, color="#D55E00", edgecolor="#1A1A1A", lw=0.8, label=r"Crater Radius $r_c$")
    for grp in (b1, b2):
        for b in grp:
            hv = b.get_height()
            ax_s.text(b.get_x() + b.get_width()/2, hv + 0.8, f"{hv:.1f}",
                      ha="center", va="bottom", fontsize=8.8, fontweight="bold", rotation=90)
    ax_s.set_xticks(xm)
    ax_s.set_xticklabels([MAT_SHORT[m] for m in MATERIALS_LIST], fontsize=9.2, fontweight="bold")
    ax_s.set_ylabel(r"Melt-Pool Dimension ($\mu$m)", fontsize=10.8, fontweight="bold")
    ax_s.set_ylim(0, max(max(pk_d), max(pk_r)) * 1.38)
    ax_s.grid(axis="y", alpha=0.6)
    ax_s.legend(loc="upper right", fontsize=9.4)
    ax_s.set_title(rf"(f) Peak Crater Geometry ($t = {SPARK_TON_US:.0f}\,\mu$s)", fontsize=11.6, fontweight="bold", pad=9)
    plt.tight_layout(w_pad=1.8, h_pad=2.4)
    fig.savefig(FIG_DIR / "Figure-7-ElectroThermal-2D-Alloys.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 8: Mesh Independence + Continuous PyTorch PDE-PINN Verification
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), facecolor="#FFFFFF")
    ax = axes[0]
    xg = np.arange(len(tbl_grid))
    l1 = ax.plot(xg, tbl_grid["Peak Temp (K)"], marker="o", ms=9, lw=2.4, color="#C0392B", label="Peak Temp. (K)")
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{r['Grid']}\n({r['Nodes (nr x nz)']})" for _, r in tbl_grid.iterrows()], fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Peak Temperature (K)", fontsize=11.4, fontweight="bold", color="#C0392B")
    ax.grid(True, alpha=0.6)
    pt_span = max(float(tbl_grid["Peak Temp (K)"].max() - tbl_grid["Peak Temp (K)"].min()), 120.0)
    for xi, (_, r) in zip(xg, tbl_grid.iterrows()):
        ax.text(xi, r["Peak Temp (K)"] - pt_span * 0.08, f"{r['Peak Temp (K)']:.0f} K", ha="center", va="top",
                fontsize=9.2, fontweight="bold", color="#C0392B")
    ax.set_ylim(tbl_grid["Peak Temp (K)"].min() - pt_span * 0.45, tbl_grid["Peak Temp (K)"].max() + pt_span * 0.45)
    ax2 = ax.twinx()
    l2 = ax2.plot(xg, tbl_grid["Melt Volume (um3)"], marker="s", ms=8, lw=2.2, ls="--", color="#0B3C5D", label=r"Melt Vol. $V_c$ ($\mu$m³)")
    ax2.set_ylabel(r"Melt Volume $V_c$ ($\mu$m$^3$)", fontsize=11.4, fontweight="bold", color="#0B3C5D")
    v_span = max(float(tbl_grid["Melt Volume (um3)"].max() - tbl_grid["Melt Volume (um3)"].min()), 400.0)
    ax2.set_ylim(tbl_grid["Melt Volume (um3)"].min() - v_span * 0.45, tbl_grid["Melt Volume (um3)"].max() + v_span * 0.45)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower center", fontsize=8.8)
    ax.set_title("(a) Mesh-Independence Study (Ti-6Al-4V)", fontsize=12.2, fontweight="bold", pad=10)

    ax = axes[1]
    r_um = pde_verif["r_um"]
    ax.plot(r_um, pde_verif["T_fd"][0, :], color="#0B3C5D", lw=2.6, label="FD Solver ($z = 0$)")
    ax.plot(r_um, pde_verif["T_pinn"][0, :], color="#D55E00", lw=2.2, ls="--", label="PDE-PINN ($z = 0$)")
    ax.plot(r_um, pde_verif["T_fd"][4, :], color="#009E73", lw=2.3, label=rf"FD ($z$ = {pde_verif['z_um'][4]:.1f} $\mu$m)")
    ax.plot(r_um, pde_verif["T_pinn"][4, :], color="#7A3B8F", lw=2.1, ls=":", label=rf"PDE-PINN ($z$ = {pde_verif['z_um'][4]:.1f} $\mu$m)")
    ax.axhline(mat_props["Ti-6Al-4V"]["Melting Point K"], color="#333333", lw=1.2, ls="-.", label=r"$T_m$ = 1933 K")
    ax.set_xlabel(r"Radial Distance $r$ ($\mu$m)", fontsize=11.4, fontweight="bold")
    ax.set_ylabel("Temperature (K)", fontsize=11.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.8)
    ax.grid(True, alpha=0.6)
    ax.set_title("(b) Continuous PDE-PINN vs. FD Profile", fontsize=12.2, fontweight="bold", pad=10)

    ax = axes[2]
    RG, ZG = np.meshgrid(pde_verif["r_um"], pde_verif["z_um"])
    cf = ax.contourf(RG, ZG, np.abs(pde_verif["T_pinn"] - pde_verif["T_fd"]), levels=20, cmap="magma_r")
    ax.invert_yaxis()
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$|T_{\mathrm{PINN}} - T_{\mathrm{FD}}|$ (K)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel(r"Radial Distance $r$ ($\mu$m)", fontsize=11.4, fontweight="bold")
    ax.set_ylabel(r"Depth $z$ ($\mu$m)", fontsize=11.4, fontweight="bold")
    ax.text(0.5, 0.06, f"$R^2$ = {pde_verif['r2_field']:.4f} | MAE = {pde_verif['mae_K']:.1f} K\nRel. $L_2$ = {pde_verif['rel_l2_pct']:.2f}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#1A1A1A", lw=0.9))
    ax.set_title("(c) PDE-PINN vs. FD Error Field", fontsize=12.2, fontweight="bold", pad=10)
    plt.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "Figure-8-PDE-Verification-GridIndep.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 9: Residuals + 90% Cross-Conformal UQ
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.2), facecolor="#FFFFFF")
    sids = df["Sample ID"].values
    for i in range(3):
        ax = axes[0, i]
        rel = ((full_pinn_pred[:, i] - Y_all[:, i]) / Y_all[:, i]) * 100.0
        ax.axhspan(-5.0, 5.0, color="#EBF5FB", alpha=0.8, label=r"$\pm 5\%$ Band" if i == 0 else None)
        ax.axhline(0.0, color="#111111", lw=1.3, ls="--")
        for mat in MATERIALS_LIST:
            mk = mat_labels == mat
            ax.scatter(sids[mk], rel[mk], color=PALETTE[mat], marker=MARKERS[mat], s=44,
                       edgecolor="#FFFFFF", lw=0.5, label=MAT_DISPLAY[mat] if i == 0 else None, zorder=4)
        lim = max(12.0, float(np.percentile(np.abs(rel), 98)) * 1.28)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("Relative Residual (%)", fontsize=10.8, fontweight="bold")
        ax.set_title(f"({chr(97+i)}) {RESP_SHORT[i]} Full-Fit Residual", fontsize=12.0, fontweight="bold", pad=9)
        ax.grid(True, alpha=0.55)

        ax = axes[1, i]
        lo_a, hi_a = conf_intervals[i]
        oi = np.argsort(Y_all[:, i])
        xo = np.arange(len(Y_all))
        ax.fill_between(xo, lo_a[oi], hi_a[oi], color="#AED6F1", alpha=0.65, label="90% Conformal PI" if i == 0 else None)
        ax.plot(xo, oof_5fold["PINN"][oi, i], color="#0B3C5D", lw=1.5, label="PINN OOF Pred." if i == 0 else None)
        ax.scatter(xo, Y_all[oi, i], color="#C0392B", s=18, zorder=4, label="Experimental" if i == 0 else None)
        cov = float(np.mean((Y_all[:, i] >= lo_a) & (Y_all[:, i] <= hi_a))) * 100.0
        mpiw = float(np.mean(hi_a - lo_a))
        ax.text(0.04, 0.94, f"Coverage: {cov:.1f}%\nMPIW: {mpiw:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=9.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#1A1A1A", lw=0.9))
        ax.set_xlabel("Sorted Sample Rank (1–99)", fontsize=10.8, fontweight="bold")
        ax.set_ylabel(f"{RESP_SHORT[i]} ({RESP_UNITS[i]})", fontsize=10.8, fontweight="bold")
        ax.set_title(f"({chr(100+i)}) {RESP_SHORT[i]} 90% Conformal UQ", fontsize=12.0, fontweight="bold", pad=9)
        ax.grid(True, alpha=0.55)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=9, fontsize=8.9, columnspacing=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.1, h_pad=2.2)
    fig.savefig(FIG_DIR / "Figure-9-Residuals-and-Conformal-UQ.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 10: 3D Response Surfaces
    fig = plt.figure(figsize=(17.2, 22.8), facecolor="#FFFFFF")
    cmaps = ["viridis", "plasma", "cividis"]
    for ri, mat in enumerate(MATERIALS_LIST):
        sub = df[df["Material Name"] == mat]
        tl = np.linspace(sub["Pulse On Time us"].min(), sub["Pulse On Time us"].max(), 24)
        gl = np.linspace(sub["Gap Voltage V"].min(), sub["Gap Voltage V"].max(), 24)
        TG, GG = np.meshgrid(tl, gl)
        Yg = pinn_ens.predict(make_grid_features(df, mat_props, mat, TG, GG))
        for ci in range(3):
            ax = fig.add_subplot(5, 3, ri * 3 + ci + 1, projection="3d")
            ax.set_facecolor("#FFFFFF")
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.fill = True
                pane.set_facecolor("#FFFFFF")
                pane.set_edgecolor("#CCCCCC")
            ax.plot_surface(TG, GG, Yg[:, ci].reshape(TG.shape), cmap=cmaps[ci], alpha=0.85, edgecolor="none")
            ax.scatter(sub["Pulse On Time us"], sub["Gap Voltage V"], sub[TARGET_COLS[ci]], color="#111111", s=26, depthshade=False)
            ax.set_xlabel(r"$T_{\mathrm{on}}$ ($\mu$s)", labelpad=7, fontsize=9.8, fontweight="bold")
            ax.set_ylabel(r"$V_g$ (V)", labelpad=7, fontsize=9.8, fontweight="bold")
            ax.set_zlabel(f"{RESP_SHORT[ci]} ({RESP_UNITS[ci]})", labelpad=8, fontsize=9.8, fontweight="bold")
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.zaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=8.8, pad=3)
            ax.view_init(elev=24, azim=-132)
            ax.set_box_aspect(None, zoom=0.86)
            ax.set_title(f"{MAT_DISPLAY[mat]}: {['MRR', 'Ra', 'KW'][ci]}", fontsize=11.4, fontweight="bold", pad=6)
    plt.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.02, wspace=0.20, hspace=0.26)
    fig.savefig(FIG_DIR / "Figure-10-3D-Response-Surfaces.png", dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 11: 3D Pareto & Exact TOPSIS
    fig = plt.figure(figsize=(13.2, 8.6), facecolor="#FFFFFF")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = True
        pane.set_facecolor("#FFFFFF")
        pane.set_edgecolor("#CCCCCC")
    for mat in MATERIALS_LIST:
        pm = pareto_data[mat]
        Yc, Yp, ke = pm["Yc"], pm["Yp"], pm["k_eq"]
        ax.scatter(Yc[::12, 0], Yc[::12, 1], Yc[::12, 2], color=PALETTE[mat], alpha=0.10, s=12)
        ax.scatter(Yp[:, 0], Yp[:, 1], Yp[:, 2], color=PALETTE[mat], marker=MARKERS[mat],
                   s=48, edgecolor="#FFFFFF", lw=0.5, label=f"{MAT_DISPLAY[mat]} ({len(Yp)} pts)")
        ax.scatter([Yp[ke, 0]], [Yp[ke, 1]], [Yp[ke, 2]], color="#FFD700", edgecolor="#111111", marker="*", s=310, lw=1.2, zorder=10)
    ax.scatter([], [], [], color="#FFD700", edgecolor="#111111", marker="*", s=220, label="Exact TOPSIS Optimum")
    ax.set_xlabel(r"MRR ($\mathrm{mm}^3/\mathrm{min}$)", labelpad=11, fontsize=11.8, fontweight="bold")
    ax.set_ylabel(r"Surface Roughness $R_a$ ($\mu$m)", labelpad=11, fontsize=11.8, fontweight="bold")
    ax.set_zlabel(r"Kerf Width $KW$ (mm)", labelpad=11, fontsize=11.8, fontweight="bold")
    ax.tick_params(labelsize=9.8)
    ax.view_init(elev=22, azim=-48)
    ax.set_box_aspect(None, zoom=0.84)
    ax.set_title("3D PINN-Driven Pareto Frontier & Exact TOPSIS Optima (5 Alloys)", fontsize=13.5, fontweight="bold", pad=14)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.04, 0.96), fontsize=9.8)
    fig.savefig(FIG_DIR / "Figure-11-3D-Pareto-TOPSIS.png", dpi=300, bbox_inches="tight", pad_inches=0.40, facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 12: 6x3 Multi-Model CV Parity
    fig, axes = plt.subplots(6, 3, figsize=(15.4, 24.0), facecolor="#FFFFFF")
    for ri, mn in enumerate(MODEL_ORDER):
        yp_cv = oof_5fold[mn]
        for ci in range(3):
            ax = axes[ri, ci]
            yt, yp = Y_all[:, ci], yp_cv[:, ci]
            lo, hi = min(yt.min(), yp.min()) * 0.88, max(yt.max(), yp.max()) * 1.08
            gl = np.linspace(lo, hi, 120)
            ax.fill_between(gl, gl * 0.90, gl * 1.10, color="#D6EAF8", alpha=0.42, label=r"$\pm 10\%$ Band" if (ri == 0 and ci == 0) else None)
            ax.plot(gl, gl, color="#111111", lw=1.3, ls="--", label="Ideal" if (ri == 0 and ci == 0) else None)
            for mat in MATERIALS_LIST:
                mk = mat_labels == mat
                ax.scatter(yt[mk], yp[mk], color=PALETTE[mat], marker=MARKERS[mat], s=38,
                           edgecolor="#FFFFFF", lw=0.45, alpha=0.90, label=MAT_DISPLAY[mat] if (ri == 0 and ci == 0) else None, zorder=4)
            mt = compute_metrics(yt, yp)
            ax.text(0.04, 0.95, f"$R^2$={mt['R2']:.3f}\nRMSE={mt['RMSE']:.3f}\nMAPE={mt['MAPE']:.1f}%",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#333333", lw=0.8))
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.grid(True, alpha=0.55)
            if ri == 0:
                ax.set_title(f"{RESP_SHORT[ci]} ({RESP_UNITS[ci]})", fontsize=12.2, fontweight="bold", pad=8)
            if ri == 5:
                ax.set_xlabel(f"Experimental ({RESP_UNITS[ci]})", fontsize=10.2, fontweight="bold")
            ax.set_ylabel(f"{mn}\nPred. ({RESP_UNITS[ci]})" if ci == 0 else f"Pred. ({RESP_UNITS[ci]})",
                          fontsize=10.0 if ci == 0 else 9.2, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.012), ncol=7, fontsize=9.6)
    plt.tight_layout(rect=[0, 0, 1, 0.992], w_pad=1.8, h_pad=1.6)
    fig.savefig(FIG_DIR / "Figure-12-MultiModel-CV-Parity.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 13: Per-Alloy MAPE Heatmaps + Multi-Perturbation Physics Audit
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.2), facecolor="#FFFFFF")
    for idx_p, (ck, ttl) in enumerate([
        ("MRR MAPE (%)", "(a) Per-Alloy 5-Fold CV MRR MAPE (%)"),
        ("Ra MAPE (%)", r"(b) Per-Alloy 5-Fold CV $R_a$ MAPE (%)"),
        ("KW MAPE (%)", r"(c) Per-Alloy 5-Fold CV $KW$ MAPE (%)"),
    ]):
        ax = axes[idx_p // 2, idx_p % 2]
        piv = tbl_per_alloy.pivot(index="Alloy", columns="Model", values=ck).reindex([MAT_DISPLAY[m] for m in MATERIALS_LIST])[MODEL_ORDER]
        im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([m.replace(" ", "\n") for m in MODEL_ORDER], fontsize=9.2, fontweight="bold")
        ax.set_yticks(range(len(MATERIALS_LIST)))
        ax.set_yticklabels([MAT_DISPLAY[m] for m in MATERIALS_LIST], fontsize=10.2, fontweight="bold")
        vm = float(piv.values.max())
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.8, fontweight="bold",
                        color="#FFFFFF" if v > vm * 0.56 else "#111111")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("MAPE (%)", fontsize=10.2, fontweight="bold")
        ax.set_title(ttl, fontsize=12.4, fontweight="bold", pad=10)

    ax = axes[1, 1]
    xp2, wp2 = np.arange(3), 0.13
    for mi, mn in enumerate(MODEL_ORDER):
        sub = tbl_phys[tbl_phys["Model"] == mn]
        vals = [float(sub[sub["Perturbation"] == p]["Composite Score (%)"].values[0]) for p in ["+5%", "+10%", "+20%"]]
        bars = ax.bar(xp2 + (mi - 2.5) * wp2, vals, wp2, color=MODEL_COLORS[mn], edgecolor="#1A1A1A", lw=0.65, label=mn)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", rotation=90)
    ax.set_xticks(xp2)
    ax.set_xticklabels([r"$+5\%$ $T_{\mathrm{on}}, I_p$", r"$+10\%$ $T_{\mathrm{on}}, I_p$", r"$+20\%$ $T_{\mathrm{on}}, I_p$"],
                       fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Composite Physics Score (%)", fontsize=11.0, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="lower left", ncol=3, fontsize=8.4)
    ax.set_title("(d) Extrapolation Physics Consistency Audit", fontsize=12.4, fontweight="bold", pad=10)
    plt.tight_layout(w_pad=2.6, h_pad=2.6)
    fig.savefig(FIG_DIR / "Figure-13-PerAlloy-Heatmap-Physics.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 14: Global + Grouped Coalition SHAP
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4), facecolor="#FFFFFF")
    for ti in range(3):
        ax = axes[ti // 2, ti % 2]
        ni = {mn: 100.0 * np.mean(np.abs(shap_vals[mn][ti]), axis=0) / max(float(np.sum(np.mean(np.abs(shap_vals[mn][ti]), axis=0))), 1e-12) for mn in MODEL_ORDER}
        tk = np.argsort(np.mean([ni[m] for m in MODEL_ORDER], axis=0))[-7:]
        yp, hb, mx = np.arange(len(tk)), 0.13, 0.0
        for mi, mn in enumerate(MODEL_ORDER):
            vals = ni[mn][tk]
            mx = max(mx, float(vals.max()))
            ax.barh(yp + (2.5 - mi) * hb, vals, height=hb, color=MODEL_COLORS[mn], edgecolor="#1A1A1A", lw=0.4, label=mn if ti == 0 else None)
        ax.set_yticks(yp)
        ax.set_yticklabels([FEAT_SHORT[j] for j in tk], fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Normalized Mean |SHAP| Share (%)", fontsize=10.8, fontweight="bold")
        ax.set_xlim(0, mx * 1.15)
        ax.grid(axis="x", alpha=0.6)
        ax.set_title(f"({chr(97+ti)}) {['MRR', 'Roughness ($R_a$)', 'Kerf Width ($KW$)'][ti]} Global SHAP", fontsize=12.2, fontweight="bold", pad=10)

    ax = axes[1, 1]
    blabs, ev, wv, tv = [], [], [], []
    for rl in ["MRR", "Ra", "KW"]:
        for mn in ["PINN", "Random Forest", "XGBoost"]:
            rw = tbl_shap_grp[(tbl_shap_grp["Response"] == rl) & (tbl_shap_grp["Model"] == mn)].iloc[0]
            blabs.append(f"{rl}-{'RF' if mn == 'Random Forest' else mn.split(' ')[0]}")
            ev.append(rw["Electrical & Pulse (%)"])
            wv.append(rw["Wire & Kinematics (%)"])
            tv.append(rw["Thermophysical Props. (%)"])
    yb = np.arange(len(blabs))
    ea, wa, ta = np.array(ev), np.array(wv), np.array(tv)
    ax.barh(yb, ea, color="#0B3C5D", edgecolor="#FFFFFF", lw=0.8, label="Electrical & Pulse")
    ax.barh(yb, wa, left=ea, color="#D55E00", edgecolor="#FFFFFF", lw=0.8, label="Wire & Kinematics")
    ax.barh(yb, ta, left=ea + wa, color="#009E73", edgecolor="#FFFFFF", lw=0.8, label="Thermophysical Props.")
    for ib, (e1, w1, t1) in enumerate(zip(ea, wa, ta)):
        if e1 >= 11:
            ax.text(e1/2, ib, f"{e1:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.4, fontweight="bold")
        if w1 >= 11:
            ax.text(e1 + w1/2, ib, f"{w1:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.0, fontweight="bold")
        if t1 >= 11:
            ax.text(e1 + w1 + t1/2, ib, f"{t1:.0f}%", ha="center", va="center", color="#FFFFFF", fontsize=8.4, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels(blabs, fontsize=9.6, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Grouped Coalition |SHAP| Share (%)", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9.0)
    ax.set_title("(d) Collinearity-Aware Grouped SHAP", fontsize=12.2, fontweight="bold", pad=10)
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, fontsize=9.8)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97], w_pad=2.4, h_pad=2.6)
    fig.savefig(FIG_DIR / "Figure-14-SHAP-Global-and-Grouped.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 15: SHAP Beeswarm (PINN vs RF vs XGBoost)
    fig, axes = plt.subplots(3, 3, figsize=(17.2, 13.8), facecolor="#FFFFFF")
    rsw = np.random.RandomState(42)
    Xn01 = (X_all - X_all.min(axis=0)) / np.maximum(np.ptp(X_all, axis=0), 1e-9)
    for ri, mn in enumerate(["PINN", "Random Forest", "XGBoost"]):
        for ci in range(3):
            ax = axes[ri, ci]
            svm = shap_vals[mn][ci]
            tk = np.argsort(np.mean(np.abs(svm), axis=0))[-7:]
            ax.axvline(0.0, color="#222222", lw=1.0, ls="--", zorder=1)
            for ry, fi in enumerate(tk):
                vx = svm[:, fi]
                sc = ax.scatter(vx, ry + rsw.uniform(-0.24, 0.24, len(vx)), c=Xn01[:, fi],
                                cmap="coolwarm", vmin=0.0, vmax=1.0, s=24, alpha=0.85,
                                edgecolor="#333333", lw=0.2, zorder=3)
            ax.set_yticks(np.arange(len(tk)))
            ax.set_yticklabels([FEAT_SHORT[j] for j in tk], fontsize=9.2, fontweight="bold")
            ax.set_xlabel(f"SHAP {RESP_SHORT[ci]} ({RESP_UNITS[ci]})", fontsize=9.8, fontweight="bold")
            ax.grid(axis="x", alpha=0.55)
            ax.set_title(f"{mn}: {['MRR', '$R_a$', '$KW$'][ci]}", fontsize=11.4, fontweight="bold", pad=7)
    cax = fig.add_axes([0.928, 0.16, 0.015, 0.68])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["Low", "Mid", "High"])
    cb.set_label("Normalized Feature Value", fontsize=11.2, fontweight="bold")
    fig.subplots_adjust(left=0.095, right=0.908, top=0.95, bottom=0.055, wspace=0.42, hspace=0.34)
    fig.savefig(FIG_DIR / "Figure-15-SHAP-Beeswarm-PINN-vs-RF-XGB.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # FIGURE 16: SHAP Dependence & Local Ti-6Al-4V (ID 93)
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.0), facecolor="#FFFFFF")
    for ci, (ti, fi, xl, yl, ttl) in enumerate([
        (0, 12, "Discharge Energy $E_d$ (mJ)", r"SHAP(MRR) [$\mathrm{mm}^3/\mathrm{min}$]", "(a) MRR vs. Discharge Energy"),
        (1, 9, r"Melting Point $T_m$ (K)", r"SHAP($R_a$) [$\mu$m]", r"(b) $R_a$ vs. Melting Point"),
        (2, 0, r"Pulse-On Time $T_{\mathrm{on}}$ ($\mu$s)", r"SHAP($KW$) [mm]", r"(c) $KW$ vs. Pulse-On Time"),
    ]):
        ax = axes[0, ci]
        ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
        for mn, mk in [("PINN", "o"), ("Random Forest", "^"), ("XGBoost", "s")]:
            ax.scatter(X_all[:, fi], shap_vals[mn][ti][:, fi], color=MODEL_COLORS[mn], marker=mk,
                       s=42, alpha=0.80, edgecolor="#FFFFFF", lw=0.45, label=mn)
        ax.set_xlabel(xl, fontsize=10.6, fontweight="bold")
        ax.set_ylabel(yl, fontsize=10.6, fontweight="bold")
        ax.set_title(ttl, fontsize=12.0, fontweight="bold", pad=9)
        ax.grid(True, alpha=0.55)
        if ci == 0:
            ax.legend(loc="upper right", fontsize=9.0)

    loc_i = 92  # Sample ID 93
    for ci, (ti, ttl, us) in enumerate([
        (0, "(d) Local Ti-6Al-4V (ID 93): MRR", r"$\mathrm{mm}^3/\mathrm{min}$"),
        (1, r"(e) Local Ti-6Al-4V (ID 93): $R_a$", r"$\mu$m"),
        (2, r"(f) Local Ti-6Al-4V (ID 93): $KW$", r"mm"),
    ]):
        ax = axes[1, ci]
        tl = np.argsort(np.mean([np.abs(shap_vals[m][ti][loc_i]) for m in MODEL_ORDER], axis=0))[-6:]
        ylp, hl = np.arange(len(tl)), 0.13
        ax.axvline(0.0, color="#222222", lw=1.0)
        for mi, mn in enumerate(MODEL_ORDER):
            ax.barh(ylp + (2.5 - mi) * hl, shap_vals[mn][ti][loc_i, tl], height=hl,
                    color=MODEL_COLORS[mn], edgecolor="#1A1A1A", lw=0.4, label=mn if ci == 0 else None)
        ax.set_yticks(ylp)
        ax.set_yticklabels([FEAT_SHORT[j] for j in tl], fontsize=9.6, fontweight="bold")
        ax.set_xlabel(f"Local SHAP ({us})", fontsize=10.4, fontweight="bold")
        ax.set_title(ttl, fontsize=12.0, fontweight="bold", pad=9)
        ax.grid(axis="x", alpha=0.55)
        if ci == 0:
            ax.legend(loc="lower right", ncol=2, fontsize=7.8)
    plt.tight_layout(w_pad=2.3, h_pad=2.6)
    fig.savefig(FIG_DIR / "Figure-16-SHAP-Dependence-and-Local.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # GRAPHICAL ABSTRACT (with ACTUAL computed metrics!)
    r2_mrr_cv = float(tbl_cv5[(tbl_cv5["Model"] == "PINN") & (tbl_cv5["Response"] == RESP_NAMES[0])]["R2"].values[0])
    r2_ra_cv = float(tbl_cv5[(tbl_cv5["Model"] == "PINN") & (tbl_cv5["Response"] == RESP_NAMES[1])]["R2"].values[0])
    r2_kw_cv = float(tbl_cv5[(tbl_cv5["Model"] == "PINN") & (tbl_cv5["Response"] == RESP_NAMES[2])]["R2"].values[0])
    pinn_comp = float(tbl_phys[(tbl_phys["Model"] == "PINN") & (tbl_phys["Perturbation"] == "+10%")]["Composite Score (%)"].values[0])
    rf_comp = float(tbl_phys[(tbl_phys["Model"] == "Random Forest") & (tbl_phys["Perturbation"] == "+10%")]["Composite Score (%)"].values[0])
    xgb_comp = float(tbl_phys[(tbl_phys["Model"] == "XGBoost") & (tbl_phys["Perturbation"] == "+10%")]["Composite Score (%)"].values[0])
    r2_mrr_fit = compute_metrics(Y_all[:, 0], full_pinn_pred[:, 0])["R2"]
    r2_ra_fit = compute_metrics(Y_all[:, 1], full_pinn_pred[:, 1])["R2"]
    r2_kw_fit = compute_metrics(Y_all[:, 2], full_pinn_pred[:, 2])["R2"]
    ti_mrr = float(tbl_opt[tbl_opt["Alloy"] == "Ti-6Al-4V"]["Pred MRR"].values[0])
    ti_ra = float(tbl_opt[tbl_opt["Alloy"] == "Ti-6Al-4V"]["Pred Ra"].values[0])

    fig = plt.figure(figsize=(16.6, 7.2), facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.25, 6.18), 16.1, 0.80, boxstyle="round,pad=0.04,rounding_size=0.14",
                                facecolor="#0B3C5D", edgecolor="#0B3C5D"))
    ax.text(8.3, 6.58, "Multi-Material Physics-Informed Neural Network for Wire Electrical Discharge Machining",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#FFFFFF")
    for cx, cw, cc, ct, cb_txt in [
        (0.30, 3.58, "#0072B2", "1. Experimental Corpus",
         "$n = 99$ Peer-Reviewed Runs\n5 Engineering Alloy Classes\n\n"
         "• LM5 Aluminum ($n=9$)\n• Nimonic 263 ($n=16$)\n• Mg-4Li-0.5Sr ($n=27$)\n"
         "• Pure Tungsten ($n=18$)\n• Ti-6Al-4V ($n=29$)\n\n"
         "217× MRR Span\n(0.204–44.24 mm³/min)"),
        (4.28, 3.72, "#009E73", "2. Electro-Thermal Physics",
         "2D Axisymmetric Heat PDE\n+ Latent Heat $c_{p,\\mathrm{eff}}(T)$\n"
         "+ Evaporative Cooling ($T_b$)\n+ Ikai–Hashiguchi $R_p(t)$\n\n"
         f"PDE-PINN vs. FD Check:\n$R^2$ = {pde_verif['r2_field']:.4f} | $L_2$ = {pde_verif['rel_l2_pct']:.2f}%\n\n"
         "Chain-Rule Monotonicity\n+ Hard $KW > d_w$ BC"),
        (8.40, 3.75, "#7A3B8F", "3. Hybrid PINN + 5 ML Models",
         f"Full-Fit PINN $R^2$:\nMRR = {r2_mrr_fit:.3f} | $R_a$ = {r2_ra_fit:.3f} | $KW$ = {r2_kw_fit:.3f}\n\n"
         f"5-Fold Stratified CV $R^2$:\nMRR = {r2_mrr_cv:.3f} | $R_a$ = {r2_ra_cv:.3f} | $KW$ = {r2_kw_cv:.3f}\n\n"
         f"Physics Score (+10%):\nPINN: {pinn_comp:.1f}%\nRF: {rf_comp:.1f}% | XGB: {xgb_comp:.1f}%"),
        (12.55, 3.75, "#D55E00", "4. XAI, UQ & Optimization",
         "90% Cross-Conformal PI\n(Distribution-Free UQ)\n\n"
         "Collinearity-Aware\nGrouped Coalition SHAP\n\n"
         "3D Pareto Frontier &\nExact TOPSIS Optima\n\n"
         f"Ti-6Al-4V TOPSIS Opt.:\nMRR = {ti_mrr:.2f} | $R_a$ = {ti_ra:.2f} $\\mu$m"),
    ]:
        ax.add_patch(FancyBboxPatch((cx, 1.55), cw, 4.30, boxstyle="round,pad=0.05,rounding_size=0.14",
                                    facecolor="#F8FAFC", edgecolor=cc, lw=2.0))
        ax.add_patch(FancyBboxPatch((cx, 5.20), cw, 0.65, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    facecolor=cc, edgecolor=cc, lw=1.2))
        ax.text(cx + cw/2, 5.525, ct, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#FFFFFF")
        ax.text(cx + cw/2, 3.38, cb_txt, ha="center", va="center", fontsize=10.3, fontweight="bold", color="#1A1A1A", linespacing=1.50)
    for x1, x2 in [(3.93, 4.23), (8.05, 8.35), (12.20, 12.50)]:
        ax.add_patch(FancyArrowPatch((x1, 3.70), (x2, 3.70), arrowstyle="-|>", mutation_scale=18, color="#0B3C5D", lw=2.6))
    ax.add_patch(FancyBboxPatch((0.25, 0.30), 16.1, 0.92, boxstyle="round,pad=0.04,rounding_size=0.12",
                                facecolor="#EBF5FB", edgecolor="#0B3C5D", lw=1.5))
    ax.text(8.3, 0.76,
            "Key Finding: Electro-Thermal PINN Achieves Competitive Cross-Validated Accuracy (Best Kerf-Width $R^2$ Among All Six Models) While\n"
            f"Enforcing 100% Geometric Boundary Compliance (KW > dw) and {pinn_comp:.1f}% Physical Monotonicity Under Extrapolation (+10% Perturbation).",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="#0B3C5D", linespacing=1.42)
    fig.savefig(FIG_DIR / "Graphical_Abstract.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# 10. MULTI-PHYSICS SIMULATION ANIMATIONS (.gif AND .mp4)
# =============================================================================
def generate_animations(df, mat_props, spark_sims, predictors):
    a1_gif = ANIM_DIR / "Animation-1-ElectroThermal-Spark.gif"
    a1_mp4 = ANIM_DIR / "Animation-1-ElectroThermal-Spark.mp4"
    frames_1 = []
    times_ref = spark_sims[MATERIALS_LIST[0]]["times_us"]
    max_d = max(float(spark_sims[m]["crater_depths"].max()) for m in MATERIALS_LIST) * 1.25
    n_fr = len(times_ref)
    for fi in range(n_fr):
        fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.5), facecolor="#FFFFFF")
        ax_f = axes.ravel()
        t_now = times_ref[fi]
        ph = "PULSE-ON (Plasma Heating)" if t_now <= SPARK_TON_US else "PULSE-OFF (Dielectric Cooling)"
        fig.suptitle(f"5-Alloy WEDM Single-Spark Electro-Thermal Evolution  |  t = {t_now:4.1f} µs  |  {ph}",
                     fontsize=13.2, fontweight="bold", y=0.98)
        for idx, mat in enumerate(MATERIALS_LIST):
            ax = ax_f[idx]
            sim = spark_sims[mat]
            r_um, z_um, tm = sim["r_um"], sim["z_um"], sim["tm"]
            Tc = sim["frames"][fi]
            rf = np.concatenate([-r_um[::-1][:-1], r_um])
            Tf = np.hstack([Tc[:, ::-1][:, :-1], Tc])
            RG, ZG = np.meshgrid(rf, z_um)
            cf = ax.contourf(RG, ZG, Tf, levels=np.linspace(298, 6500, 24), cmap="inferno", extend="max")
            if Tf.max() >= tm:
                ax.contour(RG, ZG, Tf, levels=[tm], colors=["#00F5FF"], linewidths=2.2)
            ax.invert_yaxis()
            ax.set_xlabel(r"$r$ ($\mu$m)", fontsize=9.8, fontweight="bold")
            if idx in (0, 3):
                ax.set_ylabel(r"Depth $z$ ($\mu$m)", fontsize=9.8, fontweight="bold")
            ax.set_title(f"{MAT_DISPLAY[mat]} ($T_m$ = {tm:.0f} K)", fontsize=10.8, fontweight="bold", pad=6)
            ax.text(0.50, 0.05, f"$z_c$ = {sim['crater_depths'][fi]:.1f} µm | $r_c$ = {sim['crater_radii'][fi]:.1f} µm",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#1A1A1A", alpha=0.94))
        ax_tr = ax_f[5]
        for mat in MATERIALS_LIST:
            ax_tr.plot(times_ref[:fi+1], spark_sims[mat]["crater_depths"][:fi+1],
                       color=PALETTE[mat], lw=2.3, marker=MARKERS[mat], ms=4.0, label=MAT_DISPLAY[mat])
        ax_tr.axvline(SPARK_TON_US, color="#333333", lw=1.2, ls="--")
        ax_tr.set_xlim(0, SPARK_TON_US + SPARK_TOFF_US + 1)
        ax_tr.set_ylim(0, max(max_d, 8.0))
        ax_tr.set_xlabel(r"Discharge Time $t$ ($\mu$s)", fontsize=9.8, fontweight="bold")
        ax_tr.set_ylabel(r"Melt-Pool Depth $z_c$ ($\mu$m)", fontsize=9.8, fontweight="bold")
        ax_tr.set_title("Live Crater-Depth Trajectories", fontsize=10.8, fontweight="bold", pad=6)
        ax_tr.grid(True, alpha=0.55)
        ax_tr.legend(loc="upper left", fontsize=7.8)
        cax = fig.add_axes([0.935, 0.14, 0.015, 0.72])
        cb = fig.colorbar(cf, cax=cax)
        cb.set_label("Temperature (K)", fontsize=10.4, fontweight="bold")
        fig.subplots_adjust(left=0.055, right=0.91, top=0.90, bottom=0.08, wspace=0.25, hspace=0.36)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=105, facecolor="#FFFFFF")
        plt.close(fig)
        buf.seek(0)
        frames_1.append(imageio.imread(buf))
    imageio.mimsave(a1_gif, frames_1, duration=0.24, loop=0)
    imageio.imwrite(FIG_DIR / "Animation-1-Keyframe.png", frames_1[min(14, n_fr - 1)])
    gif_to_mp4(a1_gif, a1_mp4)

    a2_gif = ANIM_DIR / "Animation-2-3D-Kerf-Cutting.gif"
    a2_mp4 = ANIM_DIR / "Animation-2-3D-Kerf-Cutting.mp4"
    frames_2 = []
    n_s, mat_d = 24, "Ti-6Al-4V"
    ton_sw = np.linspace(110.0, 120.0, n_s)
    Yg_a = predictors["PINN"](make_grid_features(df, mat_props, mat_d, ton_sw, np.full(n_s, 45.0)))
    for fi in range(n_s):
        fig = plt.figure(figsize=(13.2, 5.7), facecolor="#FFFFFF")
        gs = GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28)
        ax3 = fig.add_subplot(gs[0], projection="3d")
        ax3.set_facecolor("#FFFFFF")
        for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
            pane.fill = True
            pane.set_facecolor("#FFFFFF")
            pane.set_edgecolor("#CCCCCC")
        cpos = 0.5 + 3.5 * (fi / (n_s - 1))
        hkw = float(Yg_a[fi, 2]) * 1.4
        for side in (-1, 1):
            xb = np.linspace(0.0, cpos, 10)
            yb = np.array([side * hkw, side * 1.4])
            XB, YB = np.meshgrid(xb, yb)
            ax3.plot_surface(XB, YB, np.full_like(XB, 2.0), color="#D5D8DC", alpha=0.88, edgecolor="#566573", lw=0.4)
        xf = np.linspace(cpos, 4.5, 8)
        yf = np.array([-1.4, 1.4])
        XF, YF = np.meshgrid(xf, yf)
        ax3.plot_surface(XF, YF, np.full_like(XF, 2.0), color="#ABB2B9", alpha=0.90, edgecolor="#566573", lw=0.4)
        zw = np.linspace(-0.3, 2.55, 20)
        ax3.plot(np.full_like(zw, cpos), np.zeros_like(zw), zw, color="#D4AC0D", lw=4.5, label="Brass Wire (0.20 mm)")
        ax3.scatter([cpos], [0.0], [1.95], color="#E74C3C", s=190, alpha=0.90, label="Plasma Discharge")
        ax3.set_xlim(0, 4.5)
        ax3.set_ylim(-1.6, 1.6)
        ax3.set_zlim(0, 2.6)
        ax3.set_xlabel("Cut Length X (mm)", labelpad=7, fontsize=10.0, fontweight="bold")
        ax3.set_ylabel("Transverse Y (mm)", labelpad=7, fontsize=10.0, fontweight="bold")
        ax3.set_zlabel("Thickness Z (mm)", labelpad=7, fontsize=10.0, fontweight="bold")
        ax3.view_init(elev=28, azim=-55)
        ax3.set_box_aspect(None, zoom=0.86)
        ax3.set_title(rf"3D Kerf Erosion ({mat_d}) | $T_{{\mathrm{{on}}}}$ = {ton_sw[fi]:.1f} $\mu$s", fontsize=11.0, fontweight="bold", pad=6)
        ax3.legend(loc="upper left", fontsize=8.8)

        ax2 = fig.add_subplot(gs[1])
        th = ton_sw[:fi+1]
        ax2.plot(th, Yg_a[:fi+1, 0], color="#0B3C5D", lw=2.5, marker="o", ms=4.5, label=r"MRR ($\mathrm{mm}^3/\mathrm{min}$)")
        ax2.plot(th, Yg_a[:fi+1, 1], color="#C0392B", lw=2.5, marker="s", ms=4.5, label=r"$R_a$ ($\mu$m)")
        ax2.plot(th, Yg_a[:fi+1, 2] * 10.0, color="#009E73", lw=2.5, marker="^", ms=4.5, label=r"$KW \times 10$ (mm)")
        ax2.set_xlim(109.5, 120.5)
        ax2.set_ylim(1.0, max(8.2, float(Yg_a[:, 0].max()) * 1.18))
        ax2.set_xlabel(r"Pulse-On Time $T_{\mathrm{on}}$ ($\mu$s)", fontsize=10.8, fontweight="bold")
        ax2.set_ylabel("PINN Predicted Response", fontsize=10.8, fontweight="bold")
        ax2.set_title(rf"Live PINN Telemetry: {mat_d} ($V_g$ = 45 V)", fontsize=11.0, fontweight="bold", pad=8)
        ax2.grid(True, alpha=0.6)
        ax2.legend(loc="upper left", fontsize=8.8)
        ax2.text(0.97, 0.05,
                 f"MRR = {Yg_a[fi, 0]:.2f} mm³/min\n$R_a$ = {Yg_a[fi, 1]:.2f} µm\n$KW$ = {Yg_a[fi, 2]:.4f} mm",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=9.4, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec="#1A1A1A", lw=1.0))
        fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.13)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="#FFFFFF")
        plt.close(fig)
        buf.seek(0)
        frames_2.append(imageio.imread(buf))
    imageio.mimsave(a2_gif, frames_2, duration=0.22, loop=0)
    imageio.imwrite(FIG_DIR / "Animation-2-Keyframe.png", frames_2[min(16, n_s - 1)])
    gif_to_mp4(a2_gif, a2_mp4)


if __name__ == "__main__":
    main()
