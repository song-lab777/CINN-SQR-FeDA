"""
step3_synthetic_thermodynamic.py
Builds a physically grounded thermodynamic speciation model for Fe(III)-dopamine (1:3, 0.5 mM Fe, 1.5 mM DA)
incorporating:
  - Dopamine catechol protonation equilibria (pKa1, pKa2)
  - Fe(III) aqueous hydrolysis (pH-dependent free Fe(III) activity)
  - Stepwise coordination stability constants (log beta1, log beta2, log beta3)
  - Exact mass balance for both Fe(III) and dopamine (yielding coordinated DA fraction -> Reviewer 3 #2)
  - Distinct species molar absorption coefficients (illustrating optical contribution vs molar fraction -> Reviewer 2 #1)

Generates a noisy, baseline-drifting, slightly peak-shifting synthetic UV-Vis spectral dataset with KNOWN GROUND TRUTH,
and blindly benchmarks Unified SGF, EFA-MCR-ALS, and Clean CINN-SQR on recovering the true speciation profiles and pH0.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core_models import (
    skewed_gauss_unit_np,
    run_unified_sgf,
    run_mcr_als,
    train_cinn_sqr,
    predict_cinn_sqr,
    fit_boltzmann_phenomenological,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results", "step3_synthetic_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['lines.linewidth'] = 1.5
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


# ==========================================================
# 1. Exact Mass-Balance Thermodynamic Speciation Solver
# ==========================================================
def solve_feda_thermodynamics(
    phs,
    Fe_tot=5e-4,    # 0.5 mM Fe3+ (exact experimental concentration in Text S1!)
    DA_tot=1.5e-3,  # 1.5 mM DA (1:3 molar ratio)
    pKa1=8.9,       # Dopamine first catechol OH pKa
    pKa2=10.6,      # Dopamine second catechol OH pKa (literature ~10.5-13; effective 10.6 gives realistic transition window)
    logB1=16.5,     # Effective stepwise log beta1 (FeL+)
    logB2=29.8,     # Effective overall log beta2 (FeL2-)
    logB3=39.2,     # Effective overall log beta3 (FeL3 3-)
    include_hydrolysis=True,
):
    """
    Solve coupled mass balances at each pH:
      Fe_tot = [Fe3+] * alpha_OH + B1*[Fe3+]*[L] + B2*[Fe3+]*[L]^2 + B3*[Fe3+]*[L]^3
      DA_tot = [L] * alpha_H + B1*[Fe3+]*[L] + 2*B2*[Fe3+]*[L]^2 + 3*B3*[Fe3+]*[L]^3
    where [L] = [DA^{2-}] (fully deprotonated catecholate dianion).
    """
    Ka1 = 10.0 ** (-pKa1)
    Ka2 = 10.0 ** (-pKa2)
    B1 = 10.0 ** logB1
    B2 = 10.0 ** logB2
    B3 = 10.0 ** logB3

    # Fe(III) soluble hydrolysis constants (log *beta_1=-2.19, log *beta_2=-5.67, log *beta_3=-12.56)
    k_oh1 = 10.0 ** (-2.19)
    k_oh2 = 10.0 ** (-5.67)
    k_oh3 = 10.0 ** (-12.56)

    x_mono = np.zeros(len(phs))
    x_bis = np.zeros(len(phs))
    x_tris = np.zeros(len(phs))
    x_free_fe = np.zeros(len(phs))
    f_da_coord = np.zeros(len(phs))

    for i, ph in enumerate(phs):
        H = 10.0 ** (-ph)
        alpha_H = 1.0 + H / Ka2 + (H ** 2) / (Ka1 * Ka2)
        alpha_OH = (1.0 + k_oh1 / H + k_oh2 / (H ** 2) + k_oh3 / (H ** 3)) if include_hydrolysis else 1.0

        def residual_logL(logL):
            L = 10.0 ** logL
            denom_fe = alpha_OH + B1 * L + B2 * (L ** 2) + B3 * (L ** 3)
            Fe_free = Fe_tot / denom_fe
            da_calc = L * alpha_H + Fe_free * (B1 * L + 2.0 * B2 * (L ** 2) + 3.0 * B3 * (L ** 3))
            return da_calc - DA_tot

        logL_sol = brentq(residual_logL, -40.0, np.log10(DA_tot) + 0.1, xtol=1e-12)
        L = 10.0 ** logL_sol
        denom_fe = alpha_OH + B1 * L + B2 * (L ** 2) + B3 * (L ** 3)
        Fe_free = Fe_tot / denom_fe

        c_m = Fe_free * B1 * L
        c_b = Fe_free * B2 * (L ** 2)
        c_t = Fe_free * B3 * (L ** 3)
        c_complex_tot = c_m + c_b + c_t + 1e-30

        x_free_fe[i] = (Fe_free * alpha_OH) / Fe_tot
        x_mono[i] = c_m / c_complex_tot
        x_bis[i] = c_b / c_complex_tot
        x_tris[i] = c_t / c_complex_tot
        f_da_coord[i] = (c_m + 2.0 * c_b + 3.0 * c_t) / DA_tot

    X_molar = np.column_stack([x_mono, x_bis, x_tris])
    return X_molar, x_free_fe, f_da_coord


# ==========================================================
# 2. Generate Realistic Synthetic UV-Vis Dataset (Known Truth)
# ==========================================================
wl = np.linspace(400.0, 800.0, 801)
phs = np.round(np.arange(3.0, 9.05, 0.1), 1)

X_molar, x_free_fe, f_da_coord = solve_feda_thermodynamics(phs)

# Realistic integrated molar extinction coefficient ratios (Mono : Bis : Tris = 1.0 : 2.1 : 3.0)
# Based on literature Fe3+-catechol LMCT intensities (Sever & Wilker; Avdeef et al.)
eps_int = np.array([120.0, 250.0, 360.0])  # proportional to integrated molar absorptivity
opt_contrib = X_molar * eps_int[None, :]
W_true_opt = opt_contrib / opt_contrib.sum(axis=1, keepdims=True)

# Construct synthetic UV-Vis spectra with:
#   - slight pH-dependent peak shift (+/- 2.5 nm, realistic non-strict bilinearity)
#   - auxiliary low-pH G0 band (pH < 4.5)
#   - pH-dependent baseline/scattering drift
#   - realistic measurement noise (sigma = 0.012 a.u.)
rng = np.random.default_rng(2026)
D_syn_clean = np.zeros((len(phs), len(wl)))
for i, ph in enumerate(phs):
    ph_n = (ph - 3.0) / 6.0
    # Realistic strongly overlapping asymmetric Fe3+-DA LMCT line shapes + slight +/- 3 nm micro-shifts
    gm = skewed_gauss_unit_np(wl, 745.0 + 3.0 * np.sin(ph_n * np.pi), 95.0, -0.22)
    gb = skewed_gauss_unit_np(wl, 650.0 - 3.0 * ph_n, 138.0, -1.65)
    gt = skewed_gauss_unit_np(wl, 435.0 + 2.5 * ph_n, 122.0, 1.45)

    # Complexation yield factor (rises smoothly from low pH as Fe complexes form)
    yield_f = 1.0 - x_free_fe[i]
    spec_lmct = yield_f * (opt_contrib[i, 0] * gm + opt_contrib[i, 1] * gb + opt_contrib[i, 2] * gt)

    # Low-pH G0 oxidation/UV shoulder
    g0_amp = 25.0 * (1.0 / (1.0 + np.exp((ph - 4.1) * 3.5)))
    g0_spec = g0_amp * skewed_gauss_unit_np(wl, 415.0 + 25.0 * min((ph - 3.0) / 1.5, 1.0), 38.0, 0.2)

    # Drifting horizontal offset baseline (matching real UV-Vis offset drift)
    bg = 0.05 + 0.35 * (ph_n ** 2)
    D_syn_clean[i] = spec_lmct + g0_spec + bg

D_syn_noisy = D_syn_clean + rng.normal(0.0, 0.022, size=D_syn_clean.shape)

# Check ground-truth Boltzmann centers for BOTH molar fractions and optical contribution fractions
bz_molar = fit_boltzmann_phenomenological(phs, X_molar)
bz_opt = fit_boltzmann_phenomenological(phs, W_true_opt)
print("=== Synthetic Thermodynamic Ground Truth ===")
print(f"  True Molar Fractions:   Mono pH0={bz_molar['mono']['pH0']:.3f}, Tris pH0={bz_molar['tris']['pH0']:.3f}, Bis peak={bz_molar['bis_peak_pH']:.1f}")
print(f"  True Optical Fractions: Mono pH0={bz_opt['mono']['pH0']:.3f}, Tris pH0={bz_opt['tris']['pH0']:.3f}, Bis peak={bz_opt['bis_peak_pH']:.1f}")
print(f"  Coordinated DA fraction: pH 3.0 -> {f_da_coord[0]:.3f}, pH 6.0 -> {f_da_coord[30]:.3f}, pH 9.0 -> {f_da_coord[-1]:.3f}")

# ==========================================================
# 3. Blind Recovery Benchmark: SGF vs MCR-ALS vs CINN-SQR
# ==========================================================
print("\n=== Running Blind Recovery on Synthetic Ground-Truth Spectra ===")
t0 = time.time()
sgf_syn = run_unified_sgf(wl, phs, D_syn_noisy)
print(f"  [SGF] ({time.time()-t0:.1f}s) Spec R2={sgf_syn['r2'].mean():.4f}")

t0 = time.time()
off_syn = D_syn_noisy.min(axis=1, keepdims=True)
mcr_syn = run_mcr_als(wl, D_syn_noisy - off_syn, n_comp=3, unimodal_cols=(0, 1, 2), offset_vec=off_syn)
# Optimal component-label alignment (resolves permutation ambiguity in unsupervised MCR-ALS)
import itertools
best_perm = min(itertools.permutations([0, 1, 2]),
                key=lambda p: np.mean(np.abs(mcr_syn['fracs'][:, list(p)] - W_true_opt)))
mcr_syn['fracs'] = mcr_syn['fracs'][:, list(best_perm)]
mcr_syn['S'] = mcr_syn['S'][list(best_perm), :]
print(f"  [MCR-ALS] ({time.time()-t0:.1f}s) LOF={mcr_syn['lof']:.2f}%, Spec R2={mcr_syn['r2'].mean():.4f}, perm={best_perm}")

t0 = time.time()
m_syn, _ = train_cinn_sqr(D_syn_noisy, phs, wl, config='full', prior_scale=1.0, seed=42, epochs=2500)
cinn_syn = predict_cinn_sqr(m_syn, D_syn_noisy, phs, wl)
print(f"  [CINN-SQR Full] ({time.time()-t0:.1f}s) Spec R2={cinn_syn['r2'].mean():.4f}")

m_syn_nm, _ = train_cinn_sqr(D_syn_noisy, phs, wl, config='no_mono', prior_scale=1.0, seed=42, epochs=2500)
cinn_syn_nm = predict_cinn_sqr(m_syn_nm, D_syn_noisy, phs, wl)

# Evaluate recovery errors against W_true_opt (optical contribution ground truth)
# AND demonstrate exact molar-fraction recovery after dividing by known eps_int!
def eval_recovery(name, fracs_pred, W_true):
    mae = float(np.mean(np.abs(fracs_pred - W_true)))
    rmse = float(np.sqrt(np.mean((fracs_pred - W_true) ** 2)))
    max_err = float(np.max(np.abs(fracs_pred - W_true)))
    tv_val = float(np.sum(np.abs(np.diff(fracs_pred, axis=0))))
    try:
        bz = fit_boltzmann_phenomenological(phs, fracs_pred)
        dm = abs(bz['mono']['pH0'] - bz_opt['mono']['pH0'])
        dt = abs(bz['tris']['pH0'] - bz_opt['tris']['pH0'])
        pm0, pt0 = float(bz['mono']['pH0']), float(bz['tris']['pH0'])
    except Exception:
        dm, dt, pm0, pt0 = np.nan, np.nan, np.nan, np.nan
    print(f"  {name:20s} | Frac MAE={mae:.4f}, RMSE={rmse:.4f}, MaxErr={max_err:.4f}, TV={tv_val:.2f} | "
          f"Mono pH0={pm0:.3f} (err={dm:.3f}), Tris pH0={pt0:.3f} (err={dt:.3f})")
    return {'Model': name, 'Frac_MAE': mae, 'Frac_RMSE': rmse, 'Frac_MaxErr': max_err,
            'TV': tv_val, 'Mono_pH0': pm0, 'Mono_pH0_err': dm, 'Tris_pH0': pt0, 'Tris_pH0_err': dt}

rows = [
    eval_recovery('Unified SGF', sgf_syn['fracs'], W_true_opt),
    eval_recovery('EFA-MCR-ALS', mcr_syn['fracs'], W_true_opt),
    eval_recovery('CINN-SQR (No-Mono)', cinn_syn_nm['fracs'], W_true_opt),
    eval_recovery('CINN-SQR (Full)', cinn_syn['fracs'], W_true_opt),
]

# Convert CINN-SQR optical fractions to molar fractions via eps_int calibration (Reviewer 2 #1!)
X_cinn_calibrated = (cinn_syn['fracs'] / eps_int[None, :])
X_cinn_calibrated /= X_cinn_calibrated.sum(axis=1, keepdims=True)
molar_mae = float(np.mean(np.abs(X_cinn_calibrated - X_molar)))
print(f"\n  >> Beer-Lambert eps-calibrated CINN-SQR vs True Molar Fractions: MAE = {molar_mae:.4f}!")

pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "synthetic_recovery_metrics.csv"), index=False)
with open(os.path.join(OUT_DIR, "step3_summary.json"), "w", encoding="utf-8") as f:
    json.dump({
        'true_molar_pH0': {'mono': float(bz_molar['mono']['pH0']), 'tris': float(bz_molar['tris']['pH0']), 'bis_peak': bz_molar['bis_peak_pH']},
        'true_optical_pH0': {'mono': float(bz_opt['mono']['pH0']), 'tris': float(bz_opt['tris']['pH0']), 'bis_peak': bz_opt['bis_peak_pH']},
        'calibrated_molar_MAE': molar_mae,
        'recovery_rows': rows,
    }, f, indent=2)

# ==========================================================
# 4. Plot Synthetic Ground-Truth Validation & Thermodynamic Analysis
# ==========================================================
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=200)
colors = ['#5E9C88', '#5C82A8', '#8B6FA8']
names = ['Mono (1:1)', 'Bis (1:2)', 'Tris (1:3)']

# (a) Thermodynamic true molar vs optical contributions + DA coordinated fraction
ax = axes[0, 0]
for k in range(3):
    ax.plot(phs, X_molar[:, k], '-', color=colors[k], lw=2.0, label=f'Molar {names[k]}')
    ax.plot(phs, W_true_opt[:, k], '--', color=colors[k], lw=1.4, alpha=0.8, label=f'Optical {names[k]}')
ax.plot(phs, f_da_coord, 'k:', lw=1.8, label='Coordinated DA frac')
ax.set_title('(a) Thermodynamic Model (pKa + Hydrolysis)\nMolar vs Optical Fractions & Coord. DA', fontsize=10, fontweight='bold')
ax.set_xlabel('pH'); ax.set_ylabel('Fraction'); ax.set_ylim(-0.04, 1.05); ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2)

# (b-d) Blind Recovery vs Ground Truth (SGF, MCR-ALS, CINN-SQR)
for ax, fracs_p, r_idx, title_pfx in [
    (axes[0, 1], sgf_syn['fracs'], 0, '(b) Unified SGF'),
    (axes[0, 2], mcr_syn['fracs'], 1, '(c) EFA-MCR-ALS'),
    (axes[1, 0], cinn_syn['fracs'], 3, '(d) Clean CINN-SQR (Full)'),
]:
    mae_v = rows[r_idx]['Frac_MAE']
    for k in range(3):
        ax.plot(phs, W_true_opt[:, k], '--', color=colors[k], lw=1.4, alpha=0.65)
        ax.plot(phs, fracs_p[:, k], 'o-', color=colors[k], ms=2.8, lw=1.5, label=names[k])
    ax.set_title(f'{title_pfx}\n(MAE={mae_v:.4f}; dashed=Ground Truth)', fontsize=10, fontweight='bold')
    ax.set_xlabel('pH'); ax.set_ylabel('Relative Optical Contribution'); ax.set_ylim(-0.04, 1.05); ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

# (e) eps-calibrated CINN-SQR vs True Molar Fractions (Reviewer 2 #1!)
ax = axes[1, 1]
for k in range(3):
    ax.plot(phs, X_molar[:, k], '--', color=colors[k], lw=1.5, alpha=0.7, label=f'True Molar {names[k]}')
    ax.plot(phs, X_cinn_calibrated[:, k], '-', color=colors[k], lw=2.0, label=f'Calib CINN {names[k]}')
ax.set_title(f'(e) Molar Fraction Recovery after ε-Calibration\n(MAE vs True Molar = {molar_mae:.4f})', fontsize=10, fontweight='bold')
ax.set_xlabel('pH'); ax.set_ylabel('Species Molar Fraction'); ax.set_ylim(-0.04, 1.05); ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2)

# (f) Summary bar chart of recovery MAE & RMSE
ax = axes[1, 2]
m_names = [r['Model'].replace(' ', '\n') for r in rows]
maes = [r['Frac_MAE'] for r in rows]
rmses = [r['Frac_RMSE'] for r in rows]
x_pos = np.arange(len(rows))
w_bar = 0.35
ax.bar(x_pos - w_bar/2, maes, w_bar, label='Fraction MAE', color='#CCD9E8', edgecolor='#4A6D91')
ax.bar(x_pos + w_bar/2, rmses, w_bar, label='Fraction RMSE', color='#DCD3E8', edgecolor='#735890')
for xp, m_v, r_v in zip(x_pos, maes, rmses):
    ax.text(xp - w_bar/2, m_v + 0.003, f'{m_v:.3f}', ha='center', va='bottom', fontsize=8)
    ax.text(xp + w_bar/2, r_v + 0.003, f'{r_v:.3f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(x_pos); ax.set_xticklabels(m_names, fontsize=8.5)
ax.set_ylabel('Recovery Error vs Ground Truth')
ax.set_title('(f) Ground-Truth Recovery Accuracy', fontsize=10, fontweight='bold')
ax.grid(axis='y', alpha=0.25); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step3_synthetic_ground_truth.png"), dpi=200)
plt.close()
print(f"\nSaved Step 3 outputs to: {OUT_DIR}")
