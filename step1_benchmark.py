"""
step1_benchmark.py
Runs the core 3-way benchmark on the 61 x 801 Fe3+-DA UV-Vis dataset (pH 3.0-9.0, 400-800 nm):
  1. Unified SGF (spectrum-by-spectrum benchmark)
  2. EFA-Initialized MCR-ALS (3-component & 4-component process modeling benchmark)
  3. Clean End-to-End CINN-SQR v2 (full model)

Exports all numerical tables (CSV/JSON) and publication-quality diagnostic plots.
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core_models import (
    load_uvvis_dataset,
    run_unified_sgf,
    run_mcr_als,
    train_cinn_sqr,
    predict_cinn_sqr,
    fit_boltzmann_phenomenological,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Fe-DA_UV-Vis.xlsx")
OUT_DIR = os.path.join(BASE_DIR, "results", "step1_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['lines.linewidth'] = 1.0
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

wl, phs, D_raw, D_sg = load_uvvis_dataset(DATA_PATH, ph_min=3.0, ph_max=9.0)
print(f"Loaded Fe-DA UV-Vis dataset: D shape = {D_sg.shape}, wl = {wl[0]}-{wl[-1]} nm, pH = {phs[0]}-{phs[-1]}")

# 1. Unified SGF
t0 = time.time()
sgf = run_unified_sgf(wl, phs, D_sg)
print(f"[SGF] ({time.time()-t0:.1f}s) R2 = {sgf['r2'].mean():.4f} +/- {sgf['r2'].std():.4f} (min={sgf['r2'].min():.4f}), "
      f"RMSE = {sgf['rmse'].mean():.4f} +/- {sgf['rmse'].std():.4f}")

# 2. EFA-MCR-ALS (3-comp on offset-corrected spectra + 4-comp on raw smoothed spectra)
t0 = time.time()
offset = D_sg.min(axis=1, keepdims=True)
D_bc = D_sg - offset
mcr3 = run_mcr_als(wl, D_bc, n_comp=3, unimodal_cols=(0, 1, 2), offset_vec=offset)
mcr4 = run_mcr_als(wl, D_sg, n_comp=4, unimodal_cols=(0, 1, 2), offset_vec=None)
print(f"[MCR-ALS 3-comp] ({time.time()-t0:.1f}s) LOF = {mcr3['lof']:.3f}%, ExpVar = {mcr3['exp_var']:.3f}%, "
      f"peaks = {[round(p,1) for p in mcr3['peaks']]} nm | "
      f"R2 = {mcr3['r2'].mean():.4f} +/- {mcr3['r2'].std():.4f}, RMSE = {mcr3['rmse'].mean():.4f} +/- {mcr3['rmse'].std():.4f}")
print(f"[MCR-ALS 4-comp] LOF = {mcr4['lof']:.3f}%, ExpVar = {mcr4['exp_var']:.3f}%, "
      f"peaks = {[round(p,1) for p in mcr4['peaks']]} nm | "
      f"R2 = {mcr4['r2'].mean():.4f} +/- {mcr4['r2'].std():.4f}, RMSE = {mcr4['rmse'].mean():.4f} +/- {mcr4['rmse'].std():.4f}")

# 3. Clean End-to-End CINN-SQR v2 (Full)
t0 = time.time()
model_full, loss_bd = train_cinn_sqr(D_sg, phs, wl, config='full', prior_scale=1.0, seed=42, epochs=2600)
cinn = predict_cinn_sqr(model_full, D_sg, phs, wl)
boltz = fit_boltzmann_phenomenological(phs, cinn['fracs'])
print(f"[CINN-SQR Full] ({time.time()-t0:.1f}s) R2 = {cinn['r2'].mean():.4f} +/- {cinn['r2'].std():.4f} (min={cinn['r2'].min():.4f}), "
      f"RMSE = {cinn['rmse'].mean():.4f} +/- {cinn['rmse'].std():.4f}")
print(f"  Learned spectral params (Mono, Bis, Tris, G0):")
print(f"    modes = {[round(v, 1) for v in cinn['modes_nm']]} nm")
print(f"    mu    = {[round(v, 2) for v in cinn['params']['mu']]} nm")
print(f"    sigma = {[round(v, 2) for v in cinn['params']['sigma']]} nm")
print(f"    alpha = {[round(v, 3) for v in cinn['params']['alpha']]}")
print(f"  Actual converged loss breakdown (%):")
for k, v in loss_bd['pct'].items():
    print(f"    {k:12s}: {v:6.2f}%")
print(f"  Boltzmann phenomenological fit:")
print(f"    Mono: pH0={boltz['mono']['pH0']:.4f}, dpH={boltz['mono']['dpH']:.4f}, R2={boltz['mono']['R2']:.4f}")
print(f"    Tris: pH0={boltz['tris']['pH0']:.4f}, dpH={boltz['tris']['dpH']:.4f}, R2={boltz['tris']['R2']:.4f}")
print(f"    Bis peak at pH={boltz['bis_peak_pH']:.1f} (max={boltz['bis_max']:.4f})")

# Compute Total Variation (smoothness metric of fraction profiles across pH)
def total_variation(fracs):
    return float(np.sum(np.abs(np.diff(fracs, axis=0))))

tv_sgf = total_variation(sgf['fracs'])
tv_mcr = total_variation(mcr3['fracs'])
tv_cinn = total_variation(cinn['fracs'])
print(f"\n  Profile Total Variation (lower = smoother): SGF={tv_sgf:.3f}, MCR-ALS={tv_mcr:.3f}, CINN-SQR={tv_cinn:.3f}")

# Save numerical tables
pd.DataFrame({
    'pH': phs,
    'SGF_Mono': sgf['fracs'][:, 0], 'SGF_Bis': sgf['fracs'][:, 1], 'SGF_Tris': sgf['fracs'][:, 2],
    'SGF_R2': sgf['r2'], 'SGF_RMSE': sgf['rmse'],
    'MCR3_Mono': mcr3['fracs'][:, 0], 'MCR3_Bis': mcr3['fracs'][:, 1], 'MCR3_Tris': mcr3['fracs'][:, 2],
    'MCR3_R2': mcr3['r2'], 'MCR3_RMSE': mcr3['rmse'],
    'CINN_Mono': cinn['fracs'][:, 0], 'CINN_Bis': cinn['fracs'][:, 1], 'CINN_Tris': cinn['fracs'][:, 2],
    'CINN_R2': cinn['r2'], 'CINN_RMSE': cinn['rmse'],
}).to_csv(os.path.join(OUT_DIR, "benchmark_all_models.csv"), index=False)

summary = {
    'SGF': {'R2_mean': float(sgf['r2'].mean()), 'R2_std': float(sgf['r2'].std()), 'R2_min': float(sgf['r2'].min()),
            'RMSE_mean': float(sgf['rmse'].mean()), 'RMSE_std': float(sgf['rmse'].std()), 'TV': tv_sgf},
    'MCR_ALS_3comp': {'R2_mean': float(mcr3['r2'].mean()), 'R2_std': float(mcr3['r2'].std()), 'R2_min': float(mcr3['r2'].min()),
                      'RMSE_mean': float(mcr3['rmse'].mean()), 'RMSE_std': float(mcr3['rmse'].std()),
                      'LOF_pct': float(mcr3['lof']), 'ExpVar_pct': float(mcr3['exp_var']),
                      'peaks_nm': [float(p) for p in mcr3['peaks']], 'TV': tv_mcr},
    'MCR_ALS_4comp': {'R2_mean': float(mcr4['r2'].mean()), 'R2_std': float(mcr4['r2'].std()),
                      'RMSE_mean': float(mcr4['rmse'].mean()), 'RMSE_std': float(mcr4['rmse'].std()),
                      'LOF_pct': float(mcr4['lof']), 'ExpVar_pct': float(mcr4['exp_var']),
                      'peaks_nm': [float(p) for p in mcr4['peaks']]},
    'CINN_SQR_Full': {'R2_mean': float(cinn['r2'].mean()), 'R2_std': float(cinn['r2'].std()), 'R2_min': float(cinn['r2'].min()),
                      'RMSE_mean': float(cinn['rmse'].mean()), 'RMSE_std': float(cinn['rmse'].std()), 'TV': tv_cinn,
                      'spectral_params': cinn['params'], 'loss_pct': loss_bd['pct'],
                      'boltzmann': {
                          'mono_pH0': float(boltz['mono']['pH0']), 'mono_dpH': float(boltz['mono']['dpH']), 'mono_R2': float(boltz['mono']['R2']),
                          'tris_pH0': float(boltz['tris']['pH0']), 'tris_dpH': float(boltz['tris']['dpH']), 'tris_R2': float(boltz['tris']['R2']),
                          'bis_peak_pH': boltz['bis_peak_pH'], 'bis_max': boltz['bis_max'],
                      }}
}
with open(os.path.join(OUT_DIR, "step1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

# ==========================================================
# Plot 1: Main 3-Model Comparison + EFA + Component Spectra
# ==========================================================
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
colors = ['#35978F', '#3B78A8', '#7E5FA4']
names = ['Mono (1:1)', 'Bis (1:2)', 'Tris (1:3)']

# Top row: Speciation trajectories
for ax, fracs, title in [
    (axes[0, 0], sgf['fracs'], f"(a) Unified SGF\nR²={sgf['r2'].mean():.4f}, RMSE={sgf['rmse'].mean():.4f}, TV={tv_sgf:.2f}"),
    (axes[0, 1], mcr3['fracs'], f"(b) EFA-MCR-ALS (3-comp, LOF={mcr3['lof']:.2f}%)\nR²={mcr3['r2'].mean():.4f}, RMSE={mcr3['rmse'].mean():.4f}, TV={tv_mcr:.2f}"),
    (axes[0, 2], cinn['fracs'], f"(c) Clean CINN-SQR (Full)\nR²={cinn['r2'].mean():.4f}, RMSE={cinn['rmse'].mean():.4f}, TV={tv_cinn:.2f}"),
]:
    for k in range(3):
        ax.plot(phs, fracs[:, k], 'o-', color=colors[k], ms=3.2, lw=1.6, label=names[k])
    if 'CINN-SQR' in title:
        ax.plot(phs, boltz['mono']['curve'], '--', color='#3D7361', lw=1.3, alpha=0.85, label='Mono Boltzmann')
        ax.plot(phs, boltz['tris']['curve'], '--', color='#634880', lw=1.3, alpha=0.85, label='Tris Boltzmann')
    ax.set_title(title, fontsize=10.5, fontweight='bold')
    ax.set_xlabel('pH')
    ax.set_ylabel('Relative Optical Contribution')
    ax.set_ylim(-0.04, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='best')

# Bottom-left: EFA singular value evolution (for R4!)
ax = axes[1, 0]
for k in range(4):
    ax.plot(phs, np.log10(mcr3['efa_fwd'][:, k] + 1e-6), '-', lw=1.5, label=f'Fwd SV{k+1}')
    ax.plot(phs, np.log10(mcr3['efa_bwd'][:, k] + 1e-6), '--', lw=1.2, alpha=0.8)
ax.set_title('(d) EFA Singular Value Trajectories\n(solid=Forward, dashed=Backward)', fontsize=10.5, fontweight='bold')
ax.set_xlabel('pH')
ax.set_ylabel('log10(Singular Value)')
ax.grid(alpha=0.25)
ax.legend(fontsize=8)

# Bottom-mid: Pure component spectra (MCR-ALS vs CINN-SQR)
ax = axes[1, 1]
for k in range(3):
    g_c = cinn['unit_spectra'][k]
    s_m = mcr3['S'][k]
    ax.plot(wl, g_c / g_c.max(), '-', color=colors[k], lw=2.0, label=f'CINN {names[k]}')
    ax.plot(wl, s_m / s_m.max(), '--', color=colors[k], lw=1.4, alpha=0.8, label=f'MCR {names[k]}')
g0_u = cinn['unit_spectra'][3]
ax.plot(wl, g0_u / g0_u.max(), ':', color='gray', lw=1.5, label=f"CINN G0 ({cinn['params']['mu'][3]:.0f} nm)")
ax.set_title('(e) Extracted Component Spectra\n(solid=CINN-SQR, dashed=MCR-ALS)', fontsize=10.5, fontweight='bold')
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Normalized Intensity')
ax.grid(alpha=0.25)
ax.legend(fontsize=7.2, ncol=2)

# Bottom-right: Representative CINN-SQR decompositions (pH 3.0, 4.5, 6.0, 7.5, 9.0)
ax = axes[1, 2]
for target_ph, col in [(3.0, '#35978F'), (4.5, '#76AEAA'), (6.0, '#3B78A8'), (7.5, '#7B7EB2'), (9.0, '#7E5FA4')]:
    idx = np.argmin(np.abs(phs - target_ph))
    ax.plot(wl, D_sg[idx], '-', color=col, lw=1.5, alpha=0.45, label=f'Exp pH {target_ph:.1f}')
    ax.plot(wl, cinn['preds'][idx], '--', color=col, lw=1.5)
ax.set_title('(f) CINN-SQR Spectral Reconstructions\n(solid=Exp, dashed=Pred)', fontsize=10.5, fontweight='bold')
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Absorbance (a.u.)')
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, ncol=2)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step1_benchmark_comparison.png"), dpi=200)
plt.close()

# ==========================================================
# Plot 2: Detailed 5-panel CINN-SQR spectral deconvolution (Baseline-Corrected from y=0, Fig. 4 style)
# ==========================================================
fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), dpi=200)
for ax, target_ph in zip(axes, [3.0, 4.5, 6.0, 7.5, 9.0]):
    idx = np.argmin(np.abs(phs - target_ph))
    g0_c, m_c, b_c, t_c = [c[idx] for c in cinn['comps']]
    bg_c = cinn['baseline'][idx]
    ax.plot(wl, D_sg[idx] - bg_c, '-', color='#2F3842', lw=1.6, alpha=0.85, label='Exp (offset-corr)')
    ax.plot(wl, cinn['preds'][idx] - bg_c, '--', color='#634880', lw=1.6, label='CINN-SQR')
    ax.fill_between(wl, 0.0, m_c, color='#35978F', alpha=0.22, label='Mono')
    ax.fill_between(wl, 0.0, b_c, color='#3B78A8', alpha=0.22, label='Bis')
    ax.fill_between(wl, 0.0, t_c, color='#7E5FA4', alpha=0.22, label='Tris')
    if target_ph <= 4.5:
        ax.fill_between(wl, 0.0, g0_c, color='#94A0AD', alpha=0.22, label='G0')
    ax.axhline(0.0, color='k', lw=0.8, alpha=0.6)
    ax.set_title(f"pH {target_ph:.1f} (R²={cinn['r2'][idx]:.4f})", fontsize=10, fontweight='bold')
    ax.set_xlabel('Wavelength (nm)')
    if target_ph == 3.0:
        ax.set_ylabel('Baseline-Corrected Absorbance (a.u.)')
        ax.legend(fontsize=6.5, loc='upper right')
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step1_cinn_deconv_5ph.png"), dpi=200)
plt.close()
print(f"\nSaved Step 1 outputs to: {OUT_DIR}")
