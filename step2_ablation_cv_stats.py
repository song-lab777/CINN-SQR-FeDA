"""
step2_ablation_cv_stats.py
Runs:
  1. 5-Level Hierarchical Ablation (M1: L_data,abs only -> M2: +LMCT bounds & L_data,rel ->
     M3: +L_smooth [w/o L_bound] -> M4: +L_bound [w/o L_mono, L_uni] -> M5: Full CINN-SQR)
  2. Loss-Weight Sensitivity Analysis (prior_scale = 0.1x, 0.25x, 0.5x, 1.0x, 2.0x, 5.0x)
  3. 5-Fold Cross-Validation (held-out pH out-of-sample generalization)
  4. Multi-Seed Reproducibility (N = 5 independent runs)
  5. Autocorrelation-Aware Paired Statistical Tests (Wilcoxon signed-rank + Moving Block Bootstrap)
     comparing CINN-SQR vs SGF and CINN-SQR vs MCR-ALS.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core_models import (
    load_uvvis_dataset,
    train_cinn_sqr,
    predict_cinn_sqr,
    calc_spectral_metrics,
    fit_boltzmann_phenomenological,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Fe-DA_UV-Vis.xlsx")
STEP1_CSV = os.path.join(BASE_DIR, "results", "step1_benchmark", "benchmark_all_models.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "step2_ablation_cv_stats")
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
df_s1 = pd.read_csv(STEP1_CSV)

def tv(fracs):
    return float(np.sum(np.abs(np.diff(fracs, axis=0))))

# ==========================================================
# 1. 5-Level Hierarchical Ablation (M1-M5)
# ==========================================================
print("=== [1/4] 5-Level Hierarchical Ablation (M1-M5) ===")
ablation_configs = [
    ('data_only',    'M1: L_data,abs (unconstrained bands)'),
    ('shape_region', 'M2: L_data,abs + L_data,rel (bounded LMCT bands)'),
    ('smooth_only',  'M3: L_data,abs + L_data,rel + L_smooth'),
    ('no_mono',      'M4: L_data,abs + L_data,rel + L_smooth + L_bound'),
    ('full',         'M5: L_data,abs + L_data,rel + L_smooth + L_bound + L_mono + L_uni (Full)'),
]
ablation_res = {}
ablation_table = []

for cfg, label in ablation_configs:
    t0 = time.time()
    m, bd = train_cinn_sqr(D_sg, phs, wl, config=cfg, prior_scale=1.0, seed=42, epochs=2600)
    res = predict_cinn_sqr(m, D_sg, phs, wl)
    res['loss_pct'] = bd['pct']
    res['TV'] = tv(res['fracs'])
    ablation_res[cfg] = res
    ablation_table.append({
        'Config': label,
        'R2_mean': float(res['r2'].mean()),
        'R2_std': float(res['r2'].std()),
        'R2_min': float(res['r2'].min()),
        'RMSE_mean': float(res['rmse'].mean()),
        'RMSE_std': float(res['rmse'].std()),
        'TV': res['TV'],
        'Mono_pH3': float(res['fracs'][0, 0]),
        'Bis_pH9': float(res['fracs'][-1, 1]),
        'Tris_pH9': float(res['fracs'][-1, 2]),
        'Data_loss_pct': float(bd['pct']['L_data_abs'] + bd['pct']['L_data_rel']),
    })
    print(f"  {label:38s} ({time.time()-t0:4.1f}s) | R2={res['r2'].mean():.4f} +/- {res['r2'].std():.4f} "
          f"| RMSE={res['rmse'].mean():.4f} | TV={res['TV']:.3f}")

mae_m3_vs_m4 = float(np.mean(np.abs(ablation_res['smooth_only']['fracs'] - ablation_res['no_mono']['fracs'])))
mae_nomono_vs_full = float(np.mean(np.abs(ablation_res['no_mono']['fracs'] - ablation_res['full']['fracs'])))
max_nomono_vs_full = float(np.max(np.abs(ablation_res['no_mono']['fracs'] - ablation_res['full']['fracs'])))
print(f"  >> M3 (w/o L_bound) vs M4 (+L_bound): MAE={mae_m3_vs_m4:.4f}")
print(f"  >> M4 (w/o L_mono, L_uni) vs M5 (Full): MAE={mae_nomono_vs_full:.4f}, MaxDiff={max_nomono_vs_full:.4f}")
pd.DataFrame(ablation_table).to_csv(os.path.join(OUT_DIR, "ablation_summary.csv"), index=False)

# ==========================================================
# 2. Loss-Weight Sensitivity Analysis
# ==========================================================
print("\n=== [2/4] Prior Weight Sensitivity Analysis (0.1x to 5.0x) ===")
scales = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
sens_rows = []
sens_fracs = {}
ref_fracs = ablation_res['full']['fracs']

for sc in scales:
    m, bd = train_cinn_sqr(D_sg, phs, wl, config='full', prior_scale=sc, seed=42, epochs=2200)
    res = predict_cinn_sqr(m, D_sg, phs, wl)
    bz = fit_boltzmann_phenomenological(phs, res['fracs'])
    sens_fracs[sc] = res['fracs']
    mae_vs_1x = float(np.mean(np.abs(res['fracs'] - ref_fracs)))
    sens_rows.append({
        'prior_scale': sc,
        'R2_mean': float(res['r2'].mean()),
        'RMSE_mean': float(res['rmse'].mean()),
        'TV': tv(res['fracs']),
        'Mono_pH0': float(bz['mono']['pH0']),
        'Tris_pH0': float(bz['tris']['pH0']),
        'Bis_peak_pH': bz['bis_peak_pH'],
        'MAE_vs_1x': mae_vs_1x,
        'Data_loss_pct': float(bd['pct']['L_data_abs'] + bd['pct']['L_data_rel']),
    })
    print(f"  scale={sc:4.2f}x | R2={res['r2'].mean():.4f} | RMSE={res['rmse'].mean():.4f} | "
          f"Mono_pH0={bz['mono']['pH0']:.3f} | Tris_pH0={bz['tris']['pH0']:.3f} | MAE_vs_1x={mae_vs_1x:.4f}")
pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "sensitivity_summary.csv"), index=False)

# ==========================================================
# 3. 5-Fold CV + Multi-Seed Reproducibility (N=5)
# ==========================================================
print("\n=== [3/4] 5-Fold Cross-Validation & Multi-Seed Reproducibility ===")
cv_preds = np.zeros_like(D_sg)
cv_fracs = np.zeros((len(phs), 3))
for fold in range(5):
    val_idx = np.arange(fold, len(phs), 5)
    tr_idx = np.setdiff1d(np.arange(len(phs)), val_idx)
    m_cv, _ = train_cinn_sqr(D_sg[tr_idx], phs[tr_idx], wl, config='full', prior_scale=1.0, seed=100 + fold, epochs=2200)
    res_cv = predict_cinn_sqr(m_cv, D_sg[val_idx], phs[val_idx], wl)
    cv_preds[val_idx] = res_cv['preds']
    cv_fracs[val_idx] = res_cv['fracs']

r2_cv, rmse_cv = calc_spectral_metrics(D_sg, cv_preds)
cv_frac_mae = float(np.mean(np.abs(cv_fracs - ref_fracs)))
print(f"  5-Fold CV (Out-of-Sample): R2={r2_cv.mean():.4f} +/- {r2_cv.std():.4f} (min={r2_cv.min():.4f}), "
      f"RMSE={rmse_cv.mean():.4f} +/- {rmse_cv.std():.4f}, Frac MAE vs Full={cv_frac_mae:.4f}")

# Multi-seed runs (N=5)
seed_fracs_list = []
seed_rows = []
for s in [42, 101, 202, 303, 404]:
    ms, _ = train_cinn_sqr(D_sg, phs, wl, config='full', prior_scale=1.0, seed=s, epochs=2200)
    rs = predict_cinn_sqr(ms, D_sg, phs, wl)
    bzs = fit_boltzmann_phenomenological(phs, rs['fracs'])
    seed_fracs_list.append(rs['fracs'])
    seed_rows.append({
        'seed': s, 'R2_mean': float(rs['r2'].mean()), 'RMSE_mean': float(rs['rmse'].mean()),
        'Mono_pH0': float(bzs['mono']['pH0']), 'Tris_pH0': float(bzs['tris']['pH0']), 'Bis_peak_pH': bzs['bis_peak_pH']
    })
seed_arr = np.array(seed_fracs_list)  # (5, 61, 3)
df_seeds = pd.DataFrame(seed_rows)
df_seeds.to_csv(os.path.join(OUT_DIR, "multiseed_summary.csv"), index=False)
print(f"  Multi-Seed (N=5): R2={df_seeds['R2_mean'].mean():.4f} +/- {df_seeds['R2_mean'].std():.5f}, "
      f"RMSE={df_seeds['RMSE_mean'].mean():.4f} +/- {df_seeds['RMSE_mean'].std():.5f}, "
      f"Mono_pH0={df_seeds['Mono_pH0'].mean():.4f} +/- {df_seeds['Mono_pH0'].std():.4f}, "
      f"Tris_pH0={df_seeds['Tris_pH0'].mean():.4f} +/- {df_seeds['Tris_pH0'].std():.4f}, "
      f"Max pointwise SD={seed_arr.std(axis=0).max():.4f}")

# ==========================================================
# 4. Autocorrelation-Aware Paired Statistical Tests
# ==========================================================
print("\n=== [4/4] Paired Statistical Tests (Wilcoxon + Moving Block Bootstrap) ===")
def moving_block_bootstrap_diff(a, b, block_len=5, n_boot=5000, seed=2026):
    """Test mean(a - b) accounting for serial autocorrelation along pH via circular block bootstrap."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    obs = float(np.mean(diff))
    n_blocks = int(np.ceil(n / block_len))
    boot_means = np.empty(n_boot)
    for b_idx in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
        boot_means[b_idx] = np.mean(diff[idx])
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value (centered)
    p_boot = float(2.0 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0)))
    stat_w, p_w = wilcoxon(a, b, zero_method='wilcox')
    return {
        'mean_diff': obs,
        'ci95_low': float(ci_lo),
        'ci95_high': float(ci_hi),
        'p_block_boot': p_boot,
        'wilcoxon_stat': float(stat_w),
        'p_wilcoxon': float(p_w),
    }

sgf_fracs = df_s1[['SGF_Mono', 'SGF_Bis', 'SGF_Tris']].values
mcr_fracs = df_s1[['MCR3_Mono', 'MCR3_Bis', 'MCR3_Tris']].values
cinn_fracs = ablation_res['full']['fracs']

step_sgf = np.sum(np.abs(np.diff(sgf_fracs, axis=0)), axis=1)
step_mcr = np.sum(np.abs(np.diff(mcr_fracs, axis=0)), axis=1)
step_cinn = np.sum(np.abs(np.diff(cinn_fracs, axis=0)), axis=1)

stats_out = {
    'CINN_vs_SGF_R2': moving_block_bootstrap_diff(ablation_res['full']['r2'], df_s1['SGF_R2'].values),
    'CINN_vs_SGF_RMSE': moving_block_bootstrap_diff(ablation_res['full']['rmse'], df_s1['SGF_RMSE'].values),
    'CINN_vs_SGF_StepRoughness': moving_block_bootstrap_diff(step_cinn, step_sgf),
    'CINN_vs_MCR3_R2': moving_block_bootstrap_diff(ablation_res['full']['r2'], df_s1['MCR3_R2'].values),
    'CINN_vs_MCR3_RMSE': moving_block_bootstrap_diff(ablation_res['full']['rmse'], df_s1['MCR3_RMSE'].values),
    'CINN_vs_MCR3_StepRoughness': moving_block_bootstrap_diff(step_cinn, step_mcr),
    'CV5_R2_mean': float(r2_cv.mean()), 'CV5_R2_std': float(r2_cv.std()),
    'CV5_RMSE_mean': float(rmse_cv.mean()), 'CV5_RMSE_std': float(rmse_cv.std()),
    'CV5_Frac_MAE': cv_frac_mae,
    'NoMono_vs_Full_MAE': mae_nomono_vs_full, 'NoMono_vs_Full_MaxDiff': max_nomono_vs_full,
}
for k, v in stats_out.items():
    if isinstance(v, dict):
        print(f"  {k:28s}: diff={v['mean_diff']:+.4f}, 95%CI=[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}], "
              f"p_boot={v['p_block_boot']:.4g}, p_wilcoxon={v['p_wilcoxon']:.4g}")

with open(os.path.join(OUT_DIR, "step2_stats_summary.json"), "w", encoding="utf-8") as f:
    json.dump(stats_out, f, indent=2)

# ==========================================================
# Plot A: 5-Level Hierarchical Ablation (Fig. S11, M1-M5)
# ==========================================================
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
cfg_styles = {
    'data_only':    ('#94A0AD', ':',  r'M1: $L_{\mathrm{data,abs}}$ (unconstrained bands)'),
    'shape_region': ('#76AEAA', '-.', r'M2: $L_{\mathrm{data,abs}} + L_{\mathrm{data,rel}}$ (bounded LMCT bands)'),
    'smooth_only':  ('#35978F', '-',  r'M3: $L_{\mathrm{data,abs}} + L_{\mathrm{data,rel}} + L_{\mathrm{smooth}}$'),
    'no_mono':      ('#3B78A8', '--', r'M4: $L_{\mathrm{data,abs}} + L_{\mathrm{data,rel}} + L_{\mathrm{smooth}} + L_{\mathrm{bound}}$'),
    'full':         ('#7E5FA4', '-',  r'M5: $L_{\mathrm{data,abs}} + L_{\mathrm{data,rel}} + L_{\mathrm{smooth}} + L_{\mathrm{bound}} + L_{\mathrm{mono}} + L_{\mathrm{uni}}$ (Full)'),
}

# (a) R2 across pH
ax = axes[0, 0]
for cfg, (c, ls, lb) in cfg_styles.items():
    ax.plot(phs, ablation_res[cfg]['r2'], color=c, ls=ls, lw=2.0, label=lb)
ax.set_title('(a) Spectral R² Across pH', fontsize=11, fontweight='bold')
ax.set_xlabel('pH', fontweight='bold'); ax.set_ylabel('R²', fontweight='bold')
ax.set_ylim(0.53, 1.02)

# (b) RMSE across pH
ax = axes[0, 1]
for cfg, (c, ls, lb) in cfg_styles.items():
    ax.plot(phs, ablation_res[cfg]['rmse'], color=c, ls=ls, lw=2.0, label=lb)
ax.set_title('(b) Spectral RMSE Across pH', fontsize=11, fontweight='bold')
ax.set_xlabel('pH', fontweight='bold'); ax.set_ylabel('RMSE (a.u.)', fontweight='bold')

# (c) Residual density
ax = axes[0, 2]
bins = np.linspace(-0.15, 0.15, 80)
for cfg, (c, ls, lb) in cfg_styles.items():
    res_flat = (D_sg - ablation_res[cfg]['preds']).ravel()
    ax.hist(res_flat, bins=bins, density=True, histtype='step', color=c, ls=ls, lw=2.0, label=lb)
ax.set_title('(c) Reconstruction Residual Density', fontsize=11, fontweight='bold')
ax.set_xlabel('Residual (a.u.)', fontweight='bold'); ax.set_ylabel('Probability Density', fontweight='bold')

# (d-f) Mono, Bis, Tris across ablation levels
for idx_sp, (sp_name, sub) in enumerate([('Mono (1:1)', '(d)'), ('Bis (1:2)', '(e)'), ('Tris (1:3)', '(f)')]):
    ax = axes[1, idx_sp]
    for cfg, (c, ls, lb) in cfg_styles.items():
        ax.plot(phs, ablation_res[cfg]['fracs'][:, idx_sp], color=c, ls=ls, lw=2.0, label=lb)
    ax.set_title(f'{sub} {sp_name} Contribution', fontsize=11, fontweight='bold')
    ax.set_xlabel('pH', fontweight='bold'); ax.set_ylabel(f'{sp_name.split()[0]} Fraction', fontweight='bold')
    ax.set_ylim(-0.04, 1.06)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=10.0)
plt.tight_layout(rect=[0, 0, 1, 0.89])
plt.savefig(os.path.join(OUT_DIR, "step2_hierarchical_ablation.png"), dpi=300)
plt.close()

# ==========================================================
# Plot B: Sensitivity Analysis + 5-Fold CV + Multi-Seed Band
# ==========================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
colors = ['#35978F', '#3B78A8', '#7E5FA4']
names = ['Mono', 'Bis', 'Tris']

# (a) Weight sensitivity curves
ax = axes[0]
alphas_sc = np.linspace(0.25, 1.0, len(scales))
for sc, al in zip(scales, alphas_sc):
    for k in range(3):
        lb = f'{names[k]} (0.1x–5x)' if sc == 1.0 else None
        ax.plot(phs, sens_fracs[sc][:, k], color=colors[k], alpha=al, lw=2.0 if sc == 1.0 else 1.0, label=lb)
ax.set_title('(a) Prior Weight Sensitivity (0.1x–5.0x)', fontsize=10.5, fontweight='bold')
ax.set_xlabel('pH'); ax.set_ylabel('Relative Optical Contribution'); ax.set_ylim(-0.04, 1.04)
ax.grid(alpha=0.25); ax.legend(fontsize=8)

# (b) 5-fold CV vs Full
ax = axes[1]
for k in range(3):
    ax.plot(phs, ref_fracs[:, k], '-', color=colors[k], lw=1.8, label=f'Full {names[k]}')
    ax.scatter(phs, cv_fracs[:, k], color=colors[k], s=18, facecolors='none', lw=1.1, label=f'CV {names[k]}')
ax.set_title(f'(b) 5-Fold CV Out-of-Sample\n(CV R²={r2_cv.mean():.4f}, Frac MAE={cv_frac_mae:.4f})', fontsize=10.5, fontweight='bold')
ax.set_xlabel('pH'); ax.set_ylabel('Relative Optical Contribution'); ax.set_ylim(-0.04, 1.04)
ax.grid(alpha=0.25); ax.legend(fontsize=7.5, ncol=2)

# (c) Multi-seed mean +/- 2*SD band
ax = axes[2]
mean_s = seed_arr.mean(axis=0)
sd_s = seed_arr.std(axis=0)
for k in range(3):
    ax.plot(phs, mean_s[:, k], '-', color=colors[k], lw=1.8, label=f'{names[k]} (N=5 mean)')
    ax.fill_between(phs, mean_s[:, k] - 2*sd_s[:, k], mean_s[:, k] + 2*sd_s[:, k], color=colors[k], alpha=0.25)
ax.set_title(f'(c) Multi-Seed Reproducibility (N=5)\n(Max pointwise SD={sd_s.max():.4f})', fontsize=10.5, fontweight='bold')
ax.set_xlabel('pH'); ax.set_ylabel('Relative Optical Contribution'); ax.set_ylim(-0.04, 1.04)
ax.grid(alpha=0.25); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step2_sensitivity_cv_seeds.png"), dpi=200)
plt.close()
print(f"\nSaved Step 2 outputs to: {OUT_DIR}")
