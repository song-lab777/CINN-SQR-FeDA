# CINN-SQR: Continuous Spectral Resolution of Fe³⁺–Dopamine Coordination

Official Python implementation and numerical UV–Vis datasets accompanying the manuscript:

> **Continuous evolution analysis of coordination structures in the Fe³⁺–dopamine system using a chemistry-informed neural network model**  
> Zisong Yuan, Zhonghao Wang, Bincan Deng, Zhuohao Gu, Yiyan He*, and Yuwen Cui*  
> *Microchemical Journal* (2026)

![Graphical Abstract](assets/graphical_abstract.png)

---

## Overview

Overlapping visible ligand-to-metal charge-transfer (LMCT) bands in aqueous metal–polyphenol systems pose a well-known challenge for tracking continuous pH-driven coordination transitions (`Mono 1:1 → Bis 1:2 → Tris 1:3`). **CINN-SQR** pairs a baseline-invariant dual-branch neural encoder with a physics-guided unit-area skewed Gaussian decoder and a horizontal non-negative offset baseline (`b₀(pH) ≥ 0`), keeping experimental spectral data fidelity dominant (**87.7%** of converged loss) while mitigating both spectrum-by-spectrum jitter (SGF) and rotational ambiguity / auxiliary band mixing (EFA-MCR-ALS).

### Key Benchmark Highlights (61 × 801 Fe–DA Dataset, pH 3.0–9.0, 400–800 nm)

| Model / Validation Regime | Mean *R*² (± SD) | Mean RMSE (± SD) | Cross-pH TV | Key Validation Result |
| :--- | :---: | :---: | :---: | :--- |
| **Unified SGF** (61 states) | 0.9917 ± 0.0061 | 0.0314 ± 0.0191 | 6.18 | Local jitter (pH 3.0–4.5, 8.5–9.0) |
| **EFA-MCR-ALS** (3-comp) | 0.9308 ± 0.1807 | 0.0258 ± 0.0199 | 3.79 | LOF = 3.81%; rotational ambiguity & *G*₀ mixing |
| **CINN-SQR (Full)** | **0.9732 ± 0.0360** | **0.0396 ± 0.0184** | **4.08** | −34% TV vs. SGF (block-bootstrap *p* = 0.0048) |
| **CINN-SQR (No-Mono L3)** | 0.9727 | 0.0400 | 4.09 | MAE vs. Full L4 = **0.0002** |
| **CINN-SQR (5-Fold CV)** | 0.9372 ± 0.1542 | 0.0450 ± 0.0198 | — | Held-out optical fraction MAE = **0.0155** |
| **CINN-SQR (External B2/B3)** | **0.9338 ± 0.1025** | **0.0560 ± 0.0250** | — | 44 unseen spectra; *n* = 3 inter-batch SD = **0.0289** |
| **Synthetic Ground Truth** | — | 0.0373 | 3.84 | Optical MAE = **0.0259**; calibrated molar MAE = **0.0270** |

---

## Repository Structure

```text
CINN-SQR-FeDA/
├── core_models.py                     # Unit-area skewed Gaussian basis, SGF, EFA-MCR-ALS, CINN-SQR
├── step1_benchmark.py                 # Three-way benchmark (SGF vs. EFA-MCR-ALS vs. CINN-SQR)
├── step2_ablation_cv_stats.py         # L1–L4 ablation, 50× prior scaling, 5-fold CV, multi-seed, block-bootstrap
├── step3_synthetic_thermodynamic.py   # Coupled pKa / Fe3+ hydrolysis synthetic ground-truth benchmark
├── step4_experimental_validation.py   # Blind Batch 2/3 validation, Beer–Lambert ε calibration, Job plots
├── run_all.py                         # One-command full reproduction pipeline
├── requirements.txt                   # Python dependencies
├── assets/
│   └── graphical_abstract.png         # Graphical Abstract
└── data/
    ├── Fe-DA_UV-Vis.xlsx              # Batch 1 training titration (61 pH states × 801 wavelengths)
    ├── Batch2_pH_scan.xlsx            # Independent replicate Batch 2 (31 states, 0.2 pH step)
    ├── Batch3_pH_scan.xlsx            # Independent replicate Batch 3 (13 states, 0.5 pH step)
    ├── Eps_Mono_pH3.5.xlsx            # Mono Beer–Lambert calibration & Fe:DA 1:3–1:30 saturation check
    ├── Eps_Bis_pH6.0.xlsx             # Bis Beer–Lambert calibration
    ├── Eps_Tris_pH8.8.xlsx            # Tris Beer–Lambert calibration
    ├── Job_pH3.6.xlsx                 # Job continuous variation plot at pH 3.6 (1:1 Mono)
    ├── Job_pH6.0.xlsx                 # Job continuous variation plot at pH 6.0 (Bis band)
    └── Job_pH8.5.xlsx                 # Job continuous variation plot at pH 8.5 (1:3 Tris)
```

---

## Quick Start

### 1. Environment Setup (Python 3.10–3.12)

```bash
git clone https://github.com/song-lab777/CINN-SQR-FeDA.git
cd CINN-SQR-FeDA
pip install -r requirements.txt
```

### 2. Reproduce All Results

Run the complete four-stage pipeline (outputs are written to `./results/`):

```bash
python run_all.py
```

Or run individual modules directly:

```bash
python step1_benchmark.py                # Three-way benchmark (SGF, EFA-MCR-ALS, CINN-SQR)
python step2_ablation_cv_stats.py        # L1–L4 ablation, 50x weight scaling, 5-fold CV, stats
python step3_synthetic_thermodynamic.py  # Mass-balance equilibrium synthetic benchmark
python step4_experimental_validation.py  # Blind Batch 2/3, Job plots, Beer–Lambert ε & molar conversion
```

*(Note: Run `step1_benchmark.py` before `step2_ablation_cv_stats.py`, as Step 2 reads `results/step1_benchmark/benchmark_all_models.csv` for paired statistical testing.)*

---

## License

This project is released under the [MIT License](LICENSE).
