# CINN-SQR

Python code and numerical UV–Vis datasets for continuous spectral resolution of Fe³⁺–dopamine coordination equilibria (pH 3.0–9.0, 400–800 nm), accompanying the manuscript *"Continuous evolution analysis of coordination structures in the Fe³⁺–dopamine system using a chemistry-informed neural network model"*.

## Overview

This repository provides modular Python implementations for:

- **Unified Skewed Gaussian Fitting (SGF)**, **EFA-initialized MCR–ALS**, and **CINN-SQR** (dual-branch neural encoder with a unit-area skewed Gaussian decoder and horizontal non-negative baseline).
- **Computational validation**: five-level hierarchical ablation (`M1–M5`), 50-fold regularizer weight scaling (`0.1×–5.0×`), 5-fold stratified cross-validation, multi-seed reproducibility (`N = 5`), circular moving-block bootstrap and Wilcoxon paired tests, and a mass-balance equilibrium synthetic benchmark.
- **Experimental validation**: zero-retraining inference on two independent replicate titration batches (`Batch 2`, `Batch 3`), end-member Beer–Lambert molar absorptivity calibration (`Mono`, `Bis`, `Tris`) with optical-to-molar conversion, and Job continuous variation plots (`pH 3.6`, `6.0`, `8.5`).

## Repository Structure

```text
CINN-SQR-FeDA/
├── core_models.py                     # Unit-area skewed Gaussian basis, SGF, EFA-MCR-ALS, CINN-SQR
├── step1_benchmark.py                 # Three-way benchmark (SGF vs. EFA-MCR-ALS vs. CINN-SQR)
├── step2_ablation_cv_stats.py         # Ablation, weight sensitivity, 5-fold CV, multi-seed, paired tests
├── step3_synthetic_thermodynamic.py   # Equilibrium mass-balance synthetic ground-truth benchmark
├── step4_experimental_validation.py   # External Batch 2/3 validation, Beer–Lambert ε calibration, Job plots
├── run_all.py                         # Full reproduction script
├── requirements.txt                   # Python dependencies
└── data/
    ├── Fe-DA_UV-Vis.xlsx              # Batch 1 titration (61 pH states × 801 wavelengths)
    ├── Batch2_pH_scan.xlsx            # External replicate Batch 2 (31 states, 0.2 pH step)
    ├── Batch3_pH_scan.xlsx            # External replicate Batch 3 (13 states, 0.5 pH step)
    ├── Eps_Mono_pH3.5.xlsx            # Mono Beer–Lambert calibration & Fe:DA 1:3–1:30 saturation check
    ├── Eps_Bis_pH6.0.xlsx             # Bis Beer–Lambert calibration
    ├── Eps_Tris_pH8.8.xlsx            # Tris Beer–Lambert calibration
    ├── Job_pH3.6.xlsx                 # Job plot at pH 3.6 (1:1 Mono)
    ├── Job_pH6.0.xlsx                 # Job plot at pH 6.0 (Bis band)
    └── Job_pH8.5.xlsx                 # Job plot at pH 8.5 (1:3 Tris)
```

## Requirements & Usage

Tested with Python 3.10–3.12.

```bash
git clone https://github.com/song-lab777/CINN-SQR-FeDA.git
cd CINN-SQR-FeDA
pip install -r requirements.txt
```

Run the full pipeline (results are saved to `./results/`):

```bash
python run_all.py
```

Or run individual scripts sequentially:

```bash
python step1_benchmark.py
python step2_ablation_cv_stats.py
python step3_synthetic_thermodynamic.py
python step4_experimental_validation.py
```

Note: Run `step1_benchmark.py` before `step2_ablation_cv_stats.py`, as Step 2 reads `results/step1_benchmark/benchmark_all_models.csv` for paired statistical testing.

## Citation

Citation details and DOI will be added upon publication.

## License

This project is released under the [MIT License](LICENSE).
