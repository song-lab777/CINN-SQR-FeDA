\
\
\
\
\

import subprocess
import sys

SCRIPTS = [
    "step1_benchmark.py",
    "step2_ablation_cv_stats.py",
    "step3_synthetic_thermodynamic.py",
    "step4_experimental_validation.py",
]

if __name__ == "__main__":
    for script in SCRIPTS:
        print(f"\n{'='*64}\nRunning {script} ...\n{'='*64}")
        res = subprocess.run([sys.executable, script], check=True)
    print("\nAll reproduction steps completed successfully. Outputs saved in ./results/")
