"""Run the eight existing toy examples without importing plotting code."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXAMPLES = (
    "Dummy-Variable.py",
    "House-Price-Prediction.py",
    "KFold.py",
    "Linear-Regression.py",
    "Logistics-Regression.py",
    "Multi-Linear-Regression.py",
    "Supervised-learning.py",
    "Unsupervised-Learning.py",
)


def main():
    env = {**os.environ, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"}
    failures = []
    for filename in EXAMPLES:
        command = [sys.executable, str(ROOT / filename)]
        if filename == "Linear-Regression.py":
            command.append("--no-plot")
        try:
            run = subprocess.run(
                command,
                env=env, cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            if run.returncode or not run.stdout.strip() or "UserWarning:" in run.stderr:
                failures.append(filename)
                print(f"FAIL {filename}: {run.stderr.strip()}")
            else:
                print(f"PASS {filename}")
        except subprocess.TimeoutExpired:
            failures.append(filename)
            print(f"FAIL {filename}: timed out")
    print(f"{len(EXAMPLES) - len(failures)}/{len(EXAMPLES)} examples passed.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
