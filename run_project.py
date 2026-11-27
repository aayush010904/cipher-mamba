"""Run the notebook's extracted source cells in their original shared namespace."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "ciphermamba"
os.chdir(ROOT)
SECTIONS = [
    "00_configuration.py",
    "01_environment.py",
    "02_data_and_metrics.py",
    "03_models.py",
    "04_training.py",
    "05_evaluation_and_run.py",
    "06_analysis_and_export.py",
]

namespace = {"__name__": "__main__", "__file__": str(ROOT / "notebook" / "ciphermamba_research.ipynb")}
for section in SECTIONS:
    path = SOURCE / section
    print(f"\n===== {section} =====", flush=True)
    exec(compile(path.read_text(), str(path), "exec"), namespace)
