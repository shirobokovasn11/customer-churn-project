
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
MODELS_DIR = BASE_DIR / "src" / "models"
FIGURES_DIR = BASE_DIR / "figures"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SELECTION_REPORTS_DIR = REPORTS_DIR / "model_selection"
SELECTION_REPORTS_DIR.mkdir(parents=True, exist_ok=True)