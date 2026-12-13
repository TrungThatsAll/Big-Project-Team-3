import sys
from pathlib import Path

CH4_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CH4_DIR / "src"

for path in (str(SRC_DIR), str(CH4_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

ROOT = str(CH4_DIR.parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
