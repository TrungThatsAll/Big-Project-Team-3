"""Cho phép test chương độc lập và khi chạy từ repo chung."""
from pathlib import Path
import sys

SRC = str(Path(__file__).resolve().parents[1] / 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)
