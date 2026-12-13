"""Cho phép test chương độc lập và khi chạy từ repo chung."""
from pathlib import Path
import sys

SRC = str(Path(__file__).resolve().parents[1] / 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Chương 6 dùng lại rref_and_pivots của Chương 2.
CH2_SRC = str(Path(__file__).resolve().parents[2] / 'ch2_vector_spaces' / 'src')
if CH2_SRC not in sys.path:
    sys.path.insert(0, CH2_SRC)
