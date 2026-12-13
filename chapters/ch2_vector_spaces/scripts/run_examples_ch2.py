"""Chạy toàn bộ demo Chương 2 và in output tuần tự.

Dùng: python chapters/ch2_vector_spaces/scripts/run_examples_ch2.py > chapters/ch2_vector_spaces/results/examples_output.txt
"""

import subprocess
import sys
from pathlib import Path

FILES = (
    "ch2_polynomial_derivative.py",
    "ch2_pca.py",
    "ch2_gram_schmidt.py",
    "ch2_cholesky.py",
)


def main() -> None:
    here = Path(__file__).resolve().parents[1] / "src"
    for name in FILES:
        print("#" * 70)
        print(f"# {name}")
        print("#" * 70)
        result = subprocess.run(
            [sys.executable, str(here / name)],
            capture_output=True,
            text=True,
        )
        print(result.stdout, end="")
        if result.returncode != 0:
            print(result.stderr, file=sys.stderr, end="")
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
