"""Chạy toàn bộ demo Chương 6 và in output tuần tự.

Dùng: python run_examples_ch6.py > results_ch6/examples_output.txt
"""

import subprocess
import sys
from pathlib import Path

FILES = (
    "ch6_confidence_interval.py",
    "ch6_mle_map.py",
    "ch6_poisson_mle.py",
    "ch6_bernoulli_map.py",
)


def main() -> None:
    here = Path(__file__).resolve().parent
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
