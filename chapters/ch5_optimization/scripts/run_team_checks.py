"""Run all tests in one process from the repository root (no exclusions)."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    """Return pytest's actual exit code; inspect summary for any skipped tests."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPMATH_NOGMPY='1',
               SYMPY_GROUND_TYPES='python')
    return subprocess.call([sys.executable, '-m', 'pytest', '-q', '-ra'],
                           cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
