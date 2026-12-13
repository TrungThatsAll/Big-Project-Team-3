"""Strict Ch5 acceptance: run from repo root; no backend substitution."""
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    """Import native backend and run all Ch5 tests; return nonzero on failure."""
    try:
        from cvxopt import matrix, solvers
    except (ImportError, OSError) as exc:
        print(f"CVXOPT ACCEPTANCE PENDING: {exc}", file=sys.stderr)
        return 3
    result = solvers.qp(matrix(1.0, (1, 1)), matrix(-2.0, (1, 1)),
                        matrix(1.0, (1, 1)), matrix(1.0, (1, 1)),
                        options={'show_progress': False})
    if result['status'] != 'optimal' or abs(float(result['x'][0])-1) > 1e-5:
        raise RuntimeError('CVXOPT native smoke test failed')
    print(f'Python {sys.version.split()[0]}; CVXOPT {version("cvxopt")}; native QP smoke PASS', flush=True)
    env = dict(os.environ, CH5_REQUIRE_CVXOPT='1', PYTHONDONTWRITEBYTECODE='1', MPMATH_NOGMPY='1', SYMPY_GROUND_TYPES='python')
    code = subprocess.call([sys.executable, '-m', 'pytest', '-q', '-rs',
                            'chapters/ch5_optimization/tests'], cwd=ROOT, env=env)
    if code == 0:
        print('CVXOPT ACCEPTANCE PASS', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
