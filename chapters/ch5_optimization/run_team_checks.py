"""Run independent team suites without rewriting other chapters' imports."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    """Run each group in a fresh process; any failing group returns nonzero."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPMATH_NOGMPY='1',
               SYMPY_GROUND_TYPES='python')
    groups = [
        ('Core Ch1/2/3/5/6', ROOT, ['--import-mode=importlib', '--ignore=chapters/ch4_probability', '--ignore=flow/pivot', '--ignore=chapters/ch6_estimation/test_ch5.py']),
        ('Ch4 (own mathml)', ROOT/'chapters/ch4_probability', []),
        ('Ch6 legacy Ch5 copy (own mathml; historical contract)', ROOT/'chapters/ch6_estimation', ['test_ch5.py']),
    ]
    if (ROOT/'flow/pivot/tests/test_pilot.py').is_file():
        groups.insert(2, ('Pilot (own src)', ROOT/'flow/pivot', []))
    else:
        print('Pilot removed upstream; not tested.', flush=True)
    failed = False
    for name, cwd, args in groups:
        print(f'\n=== {name} ===', flush=True)
        code = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-rs', *args], cwd=cwd, env=env).returncode
        failed |= code != 0
    print('TEAM ISOLATED CHECKS FAILED' if failed else 'TEAM ISOLATED CHECKS COMPLETE; review skips and duplicate legacy contract', flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
