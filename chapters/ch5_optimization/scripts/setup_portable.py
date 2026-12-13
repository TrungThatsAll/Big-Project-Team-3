"""One command setup from project root; no administrator rights or shell activation."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[3]
CHAPTER = ROOT / 'chapters' / 'ch5_optimization'
TESTS = ['chapters/ch5_optimization/tests']
NATIVE_SMOKE = """from cvxopt import matrix, solvers
r=solvers.qp(matrix(1.,(1,1)),matrix(-2.,(1,1)),matrix(1.,(1,1)),matrix(1.,(1,1)),options={'show_progress':False})
if r['status']!='optimal' or abs(float(r['x'][0])-1)>1e-5: raise RuntimeError('native QP failed')
"""


def run(py, *args, env=None):
    env = dict(os.environ if env is None else env, PYTHONDONTWRITEBYTECODE="1", MPMATH_NOGMPY="1", SYMPY_GROUND_TYPES="python")
    return subprocess.run([str(py), *args], cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cvxopt', action='store_true', help='Fail if real CVXOPT cannot run')
    parser.add_argument('--current', action='store_true', help='Use current Python instead of creating a venv')
    parser.add_argument('--no-install', action='store_true', help='Test existing environment without installing')
    parser.add_argument('--team', action='store_true', help='Run isolated team checks after Ch5 acceptance')
    args = parser.parse_args()
    if sys.version_info < (3,10):
        print('Python 3.10+ required; Python 3.11-3.13 recommended (64-bit).', file=sys.stderr)
        return 2
    print(f'Python {sys.version.split()[0]} | {platform.system()} | {platform.machine()}', flush=True)
    if args.current:
        py = Path(sys.executable)
    else:
        # Keep generated environments outside the Git work tree.
        import hashlib
        key = hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
        location = Path.home()/'.team3-venvs'/f'ch5-{key}-{sys.version_info.major}.{sys.version_info.minor}'
        py = location / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not py.is_file():
            if args.no_install:
                print('No existing venv; omit --no-install or use --current.', file=sys.stderr)
                return 2
            try:
                venv.EnvBuilder(with_pip=True).create(location)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f'Cannot create venv: {exc}. Install Python venv support or use an existing environment with --current.',file=sys.stderr)
                return 2
    print(f'Using {py}', flush=True)
    if not args.no_install:
        if run(py,'-m','pip','install','--only-binary=:all:','-r',str(ROOT/'requirements.txt')):
            print('Core dependencies failed; check network, Python version and architecture.',file=sys.stderr)
            return 2
    native = run(py,'-c',NATIVE_SMOKE)==0
    if not native and not args.no_install:
        print('Trying official compatible CVXOPT wheel...',flush=True)
        if run(py,'-m','pip','install','--only-binary=:all:','-r',str(CHAPTER/'requirements-cvxopt.txt'))==0:
            native = run(py,'-c',NATIVE_SMOKE)==0
    if native:
        result = run(py,'-m','chapters.ch5_optimization.scripts.verify_cvxopt')
        if result == 0 and args.team:
            return run(py,'-m','chapters.ch5_optimization.scripts.run_team_checks')
        return result
    if args.require_cvxopt:
        print('CVXOPT ACCEPTANCE NOT PASSED: native backend unavailable. See README for conda-forge option.',file=sys.stderr)
        return 3
    print('CVXOPT native unavailable. Running portable tests; native acceptance remains pending.',flush=True)
    env = dict(os.environ)
    env.pop('CH5_REQUIRE_CVXOPT',None)
    result = run(py,'-m','pytest','-q','-rs',*TESTS,env=env)
    if result == 0:
        print('PORTABLE TESTS PASS; CVXOPT ACCEPTANCE PENDING',flush=True)
        if args.team:
            return run(py,'-m','chapters.ch5_optimization.scripts.run_team_checks')
    return result


if __name__ == '__main__':
    raise SystemExit(main())
