"""Repeatable timing and numerical experiment for the Chapter 1 report."""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src import ch1

OUT = Path(__file__).resolve().parent / 'results'


def main() -> None:
    """Write timing/conditioning CSV and figures; no high-level solver in use."""
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for n in range(2, 9):
        a = rng.integers(-5, 6, size=(n, n)).astype(float)
        a += (5*n+1) * np.eye(n)  # strictly diagonally dominant
        times = []
        values = []
        for fn in (ch1.determinant_laplace, ch1.determinant_gauss):
            samples = []
            for _ in range(3):
                start = perf_counter()
                value = fn(a)
                samples.append(perf_counter() - start)
            values.append(value)
            times.append(median(samples))
        assert np.isclose(values[0], values[1], atol=1e-8, rtol=1e-6)
        rows.append((n, *times, times[0]/times[1], *values))
    with (OUT/'determinant_benchmark.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['n','laplace_seconds','gauss_seconds','speedup','det_laplace','det_gauss'])
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')
    ax.semilogy([r[0] for r in rows], [r[1]*1000 for r in rows], 'o-', label='Laplace')
    ax.semilogy([r[0] for r in rows], [r[2]*1000 for r in rows], 's-', label='Gauss (pivoting)')
    ax.set(xlabel='Matrix order n', ylabel='Median time (ms, log scale)', title='Determinant algorithms: 3 runs per matrix')
    ax.set_xticks([r[0] for r in rows]); ax.grid(True, alpha=.25); ax.legend()
    fig.savefig(OUT/'determinant_benchmark.png', dpi=180); plt.close(fig)
    conditioning = []
    for eps in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
        a = np.array([[1., 1.], [1., 1.+eps]])
        delta = a[1,1]-1.  # use actual representable input
        # SPD matrix: lambda+ = (trace + sqrt(delta^2+4))/2,
        # lambda- = det/lambda+; exact 2-norm condition number formula.
        lam = (2+delta+np.sqrt(delta*delta+4))/2
        cond = lam*lam/delta
        ref = np.array([[1+delta,-1.],[-1.,1.]])/delta
        for name, fn in [('Gauss-Jordan',ch1.inverse_gauss_jordan), ('Adjugate',ch1.inverse_adjugate)]:
            try:
                inv = fn(a)
                err = np.max(np.abs(inv-ref))/np.max(np.abs(ref))
                residual = np.max(np.abs(ch1.multiply(a,inv)-np.eye(2)))
                conditioning.append((eps, cond, name, float(err), float(residual), 'ok'))
            except ValueError:
                conditioning.append((eps, cond, name, '', '', 'numerically singular'))
    with (OUT/'conditioning.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['epsilon','condition_2','method','relative_max_error','residual_max','status']); writer.writerows(conditioning)
    fig, ax = plt.subplots(figsize=(7.5,4.5), layout='constrained')
    for name in ('Gauss-Jordan','Adjugate'):
        data = [r for r in conditioning if r[2]==name and r[5]=='ok']
        ax.loglog([r[1] for r in data], [max(r[3],np.finfo(float).eps) for r in data], 'o-', label=name)
    ax.axhline(1e-6, linestyle='--', color='gray', label='rtol = 1e-6')
    ax.set(xlabel='2-norm condition number', ylabel='Relative max-entry error (floor: machine epsilon)', title='Inverse sensitivity near singularity')
    ax.grid(True, alpha=.25); ax.legend(); fig.savefig(OUT/'conditioning.png', dpi=180); plt.close(fig)
    for row in rows: print(row[:4])
    for row in conditioning: print(row)


if __name__ == '__main__':
    main()
