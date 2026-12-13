"""Benchmark Chương 2: Gram–Schmidt/QR và Cholesky tự cài vs NumPy.

Dùng: python benchmark_ch2.py
Ghi results/qr_cholesky_benchmark.csv (và PNG nếu có matplotlib).
"""

import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ch2_cholesky import cholesky  # noqa: E402
from ch2_gram_schmidt import modified_gram_schmidt  # noqa: E402

SIZES = (5, 10, 20, 40)
REPEATS = 3
SEED = 42


def _median_ms(func, repeats: int = REPEATS) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []

    for n in SIZES:
        A_qr = rng.normal(size=(n, n))
        M = rng.normal(size=(n, n))
        A_spd = M @ M.T + n * np.eye(n)
        rows.append(
            {
                "n": n,
                "qr_self_ms": _median_ms(lambda: modified_gram_schmidt(A_qr)),
                "qr_numpy_ms": _median_ms(lambda: np.linalg.qr(A_qr)),
                "chol_self_ms": _median_ms(lambda: cholesky(A_spd)),
                "chol_numpy_ms": _median_ms(lambda: np.linalg.cholesky(A_spd)),
            }
        )

    csv_path = out_dir / "qr_cholesky_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print("Chương 2 – Benchmark QR (Gram–Schmidt) và Cholesky")
    print("=" * 70)
    print(f"seed={SEED}, median của {REPEATS} lần đo, thời gian tính bằng ms\n")
    print(f"{'n':>4} {'QR self':>10} {'QR numpy':>10} {'Chol self':>10} {'Chol numpy':>11}")
    for row in rows:
        print(
            f"{row['n']:>4} {row['qr_self_ms']:>10.3f} {row['qr_numpy_ms']:>10.3f} "
            f"{row['chol_self_ms']:>10.3f} {row['chol_numpy_ms']:>11.3f}"
        )
    print(f"\nCSV: {csv_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib chưa cài → bỏ qua PNG.")
        return

    ns = [row["n"] for row in rows]
    plt.figure(figsize=(7, 4))
    for key, label in (
        ("qr_self_ms", "QR tự cài"),
        ("qr_numpy_ms", "np.linalg.qr"),
        ("chol_self_ms", "Cholesky tự cài"),
        ("chol_numpy_ms", "np.linalg.cholesky"),
    ):
        plt.plot(ns, [row[key] for row in rows], marker="o", label=label)
    plt.yscale("log")
    plt.xlabel("n")
    plt.ylabel("thời gian (ms, log)")
    plt.title("Chương 2 – QR và Cholesky")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "qr_cholesky_benchmark.png", dpi=150)
    print(f"PNG: {out_dir / 'qr_cholesky_benchmark.png'}")


if __name__ == "__main__":
    main()
