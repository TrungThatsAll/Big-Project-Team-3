"""Thực nghiệm Chương 6: độ phủ CI Wald cho Poisson theo n và M.

Dùng: python experiment_ch6.py
Ghi results/poisson_coverage.csv (và PNG nếu có matplotlib).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ch6_poisson_mle import poisson_wald_ci  # noqa: E402

TRUE_LAMBDA = 4.0
N_VALUES = (10, 30, 100)
M = 1000
CONFIDENCE = 0.95
SEED = 2026


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []

    for n in N_VALUES:
        samples = rng.poisson(TRUE_LAMBDA, size=(M, n)).astype(float)
        covered = 0
        lam_hats = []
        for sample in samples:
            lam_hat = float(np.sum(sample) / n)
            lam_hats.append(lam_hat)
            if lam_hat <= 0.0:
                continue
            lower, upper = poisson_wald_ci(sample, confidence=CONFIDENCE)
            if lower <= TRUE_LAMBDA <= upper:
                covered += 1
        rows.append(
            {
                "n": n,
                "M": M,
                "lambda": TRUE_LAMBDA,
                "confidence": CONFIDENCE,
                "coverage": covered / M,
                "mean_lambda_hat": float(np.mean(lam_hats)),
            }
        )

    csv_path = out_dir / "poisson_coverage.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print("Chương 6 – Độ phủ CI Wald cho Poisson")
    print("=" * 70)
    print(f"λ={TRUE_LAMBDA}, M={M}, confidence={CONFIDENCE}, seed={SEED}\n")
    print(f"{'n':>4} {'coverage':>10} {'mean λ̂':>10}")
    for row in rows:
        print(f"{row['n']:>4} {row['coverage']:>10.4f} {row['mean_lambda_hat']:>10.4f}")
    print(f"\nCSV: {csv_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib chưa cài → bỏ qua PNG.")
        return

    ns = [row["n"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(ns, [row["coverage"] for row in rows], marker="o", label="độ phủ thực nghiệm")
    plt.axhline(CONFIDENCE, color="tab:red", linestyle="--", label="mức danh nghĩa 0.95")
    plt.ylim(0.85, 1.0)
    plt.xscale("log")
    plt.xlabel("n")
    plt.ylabel("độ phủ")
    plt.title("Chương 6 – Độ phủ CI Wald cho Poisson")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "poisson_coverage.png", dpi=150)
    print(f"PNG: {out_dir / 'poisson_coverage.png'}")


if __name__ == "__main__":
    main()
