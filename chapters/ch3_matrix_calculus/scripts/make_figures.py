"""Tạo hình cho Bài 3 (sai số theo delta) và Bài 5 (sai số Taylor). Chạy: python scripts/make_figures.py"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ch3calc import convergence_order, error_vs_delta, taylor1, taylor2          # noqa: E402
from ch3calc.examples import f5, grad_f5, hess_f5                                # noqa: E402

OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)

# ---- Bài 3: sai số theo delta ----
F = lambda x: float(np.sum(np.exp(x) * np.sin(x)))
G = lambda x: np.exp(x) * (np.sin(x) + np.cos(x))
X = np.random.default_rng(1).normal(size=3)
deltas = 10.0 ** np.arange(-12, 0, 0.5)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for method, label in (("forward", "Sai phân tiến"), ("central", "Sai phân trung tâm")):
    e = error_vs_delta(F, G, X, deltas, method)
    ax.loglog(deltas, e, "o-", ms=3, label=f"{label} (tốt nhất δ≈{deltas[np.argmin(e)]:.0e})")
    print(method, "best delta %.1e" % deltas[np.argmin(e)], "min err %.1e" % e.min())
ax.set_xlabel("δ"); ax.set_ylabel("sai số tương đối"); ax.grid(True, which="both", alpha=.3)
ax.set_title("Bài 3: sai số đạo hàm số theo δ, f(x)=Σ eˣ sin x"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "bai3_error_vs_delta.png", dpi=130); plt.close(fig)

# ---- Bài 5: sai số Taylor ----
d = np.array([0.6, 0.8]); c = np.zeros(2)
t1, t2 = taylor1(f5, grad_f5, c), taylor2(f5, grad_f5, hess_f5, c)
radii = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])
e1 = np.array([abs(f5(r * d) - t1(r * d)) for r in radii]); e2 = np.array([abs(f5(r * d) - t2(r * d)) for r in radii])
s1, s2 = convergence_order(radii, e1), convergence_order(radii, e2)
print("slopes T1 %.3f T2 %.3f" % (s1, s2))
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(radii, e1, "o-", label=f"Taylor bậc 1 (độ dốc ≈ {s1:.2f})")
ax.loglog(radii, e2, "s-", label=f"Taylor bậc 2 (độ dốc ≈ {s2:.2f})")
ax.set_xlabel("r = khoảng cách tới tâm (0,0)"); ax.set_ylabel("|f − T|"); ax.grid(True, which="both", alpha=.3)
ax.set_title("Bài 5: sai số Taylor của eˣ cos y"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "bai5_taylor_error.png", dpi=130); plt.close(fig)
