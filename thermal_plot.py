#!/usr/bin/env python3
"""Plot code population and retained QFI for the thermal-reservoir model.

Uses the dimensionless penalty x = 2*beta*kappa and the rate choice in
Fig. thermal-penalty's caption:
    u*t = 1/(exp(x) - 1),  d*t = 1 + u*t.
No input CSV is necessary. A thermal.csv with columns x,p,q2_over_p,q2
is also saved, so the data can be reused.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV_FILE = HERE / "thermal.csv"
PDF_FILE = HERE / "Thermal.pdf"
PNG_FILE = HERE / "Thermal.png"

# The rates diverge as x -> 0, so plot strictly positive gaps.
x = np.linspace(0.20, 7.0, 650)
u_t = 1.0 / np.expm1(x)  # u_kappa * t
d_t = 1.0 + u_t            # d_kappa * t
r_t = u_t + d_t

# Analytic solution of the master equation.
p = (d_t + u_t * np.exp(-r_t)) / r_t
q = np.exp(-u_t)
q2 = q**2
retained = q2 / p        # F_Q(t;kappa) / (4*t**2)

# Internal consistency: q <= p, and q^2 <= q^2/p <= p <= 1.
assert np.all(q <= p + 1e-12)
assert np.all(q2 <= retained + 1e-12)
assert np.all(retained <= p + 1e-12)
assert np.all(p <= 1.0 + 1e-12)

np.savetxt(
    CSV_FILE,
    np.column_stack((x, p, retained, q2)),
    delimiter=",",
    header="x,p,q2_over_p,q2",
    comments="",
    fmt="%.12g",
)

# Match the style supplied for the other manuscript figures.
with plt.rc_context({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.4,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.labelsize": 9,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.6,
}):
    fig, ax = plt.subplots(figsize=(3.45, 2.1))

    ax.plot(x, p, "--", color="#ba4917", lw=1.45,
            label=r"Code population $p$")
    ax.plot(x, retained, color="#1a638f", lw=1.7,
            label=r"Retained QFI $q^2/p$")
    ax.plot(x, q2, color="#207762", lw=1.45,
            ls=(0, (1.1, 1.2)), label=r"Lower bound $q^2$")

    ax.fill_between(x, retained, p, fc="#f7e5d8", alpha=0.66)

    ax.set(xlim=(x.min(), x.max()), ylim=(0, 1.045),
           yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r"Penalty gap in thermal units $2\beta\kappa$")
    ax.set_ylabel("Fraction", labelpad=1)
    ax.grid(axis="y", lw=0.4, color="#d6dbdf", zorder=0)
    ax.legend(frameon=False, loc="lower right",
              handlelength=2.5, borderpad=0.06)

    fig.savefig(PDF_FILE, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(PNG_FILE, dpi=350, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

print(f"Saved: {PDF_FILE}")
print(f"Saved: {PNG_FILE}")
print(f"Saved: {CSV_FILE}")
print(f"At x={x[0]:.2f}: p={p[0]:.5f}, q2/p={retained[0]:.5f}, q2={q2[0]:.5f}")
print(f"At x={x[-1]:.2f}: p={p[-1]:.5f}, q2/p={retained[-1]:.5f}, q2={q2[-1]:.5f}")
