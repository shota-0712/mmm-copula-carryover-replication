"""Figure 1 for Marketing Letters manuscript: asymptotic bias ratio B(b) / B_none.

Generates paper/figures/fig1_bias_curve.pdf and paper/figures/fig1_bias_curve.png (300 dpi)
directly from the closed-form expressions in Proposition 1 (paper/sections/02_model_identification.tex)
under Assumption G (log-normal standardized spend), Assumption D, known carryover rate alpha,
linear response, no local level, OLS, and T -> infinity.

Also verifies exact agreement with the Appendix D table in research/manuscript/terui_consult_v05_appendix.md.
Run: OMP_NUM_THREADS=1 .venv/bin/python src/fig1_bias_curve.py
"""
from __future__ import annotations

import os
from pathlib import Path

for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special

# Benchmark parameters (median of empirical brand-channel pairs; Appendix D)
PHI = 0.83
ALPHA = 0.18
TAU2 = 0.87
HERMITE_NMAX = 60

# Appendix D reference values (rounded to 2 decimal places)
APPENDIX_D_TABLE = [
    # (rho, B(0)/B_none, B(phi)/B_none)
    (0.00, -1.32, 0.00),
    (0.10, -1.16, 0.12),
    (0.30, -0.84, 0.36),
    (0.50, -0.53, 0.58),
    (0.70, -0.21, 0.79),
    (0.83,  0.00, 0.91),
    (0.90,  0.11, 0.98),
]


def lognormal_hermite_weights(tau2: float, nmax: int = HERMITE_NMAX) -> tuple[np.ndarray, float]:
    """Hermite variance shares v_k (k=1..nmax) for standardized x = g(Z) = std(exp(s Z))."""
    s2 = optimize.brentq(
        lambda a: a / np.expm1(a) - tau2,
        1e-12,
        60.0,
        xtol=1e-15,
        rtol=1e-15,
    )
    k = np.arange(1, nmax + 1, dtype=float)
    v = np.exp(k * np.log(s2) - special.gammaln(k + 1.0)) / np.expm1(s2)
    return v, float(np.sqrt(s2))


def variance_carryover(alpha: float, phi: float, v: np.ndarray) -> float:
    """V_A = Var(A_t) under Assumption G."""
    k = np.arange(1, len(v) + 1, dtype=float)
    h_k = (1.0 + alpha * (phi ** k)) / (1.0 - alpha * (phi ** k))
    return float(((1.0 - alpha) / (1.0 + alpha)) * np.sum(v * h_k))


def bias_ratio_general(
    b: float,
    rho: np.ndarray | float,
    phi: float,
    alpha: float,
    tau2: float,
    v_a: float,
) -> np.ndarray | float:
    """General closed-form ratio B(b) / B_none from Proposition 1, eq. (eq:Bb)."""
    tau = np.sqrt(tau2)
    ak = tau * (1.0 - alpha) * (1.0 - phi ** 2) / ((1.0 - alpha * rho) * (1.0 - phi * rho))
    ac = tau * (1.0 - alpha) * (1.0 - b * (alpha + phi - alpha * phi ** 2)) / (1.0 - alpha * phi)
    cc = 1.0 + b ** 2 - 2.0 * b * phi
    ck = (1.0 - phi ** 2) * (1.0 - b * rho) / (1.0 - phi * rho)
    b_b = (ak * cc - ac * ck) / (v_a * cc - ac ** 2)
    b_none = ak / v_a
    return b_b / b_none


def bias_ratio_contemporaneous(
    rho: np.ndarray | float, phi: float, alpha: float, tau2: float, v_a: float
) -> np.ndarray | float:
    """Closed-form B(0) / B_none from Proposition 1(a)."""
    q0 = v_a - tau2 * ((1.0 - alpha) / (1.0 - alpha * phi)) ** 2
    return (v_a / q0) * alpha * (rho - phi) / (1.0 - alpha * phi)


def bias_ratio_innovation(
    rho: np.ndarray | float, phi: float, alpha: float, tau2: float, v_a: float
) -> np.ndarray | float:
    """Closed-form B(phi) / B_none from Proposition 1(b)."""
    s2 = 1.0 - tau2 * ((1.0 - alpha) ** 2) * (1.0 - phi ** 2) / v_a
    return rho * (alpha + phi - alpha * phi * rho) / s2


def verify_appendix_d(v_a: float) -> None:
    """Verify closed-form values match both general eq. (eq:Bb) and Appendix D table."""
    print(f"Parameters: phi={PHI}, alpha={ALPHA}, tau^2={TAU2}, V_A={v_a:.6f}")
    print("Verification against Appendix D table:")
    print(f"{'rho':>5s}  {'B(0)/B_none':>12s} {'(App.D)':>8s}  {'B(phi)/B_none':>14s} {'(App.D)':>8s}")
    for rho, exp_b0, exp_bphi in APPENDIX_D_TABLE:
        r0 = float(bias_ratio_contemporaneous(rho, PHI, ALPHA, TAU2, v_a))
        rphi = float(bias_ratio_innovation(rho, PHI, ALPHA, TAU2, v_a))
        r0_gen = float(bias_ratio_general(0.0, rho, PHI, ALPHA, TAU2, v_a))
        rphi_gen = float(bias_ratio_general(PHI, rho, PHI, ALPHA, TAU2, v_a))
        assert abs(r0 - r0_gen) < 1e-13, f"Mismatch general vs (a) at rho={rho}: {r0} vs {r0_gen}"
        assert abs(rphi - rphi_gen) < 1e-13, f"Mismatch general vs (b) at rho={rho}: {rphi} vs {rphi_gen}"
        assert abs(round(r0, 2) - exp_b0) < 1e-9, f"B(0) mismatch at rho={rho}: {r0:.4f} vs {exp_b0}"
        assert abs(round(rphi, 2) - exp_bphi) < 1e-9, f"B(phi) mismatch at rho={rho}: {rphi:.4f} vs {exp_bphi}"
        print(f"{rho:5.2f}  {r0:+12.6f} ({exp_b0:+5.2f})  {rphi:+14.6f} ({exp_bphi:+5.2f})")
    print("All Appendix D table values verified exactly (to 2 decimal places) and match general formula (<1e-13).")


def make_figure(v_a: float, out_dir: Path) -> None:
    """Generate publication-ready Figure 1 in PDF and 300-dpi PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.linewidth": 0.8,
        "hatch.linewidth": 0.55,
    })

    # Curve grid on [0, 0.99] (Assumption D requires |rho| < 1)
    rho_grid = np.linspace(0.0, 0.99, 500)
    y_b0 = bias_ratio_contemporaneous(rho_grid, PHI, ALPHA, TAU2, v_a)
    y_bphi = bias_ratio_innovation(rho_grid, PHI, ALPHA, TAU2, v_a)

    fig, ax = plt.subplots(figsize=(6.4, 4.15))

    # Distinct colors + line styles that also separate cleanly in grayscale
    col_b0 = "#16324F"    # dark navy (darkest in grayscale)
    col_bphi = "#B84A14"  # burnt sienna (mid-tone in grayscale + dashed)

    # Shaded region: rho > phi (no zero-bias b in [0, phi])
    ax.axvspan(
        PHI,
        1.0,
        facecolor="#E4E4E4",
        edgecolor="#A8A8A8",
        alpha=0.70,
        hatch="///",
        linewidth=0.0,
        zorder=1,
    )

    # Reference lines
    ax.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
    ax.axhline(1.0, color="#666666", linewidth=0.85, linestyle=":", zorder=2)
    ax.axvline(PHI, color="#555555", linewidth=0.9, linestyle="-.", zorder=2)

    # Main curves
    line_b0, = ax.plot(
        rho_grid,
        y_b0,
        color=col_b0,
        linewidth=2.1,
        linestyle="-",
        label=r"Contemporaneous ($b = 0$)",
        zorder=4,
    )
    line_bphi, = ax.plot(
        rho_grid,
        y_bphi,
        color=col_bphi,
        linewidth=2.1,
        linestyle=(0, (4.5, 2.2)),
        label=r"Innovation ($b = \phi$)",
        zorder=4,
    )

    # Zero-bias points
    ax.plot(
        PHI,
        0.0,
        marker="o",
        markersize=7.0,
        markerfacecolor=col_b0,
        markeredgecolor="white",
        markeredgewidth=1.1,
        zorder=6,
    )
    ax.plot(
        0.0,
        0.0,
        marker="s",
        markersize=6.6,
        markerfacecolor="white",
        markeredgecolor=col_bphi,
        markeredgewidth=1.8,
        zorder=6,
    )

    # Annotations for zeros
    ax.annotate(
        "Zero bias for $b = \\phi$\n($\\rho = 0$)",
        xy=(0.0, 0.0),
        xytext=(0.13, -0.32),
        fontsize=8.7,
        color="#222222",
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85, shrinkA=2, shrinkB=5),
        zorder=7,
    )
    ax.annotate(
        "Zero bias for $b = 0$\n($\\rho = \\phi = 0.83$)",
        xy=(PHI, 0.0),
        xytext=(0.56, 0.20),
        fontsize=8.7,
        color="#222222",
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85, shrinkA=2, shrinkB=5),
        zorder=7,
    )

    # Annotation for shaded region rho > phi
    ax.annotate(
        "$\\rho > \\phi$:\nno zero-bias $b \\in [0, \\phi]$",
        xy=(0.895, -0.78),
        xytext=(0.68, -1.14),
        fontsize=8.7,
        color="#222222",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#999999", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85, shrinkA=3, shrinkB=3),
        zorder=7,
    )

    # Reference label for y = 1 (uncorrected bias)
    ax.text(
        0.015,
        1.045,
        r"Uncorrected bias ($B / B_{\mathrm{none}} = 1$)",
        fontsize=8.4,
        color="#555555",
        ha="left",
        va="bottom",
    )

    # Subtle cue for over-correction region
    ax.text(
        0.24,
        -1.43,
        r"Over-correction ($B / B_{\mathrm{none}} < 0$)",
        fontsize=8.3,
        color="#555555",
        style="italic",
        ha="left",
        va="bottom",
    )

    # Label for vertical line rho = phi near top
    ax.text(
        PHI - 0.015,
        1.19,
        r"$\rho = \phi$",
        fontsize=8.8,
        color="#333333",
        ha="right",
        va="top",
    )

    # Legend placed cleanly above axes (no overlap with curves). Two rows (2026-12-07): with ncol=3 the right end
    # of the third entry was cut off in the typeset PDF, so the shaded-region entry moves to a second row.
    shade_patch = mpatches.Patch(
        facecolor="#E4E4E4",
        edgecolor="#888888",
        hatch="///",
        linewidth=0.6,
        label=r"$\rho > \phi$: no zero-bias $b \in [0, \phi]$",
    )
    ax.legend(
        handles=[line_b0, line_bphi, shade_patch],
        loc="lower center",
        bbox_to_anchor=(0.49, 1.02),
        ncol=2,
        frameon=False,
        columnspacing=1.1,
        handlelength=2.8,
        handletextpad=0.5,
    )

    # Axes styling
    ax.set_xlim(-0.025, 1.0)
    ax.set_ylim(-1.52, 1.24)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel(r"Confounder persistence, $\rho$")
    ax.set_ylabel(r"Relative asymptotic bias, $B(b) / B_{\mathrm{none}}$")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.8)

    fig.tight_layout()

    pdf_path = out_dir / "fig1_bias_curve.pdf"
    png_path = out_dir / "fig1_bias_curve.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path} and {png_path} (300 dpi)")


def main() -> None:
    v, _ = lognormal_hermite_weights(TAU2, HERMITE_NMAX)
    v_a = variance_carryover(ALPHA, PHI, v)
    verify_appendix_d(v_a)
    make_figure(v_a, Path("paper/figures"))


if __name__ == "__main__":
    main()
