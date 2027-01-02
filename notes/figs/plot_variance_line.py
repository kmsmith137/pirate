#!/usr/bin/env python3
"""Generate notes/figs/variance_line.pdf.

Two examples of step 2 of IntensityVarianceEstimator (a straight line in time, fitted to the noise power of one
channel), with simulated noise. Both have a vbin where V is wanted, at time 0, and good samples on only one side of it.

  Left:  the noise changes at the fastest rate that we expect. The mean power is wrong, the line is right.
  Right: the noise is constant, and the RFI mask has missed a burst far from time 0. The line is pulled
         below zero, and V is given by the lower limit.

The fits are done by the numpy reference of the transform.

Run:  python3 notes/figs/plot_variance_line.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pirate_frb.vibe_coded import ReferenceIntensityVarianceEstimator

_HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(_HERE, "variance_line.pdf")

DT_SAMPLE = 0.98304e-3      # seconds, as in CHIME
MAX_DRIFT = 0.5             # R, per second
NU = 31                     # degrees of freedom of a vbin without masked samples

BLUE, ORANGE, GRAY = "#1f4e8c", "#c44e1f", "#8c8c8c"


def make_estimator():
    # (Only max_drift, max_sigma and dt_sample matter here.)
    return ReferenceIntensityVarianceEstimator(
        nfreq=64, nt_unpadded=4096, nt_postpadding=1024, dt_sample=DT_SAMPLE, nt_lookback=512, max_drift=MAX_DRIFT,
        max_sigma=0.15, min_V_local=0.1, min_V_band=3.0e-4, freq_range=(400.0, 401.5625))


def estimate(est, P, good):
    """Returns (line, limit, mean, V) at the central vbin. The line is returned as a function of z = R*t."""
    H = est.line_halfwidth
    z = (np.arange(2*H+1) - H) * est.dz
    nu = np.where(good, float(NU), 0.0)
    S = nu * P

    gram = np.array([[nu.sum(), nu @ z], [nu @ z, nu @ z**2]])
    (b, a) = np.linalg.solve(gram, [S.sum(), S @ z])
    limit = S.sum() / (nu @ np.exp(np.abs(z)))

    # The same from the reference, which also applies the factor exp(sigma^2).
    tile = lambda x: np.repeat(x[None], est.nfreq, axis=0)
    (line_V, sigma, _, _) = est.line(tile(S), tile(nu))
    V = line_V[0, 0]
    assert np.isclose(V, max(b, limit) * np.exp(sigma[0, 0]**2))
    return (lambda z: b + a*z), limit, S.sum() / nu.sum(), V


def draw(ax, est, N, P, good, title, show_mean, show_limit):
    H = est.line_halfwidth
    t = (np.arange(2*H+1) - H) * 32 * DT_SAMPLE
    (line, limit, mean, V) = estimate(est, P, good)
    tg = t[good]
    side = np.array([tg.min(), tg.max()])

    masked = t[~good]
    ax.axvspan(masked.min() - 0.016, masked.max() + 0.016, color="0.90", lw=0, zorder=0)
    ax.text(masked.mean(), 0.3, "masked", ha="center", va="center", color="0.35", transform=ax.get_xaxis_transform())
    ax.axhline(0.0, color="black", lw=0.6, zorder=1)

    ax.plot(tg, P[good], "o", ms=3.0, color=GRAY, mec="none", zorder=2, label=r"$Q_j/\nu_j$ (data)")
    ax.plot(t, N, color="black", lw=1.1, ls=(0, (1, 1.5)), zorder=3, label=r"true variance $N$")
    if show_mean:
        ax.plot(side, [mean, mean], color=ORANGE, lw=1.4, ls="--", zorder=4, label="mean power")
    ax.plot(side, line(MAX_DRIFT * side), color=BLUE, lw=1.8, zorder=5, label="fitted line")
    if show_limit:
        tt = np.linspace(side[0], side[1], 100)
        ax.plot(tt, limit * np.exp(MAX_DRIFT * np.abs(tt)), color=ORANGE, lw=1.4, ls="-.", zorder=4,
                label=r"lower limit: $F\,e^{R|t-t_i|}$")
    ax.plot([0.0], [V], "D", ms=5.5, color="black", mfc="white", mew=1.3, zorder=7, label=r"$V^{\rm line}$", clip_on=False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"time $t_j - t_i$ (s)")
    ax.set_xlim(-0.83, 0.83)
    ax.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    return (line(0.0), limit, mean, V)


def main(output=OUTPUT):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 10,
                         "axes.linewidth": 0.7, "legend.fontsize": 8.5})
    est = make_estimator()
    H = est.line_halfwidth
    j = np.arange(-H, H+1)
    t = j * 32 * DT_SAMPLE
    rng = np.random.default_rng(3)
    (fig, axes) = plt.subplots(1, 2, figsize=(6.9, 2.9))

    # Left: N falls at the fastest rate, good samples after t_i.
    N = np.exp(-MAX_DRIFT * t)
    P = N * rng.chisquare(NU, len(t)) / NU
    print("left:  line, limit, mean, V =", draw(axes[0], est, N, P, j >= 0, "the noise changes", True, False))
    axes[0].set_ylim(0.0, 1.6)
    axes[0].set_ylabel("variance")

    # Right: N = 1, good samples before t_i, and a burst of RFI that the mask has missed.
    N = np.ones(len(t))
    P = N * rng.chisquare(NU, len(t)) / NU
    burst = (j >= -24) & (j < -20)
    P[burst] *= 9.0
    print("right: line, limit, mean, V =", draw(axes[1], est, N, P, j <= 0, "the mask has missed RFI", False, True))
    axes[1].set_ylim(-2.0, 14.5)
    axes[1].set_yticks([0, 4, 8, 12])
    assert P[j <= 0].max() < 14.5      # all points are visible
    axes[1].annotate("RFI", (t[burst].mean() + 0.03, P[burst].mean()), xytext=(14, 0), textcoords="offset points", va="center",
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="0.35"), color="0.35")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.0, rect=(0.0, 0.14, 1.0, 1.0))

    # One legend for both panels. Each has an entry that the other one doesn't have.
    entries = {}
    for ax in axes:
        entries.update({label: handle for (handle, label) in zip(*ax.get_legend_handles_labels())})
    labels = sorted(entries, key=lambda s: ["Q_j", "true", "fitted", "mean", "lower", "V^"].index(next(
        k for k in ["Q_j", "true", "fitted", "mean", "lower", "V^"] if k in s)))
    fig.legend([entries[s] for s in labels], labels, loc="lower center", frameon=False, ncol=3, handlelength=2.2, columnspacing=2.0)
    fig.savefig(output, bbox_inches="tight")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
