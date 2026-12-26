#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verification figure for the 2D directional modified-wavenumber recovery.

Sweeps a single 2D harmonic k = m*(2,1) (an oblique, genuinely 2D direction,
d = (2,1)/sqrt(5)) and recovers the directional modified wavenumber of two 2D
finite-difference schemes from the SOLVER OUTPUT alone, comparing against the
analytical stencil symbol:

  * C2 : 2nd-order central   -> dispersive only (Im = 0)
  * U1 : 1st-order upwind    -> dispersive + dissipative (Im < 0)

CPU only. Produces Fig_verif2d.pdf/.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TWO_PI = 2.0 * np.pi


def symbol_1d(freqs, dx, kind):
    a = freqs * dx
    if kind == "central":
        return 1j * np.sin(a) / dx
    if kind == "upwind":
        return (1.0 - np.exp(-1j * a)) / dx
    raise ValueError(kind)


def solve_fourier(N, kx, ky, theta, kind):
    dx = TWO_PI / N
    xs = np.arange(N) * dx
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    ct, st = np.cos(theta), np.sin(theta)
    f = -np.sin(kx * X + ky * Y)
    m = np.fft.fftfreq(N, d=1.0 / N)
    SX, SY = np.meshgrid(symbol_1d(m, dx, kind), symbol_1d(m, dx, kind),
                         indexing="xy")
    Sigma = ct * SX + st * SY
    fhat = np.fft.fft2(f)
    yhat = np.zeros_like(fhat)
    nz = np.abs(Sigma) > 1e-12
    yhat[nz] = fhat[nz] / Sigma[nz]
    return np.real(np.fft.ifft2(yhat)).ravel(), X.ravel(), Y.ravel()


def recover(xg, yg, kx, ky, y):
    c = np.cos(kx * xg + ky * yg)
    s = np.sin(kx * xg + ky * yg)
    A = (y @ c) / (c @ c)
    B = (y @ s) / (s @ s)
    kef = 1.0 / (A - 1j * B)
    return kef


def analytic(kx, ky, dx, theta, kind):
    ct, st = np.cos(theta), np.sin(theta)
    Sig = ct * symbol_1d(np.array([kx]), dx, kind)[0] \
        + st * symbol_1d(np.array([ky]), dx, kind)[0]
    return Sig / 1j


def main():
    N = 128
    dx = TWO_PI / N
    kmax = np.pi / dx                              # per-axis Nyquist = 64
    d = np.array([2.0, 1.0]); d /= np.linalg.norm(d)
    theta = np.arctan2(d[1], d[0])

    ms = np.arange(1, 31)                           # k = m*(2,1), kx=2m up to 60
    data = {}
    for kind in ("central", "upwind"):
        rows = []
        for m in ms:
            kx, ky = 2 * m, 1 * m
            y, xg, yg = solve_fourier(N, kx, ky, theta, kind)
            kef_r = recover(xg, yg, kx, ky, y)
            kef_a = analytic(kx, ky, dx, theta, kind)
            kmag = np.hypot(kx, ky)
            rows.append((kmag / kmax, kef_a / kmax, kef_r / kmax))
        data[kind] = np.array(rows, dtype=object)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    col = {"central": "#1b9e77", "upwind": "#d95f02"}
    lab = {"central": "C2 (central)", "upwind": "U1 (upwind)"}

    # dispersion
    for kind in ("central", "upwind"):
        ks = np.array([r[0] for r in data[kind]], float)
        rea = np.array([r[1].real for r in data[kind]], float)
        rer = np.array([r[2].real for r in data[kind]], float)
        ax[0].plot(ks, rea, "-", color=col[kind], lw=1.6, label=lab[kind] + " (analytic)")
        ax[0].plot(ks, rer, "o", color=col[kind], ms=4, mfc="none")
    kk = np.linspace(0, ks.max(), 50)
    ax[0].plot(kk, kk, "k:", lw=1.0, label="exact")
    ax[0].set_xlabel(r"$k^{*}=|\mathbf{k}|/k_{\max}$")
    ax[0].set_ylabel(r"$\mathfrak{R}[k^{*}_{\mathrm{ef}}]$")
    ax[0].set_title("Dispersion (direction $(2,1)$)")
    ax[0].legend(fontsize=8, frameon=False); ax[0].grid(alpha=.3)

    # dissipation
    for kind in ("central", "upwind"):
        ks = np.array([r[0] for r in data[kind]], float)
        ima = np.array([r[1].imag for r in data[kind]], float)
        imr = np.array([r[2].imag for r in data[kind]], float)
        ax[1].plot(ks, ima, "-", color=col[kind], lw=1.6, label=lab[kind] + " (analytic)")
        ax[1].plot(ks, imr, "o", color=col[kind], ms=4, mfc="none")
    ax[1].axhline(0, color="k", ls=":", lw=1.0)
    ax[1].set_xlabel(r"$k^{*}=|\mathbf{k}|/k_{\max}$")
    ax[1].set_ylabel(r"$\mathfrak{I}[k^{*}_{\mathrm{ef}}]$")
    ax[1].set_title("Dissipation (direction $(2,1)$)")
    ax[1].legend(fontsize=8, frameon=False); ax[1].grid(alpha=.3)

    fig.tight_layout()
    fig.savefig("Fig_verif2d.pdf", bbox_inches="tight")
    fig.savefig("Fig_verif2d.png", dpi=150, bbox_inches="tight")
    print("written Fig_verif2d.pdf/.png")

    # report worst-case recovery error
    worst = 0.0
    for kind in ("central", "upwind"):
        for r in data[kind]:
            worst = max(worst, abs(r[1] - r[2]) * kmax)
    print(f"max |kef_analytic - kef_recovered| over all points: {worst:.2e}")


if __name__ == "__main__":
    main()
