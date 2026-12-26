#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analisis_2d.py : reads the per-configuration JSON written by block_steady_2d.py
(steady2d_<cfg>.json), aggregates the directional modified-wavenumber curves
over the five random seeds, and produces

  out2d/Fig_2d_architecture.pdf   dispersion / dissipation / residual, arch
  out2d/Fig_2d_activation.pdf     ...                                 activation
  out2d/Fig_2d_fourier.pdf        ...                                 Fourier
  out2d/bands2d_table.tex         Table of certified bands (mean +/- sd)

Run from the folder holding steady2d_*.json:
    python analisis_2d.py
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO_THR = 0.05
LOSS_TRAINED = 1e-3      # median final loss below which a config "trained" at a k*
K_MAX = 64
KSTAR_MAX_PLOT = 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out2d"); os.makedirs(OUT, exist_ok=True)

GROUPS = {
    "architecture": ["2x64", "2x128", "4x64"],
    "activation":   ["act_tanh", "act_sin", "act_tg"],
    "fourier":      ["F2", "F4", "F6"],
}
DISP = {"2x64": r"$2\times64$", "2x128": r"$2\times128$", "4x64": r"$4\times64$",
        "act_tanh": "tanh", "act_sin": "sin", "act_tg": "tanh+Gauss",
        "F2": r"$F{=}2$", "F4": r"$F{=}4$", "F6": r"$F{=}6$"}
COLORS = ["#1f77b4", "#d62728", "#2ca02c"]
LSTYLE = ["-", "--", "-."]


def load(cfg):
    fn = os.path.join(HERE, f"steady2d_{cfg}.json")
    if not os.path.exists(fn):
        return None
    with open(fn) as f:
        return json.load(f)


def by_seed(entries):
    d = {}
    for e in entries:
        d.setdefault(int(e["seed"]), []).append(e)
    for s in d:
        d[s].sort(key=lambda e: e["k_star"])
    return d


def contiguous_band(seq):
    band = 0.0
    for kstar, valid in seq:
        if valid:
            band = kstar
        else:
            break
    return band


def per_seed_bands(entries):
    out = {}
    for s, es in by_seed(entries).items():
        out[s] = contiguous_band([(e["k_star"], bool(e["valid"])) for e in es])
    return out


def trained_stats(entries, field):
    """Mean/sd of `field` per k*, over only the seeds that solved the PDE there
    (final_loss < LOSS_TRAINED). nan where no seed trained."""
    d = by_seed(entries)
    ks = sorted({round(e["k_star"], 10) for e in entries})
    mean, sd = [], []
    for k in ks:
        vs = [e[field] for s in d for e in d[s]
              if round(e["k_star"], 10) == k and e["final_loss"] < LOSS_TRAINED]
        if vs:
            a = np.array(vs, float); mean.append(a.mean()); sd.append(a.std())
        else:
            mean.append(np.nan); sd.append(np.nan)
    return np.array(ks), np.array(mean), np.array(sd)


def aggregate(entries, field):
    d = by_seed(entries)
    ks = sorted({round(e["k_star"], 10) for e in entries})
    mean, sd, med = [], [], []
    for k in ks:
        vs = [e[field] for s in d for e in d[s] if round(e["k_star"], 10) == k]
        vs = np.array(vs, float)
        mean.append(vs.mean()); sd.append(vs.std()); med.append(np.median(vs))
    return np.array(ks), np.array(mean), np.array(sd), np.array(med)


def summarize(cfg):
    e = load(cfg)
    if e is None:
        return None
    vals = np.array(list(per_seed_bands(e).values()))
    return dict(mean=float(vals.mean()), std=float(vals.std()),
                n=len(vals))


def spectral_figure(group, fname):
    cfgs = GROUPS[group]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [("Re_kef_star", "Dispersion", r"$\mathfrak{R}[k^{*}_{\mathrm{ef}}]$"),
              ("Im_kef_star", "Dissipation", r"$\mathfrak{I}[k^{*}_{\mathrm{ef}}]$"),
              ("rho", "Projection residual", r"$\rho$")]
    for j, (field, title, ylab) in enumerate(panels):
        for i, cfg in enumerate(cfgs):
            e = load(cfg)
            if e is None:
                continue
            if field == "rho":
                ks, _, _, med = aggregate(e, field)
                inr = ks <= KSTAR_MAX_PLOT + 1e-9
                ax[j].plot(ks[inr], med[inr], LSTYLE[i], color=COLORS[i], lw=1.8,
                           label=DISP[cfg])
            else:
                # Re/Im averaged only over seeds that solved the PDE at each k*
                # (collapsed trainings dropped), so divergent seeds can't pollute it
                ks, mean, sd = trained_stats(e, field)
                inr = ks <= KSTAR_MAX_PLOT + 1e-9
                show = inr & ~np.isnan(mean)
                c = np.where(show, mean, np.nan)
                ax[j].plot(ks[inr], c[inr], LSTYLE[i], color=COLORS[i], lw=1.8,
                           marker="o", ms=3.5, label=DISP[cfg])
                lo = np.where(show, mean - sd, np.nan)
                hi = np.where(show, mean + sd, np.nan)
                ax[j].fill_between(ks[inr], lo[inr], hi[inr], where=show[inr],
                                   color=COLORS[i], alpha=0.18)
        ax[j].set_xlabel(r"$k^{*}=|\mathbf{k}|/k_{\max}$"); ax[j].set_ylabel(ylab)
        ax[j].set_title(title); ax[j].grid(alpha=.3); ax[j].set_xlim(0, KSTAR_MAX_PLOT)
        if field == "Re_kef_star":
            kk = np.linspace(0, KSTAR_MAX_PLOT, 50)
            ax[j].plot(kk, kk, "k:", lw=1.0, alpha=.7); ax[j].set_ylim(0, KSTAR_MAX_PLOT)
        if field == "rho":
            ax[j].set_yscale("log")
            ax[j].axhline(RHO_THR, color="k", ls="--", lw=1.0)
        if j == 0:
            ax[j].legend(fontsize=9, frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, fname + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)


def build_table():
    order = [("Architecture", ["2x64", "2x128", "4x64"]),
             ("Activation", ["act_tanh", "act_sin", "act_tg"]),
             ("Fourier", ["F2", "F4", "F6"])]
    lines = [r"\begin{tabular}{@{}llc@{}}", r"\toprule",
             r"Study & Configuration & $k^{*}_{\mathrm{ef}}$ band (2D) \\", r"\midrule"]
    for study, cfgs in order:
        for n, c in enumerate(cfgs):
            s = summarize(c)
            cell = "--" if s is None else f"${s['mean']:.2f} \\pm {s['std']:.2f}$"
            lines.append(f"{study if n == 0 else ''} & {DISP[c]} & {cell} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "bands2d_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("written bands2d_table.tex")


def main():
    for g in GROUPS:
        spectral_figure(g, f"Fig_2d_{g}")
    build_table()
    print("done ->", OUT)


if __name__ == "__main__":
    main()
