"""
analisis_multifreq.py  -  aggregate + figure for the multi-frequency study.

Reads multifreq_results.json produced by block_multifreq.py and writes:
  out_mf/Fig_multifreq.pdf / .png     two-panel figure
  out_mf/multifreq_table.tex          LaTeX table (leakage per config/packet)

Panel (a): mode-to-mode leakage L = E_off/E_on per configuration, for the
           sparse and dense packets (bars, mean over seeds; whiskers = sd).
Panel (b): leakage spectrum (amplitude vs wavenumber) for the dense packet,
           a plain-MLP baseline vs the Fourier winner: present modes are filled,
           spurious (leaked) energy at absent wavenumbers is highlighted.

Usage:  python -I analisis_multifreq.py [multifreq_results.json]
"""
import json, os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_MAX = 64.0
ORDER = ["2x64","2x128","4x64","act_tanh","act_sin","act_tg","F2","F4","F6"]
LABEL = {"2x64":r"$2\times64$","2x128":r"$2\times128$","4x64":r"$4\times64$",
         "act_tanh":"tanh","act_sin":"sin","act_tg":"tanh+Gauss",
         "F2":r"$F{=}2$","F4":r"$F{=}4$","F6":r"$F{=}6$"}
PK_ORDER = ["sparse","dense"]
BASE_PANELB = "4x64"       # plain-MLP baseline for the spectrum panel
WIN_PANELB  = "F4"         # Fourier winner for the spectrum panel

def spectrum(y):
    y = np.asarray(y, float); N = len(y); amp = np.zeros(N//2 + 1)
    x = np.arange(N) * (2*np.pi/N)
    for m in range(1, N//2 + 1):
        a = 2.0*np.dot(np.cos(m*x), y)/N
        b = 2.0*np.dot(np.sin(m*x), y)/N
        amp[m] = math.hypot(a, b)
    return amp

def load(path):
    with open(path) as f: runs = json.load(f)
    by = {}                         # (packet,config) -> list of runs
    for r in runs: by.setdefault((r["packet"], r["config"]), []).append(r)
    return runs, by

def agg(by):
    out = {}
    for (pk, cfg), rs in by.items():
        leak = np.array([r["leakage"] for r in rs])
        nmodes = len(rs[0]["modes"])
        # per-mode certified fraction over seeds
        cert = np.zeros(nmodes)
        for r in rs:
            for i, p in enumerate(r["per_mode"]): cert[i] += p["valid"]
        cert = cert/len(rs)
        out[(pk, cfg)] = dict(modes=rs[0]["modes"], leak_mean=float(leak.mean()),
                              leak_sd=float(leak.std()), cert=cert,
                              n_cert=int((cert>=0.5).sum()))
    return out

def figure(runs, by, A, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(ORDER)); w = 0.38
    cols = {"sparse": "#9ecae1", "dense": "#c44"}
    for i, pk in enumerate(PK_ORDER):
        m = [A[(pk, c)]["leak_mean"] for c in ORDER]
        s = [A[(pk, c)]["leak_sd"]  for c in ORDER]
        a.bar(x + (i-0.5)*w, m, w, yerr=s, capsize=2, label=pk,
              color=cols[pk], edgecolor="k", linewidth=.5)
    a.set_yscale("log"); a.set_xticks(x)
    a.set_xticklabels([LABEL[c] for c in ORDER], rotation=40, ha="right")
    a.set_ylabel(r"leakage  $L=E_{\mathrm{off}}/E_{\mathrm{on}}$")
    a.set_title("(a)  spurious cross-mode energy per configuration",
                fontsize=10, loc="left")
    a.legend(title="packet", fontsize=8)

    # panel (b): leakage spectrum, dense packet, baseline vs winner
    S = set(PACKETS_dense(by)); THR = 1e-5
    for k in sorted(S):
        b.axvline(k, color="#888", ls=":", lw=.8, zorder=0)
    for cfg, c, mk in [(BASE_PANELB, "#c44", "o"), (WIN_PANELB, "#4c78a8", "s")]:
        rs = by[("dense", cfg)]
        amp = np.mean([spectrum(r["y"]) for r in rs], axis=0)
        ms = np.arange(len(amp))
        on  = np.array([m in S for m in ms])
        vis = amp > THR
        # leaked (off-support) energy: markers only
        io = vis & ~on
        b.plot(ms[io], amp[io], ls="none", marker=mk, ms=4, color=c,
               alpha=.9, label=f"{LABEL[cfg]} (leak)")
        # forced modes: large ringed markers
        ip = vis & on
        b.plot(ms[ip], amp[ip], ls="none", marker=mk, ms=9, mfc="none",
               mec=c, mew=1.6)
    b.set_yscale("log"); b.set_xlim(0, 34); b.set_ylim(THR, None)
    b.set_xlabel("wavenumber  $k$"); b.set_ylabel("recovered amplitude")
    b.set_title("(b)  dense packet: energy leaks off-support",
                fontsize=10, loc="left")
    b.text(0.02, 0.96, "rings = forced modes; dots = leakage",
           transform=b.transAxes, fontsize=8, va="top", color="#555")
    b.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path+".pdf", bbox_inches="tight")
    fig.savefig(path+".png", dpi=130, bbox_inches="tight")
    print("written:", path+".pdf /.png")

def PACKETS_dense(by):
    for (pk, cfg), rs in by.items():
        if pk == "dense": return rs[0]["modes"]
    return []

def table(A, path):
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Configuration & $L$ (sparse) & $L$ (dense) & modes certified (dense) \\",
         r"\midrule"]
    def sci(v):
        m, e = f"{v:.1e}".split("e"); return fr"${m}\times10^{{{int(e)}}}$"
    for c in ORDER:
        sp, dn = A[("sparse", c)], A[("dense", c)]
        L.append(fr"{LABEL[c]} & {sci(sp['leak_mean'])} & {sci(dn['leak_mean'])} & "
                 fr"{dn['n_cert']}/{len(dn['modes'])} \\")
    L += [r"\botrule", r"\end{tabular}"]
    with open(path, "w") as f: f.write("\n".join(L)+"\n")
    print("written:", path)

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "multifreq_results.json"
    os.makedirs("out_mf", exist_ok=True)
    runs, by = load(src); A = agg(by)
    print(f"{'packet':8}{'config':10}{'leakage(mean±sd)':>20}{'modes cert':>12}")
    for pk in PK_ORDER:
        for c in ORDER:
            r = A[(pk, c)]
            print(f"{pk:8}{c:10}{r['leak_mean']:12.2e}±{r['leak_sd']:.1e}"
                  f"{r['n_cert']:>6}/{len(r['modes'])}")
    figure(runs, by, A, "out_mf/Fig_multifreq")
    table(A, "out_mf/multifreq_table.tex")
