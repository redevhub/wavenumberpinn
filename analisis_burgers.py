"""
analisis_burgers.py  -  diagnostic + figure for the nonlinear Burgers study.

Reads burgers_results.json (from block_burgers.py) and, per run, compares the
recovered field harmonic by harmonic against a spectral Newton reference
(ref_burgers.reference_spectrum). Reports the certified cascade depth
  D = largest M such that harmonics k,2k,...,Mk all satisfy rho_m < RHO,
where rho_m = |c_m^PINN - c_m^ref| / |c_m^ref|, over the physically present
cascade (reference harmonics above FLOOR*|c_1^ref|).

Writes out_bg/Fig_burgers.pdf/.png and out_bg/burgers_table.tex.
Usage:  python -I analisis_burgers.py [burgers_results.json]
"""
import json, os, sys, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find ref_burgers under -I
import ref_burgers as RB

RHO   = 0.05
FLOOR = 1e-3          # a harmonic "exists" if |c_m^ref| > FLOOR*|c_1^ref|
ORDER = ["2x64","2x128","4x64","act_tanh","act_sin","act_tg","F2","F4","F6"]
LABEL = {"2x64":r"$2\times64$","2x128":r"$2\times128$","4x64":r"$4\times64$",
         "act_tanh":"tanh","act_sin":"sin","act_tg":"tanh+Gauss",
         "F2":r"$F{=}2$","F4":r"$F{=}4$","F6":r"$F{=}6$"}

def coeff(y, kk):
    N = len(y); x = np.arange(N)*(2*np.pi/N)
    return complex(2*np.dot(np.cos(kk*x), y)/N, 2*np.dot(np.sin(kk*x), y)/N)

def ref_cache(nus, k):
    cache = {}
    for nu in nus:
        sp, u, x, res = RB.reference_spectrum(nu, k=k, mmax=16)
        c1 = abs(sp[1]); present = [m for m in sorted(sp) if abs(sp[m]) > FLOOR*c1]
        cache[nu] = dict(sp=sp, present=present, avail=max(present), u=u, res=res)
    return cache

def cascade_depth(y, k, ref):
    sp = ref["sp"]; D = 0
    for m in ref["present"]:
        cP = coeff(y, m*k); cR = sp[m]
        rho = abs(cP - cR)/abs(cR)
        if rho < RHO and m == D+1: D = m
        else: break
    return D

def load(path):
    with open(path) as f: runs = json.load(f)
    nus = sorted({r["nu"] for r in runs}); k = runs[0]["k"]
    return runs, nus, k

def analyse(runs, cache, k):
    by = {}
    for r in runs:
        D = cascade_depth(np.asarray(r["y"], float), k, cache[r["nu"]])
        by.setdefault((r["nu"], r["config"]), []).append(D)
    A = {}
    for key, Ds in by.items():
        Ds = np.array(Ds, float)
        A[key] = dict(D_mean=float(Ds.mean()), D_sd=float(Ds.std()))
    return A

def figure(runs, cache, A, nus, k, path, cfgs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(cfgs)); w = 0.26
    cols = ["#9ecae1", "#4c78a8", "#08306b"]
    for i, nu in enumerate(nus):
        m = [A[(nu, c)]["D_mean"] for c in cfgs]
        s = [A[(nu, c)]["D_sd"] for c in cfgs]
        a.bar(x+(i-1)*w, m, w, yerr=s, capsize=2, color=cols[i % 3],
              edgecolor="k", linewidth=.5, label=fr"$\nu={nu}$")
        a.axhline(cache[nu]["avail"], color=cols[i % 3], ls="--", lw=1)
    a.set_xticks(x); a.set_xticklabels([LABEL[c] for c in cfgs], rotation=40, ha="right")
    a.set_ylabel("certified cascade depth  $D$")
    a.set_title("(a)  how far up the self-generated cascade each config is certified",
                fontsize=9.5, loc="left")
    a.legend(fontsize=8, title="dashed = available depth", title_fontsize=8)

    # panel (b): harmonic spectrum at the strongest nonlinearity (smallest nu,
    # deepest cascade): reference vs best/worst
    nu = min(nus); ref = cache[nu]; sp = ref["sp"]
    ms = np.array(ref["present"]); cref = np.array([abs(sp[m]) for m in ms])
    b.plot(ms, cref, "k-o", ms=4, lw=1.2, label="reference", zorder=5)
    # best (deepest D) and worst (shallowest) configs at this nu
    order_by_D = sorted(cfgs, key=lambda c: A[(nu, c)]["D_mean"])
    worst, best = order_by_D[0], order_by_D[-1]
    for cfg, col, mk in [(best, "#4c78a8", "s"), (worst, "#c44", "^")]:
        rs = [r for r in runs if r["nu"] == nu and r["config"] == cfg]
        amp = np.mean([[abs(coeff(np.asarray(r["y"], float), m*k)) for m in ms] for r in rs], axis=0)
        b.plot(ms, amp, color=col, lw=1.0, marker=mk, ms=4,
               label=f"{LABEL[cfg]} (D={A[(nu,cfg)]['D_mean']:.0f})")
    b.set_yscale("log"); b.set_xlabel("harmonic index $m$  ($k_m=mk$)")
    b.set_ylabel("harmonic amplitude $|c_m|$")
    b.set_title(fr"(b)  cascade spectrum at $\nu={nu}$: reference vs best/worst",
                fontsize=9.5, loc="left")
    b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path+".pdf", bbox_inches="tight")
    fig.savefig(path+".png", dpi=130, bbox_inches="tight"); print("written:", path+".pdf/.png")

def table(A, cache, nus, path, cfgs):
    L = [r"\begin{tabular}{@{}l" + "c"*len(nus) + r"@{}}", r"\toprule",
         "Configuration & " + " & ".join(fr"$D\,(\nu={nu})$" for nu in nus) + r" \\",
         r"\midrule"]
    for c in cfgs:
        cells = " & ".join(fr"${A[(nu,c)]['D_mean']:.1f}\pm{A[(nu,c)]['D_sd']:.1f}$" for nu in nus)
        L.append(fr"{LABEL[c]} & {cells} \\")
    L.append(r"\midrule")
    L.append("available depth & " + " & ".join(f"{cache[nu]['avail']}" for nu in nus) + r" \\")
    L += [r"\botrule", r"\end{tabular}"]
    with open(path, "w") as f: f.write("\n".join(L)+"\n");
    print("written:", path)

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "burgers_results.json"
    os.makedirs("out_bg", exist_ok=True)
    runs, nus, k = load(src)
    print(f"building spectral references for nu={nus}, k={k} ...")
    cache = ref_cache(nus, k)
    for nu in nus:
        print(f"  nu={nu}: available depth={cache[nu]['avail']}  (ref res={cache[nu]['res']:.1e})")
    A = analyse(runs, cache, k)
    cfgs = [c for c in ORDER if all((nu, c) in A for nu in nus)]
    print(f"\n{'nu':>6} {'config':10} {'D (mean±sd)':>14}   avail")
    for nu in nus:
        for c in cfgs:
            r = A[(nu, c)]; print(f"{nu:6} {c:10} {r['D_mean']:6.1f}±{r['D_sd']:.1f}   {cache[nu]['avail']}")
    figure(runs, cache, A, nus, k, "out_bg/Fig_burgers", cfgs)
    table(A, cache, nus, "out_bg/burgers_table.tex", cfgs)
