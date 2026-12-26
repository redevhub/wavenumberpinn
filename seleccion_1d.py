#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seleccion_1d.py  -  Model-selection demonstration from the 1D steady sweep.

Reads steady_<cfg>.json (9 configs x 5 seeds x 16 wavenumbers, each entry with
'rho' and 'final_loss'), and produces:

  out_sel/Fig_selection.pdf / .png   two-panel figure
  out_sel/selection_table.tex        LaTeX table (certified band + loss at target)

Two scores per configuration, from the SAME runs:
  (baseline)  training-loss score   -> median final_loss over the sweep
  (proposed)  certified band k*_ef  -> largest k* with rho<RHO contiguous from
                                       the bottom, per seed, reported mean +- sd

Selection rule: given a target k*_t, a config is ADMISSIBLE iff a majority of
seeds certify k*_t (rho(k*_t) < RHO); among admissible configs pick the widest
mean band (ties -> fewest parameters).

Usage:  python -I seleccion_1d.py [DIR_WITH_steady_json]   (default: .)
"""
import json, os, sys, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO      = 0.05      # projection-residual threshold (certification)
K_TARGET = 0.422     # demonstration target wavenumber k*_t  (grid point k=27)
ORDER    = ["2x64","2x128","4x64","act_tanh","act_sin","act_tg","F2","F4","F6"]
LABEL    = {"2x64":r"$2\times64$","2x128":r"$2\times128$","4x64":r"$4\times64$",
            "act_tanh":"tanh","act_sin":"sin","act_tg":"tanh+Gauss",
            "F2":r"$F{=}2$","F4":r"$F{=}4$","F6":r"$F{=}6$"}

def load(d):
    out={}
    for cfg in ORDER:
        p=os.path.join(d,f"steady_{cfg}.json")
        with open(p) as f: rows=json.load(f)
        g={}
        for r in rows:
            g.setdefault(round(r["k_star"],6),[]).append((r["rho"],r["final_loss"]))
        out[cfg]=g
    return out

def analyse(data):
    ks=sorted(next(iter(data.values())).keys())
    res={}
    for cfg in ORDER:
        g=data[cfg]
        nseed=max(len(g[k]) for k in ks)
        # per-seed contiguous certified band
        bands=[]
        for s in range(nseed):
            b=0.0
            for k in ks:
                if s<len(g[k]) and g[k][s][0]<RHO: b=k
                else: break
            bands.append(b)
        bands=np.array(bands)
        # loss score = median final_loss over whole sweep
        loss_all=np.array([x[1] for k in ks for x in g[k]])
        loss_med=float(np.median(loss_all))
        # at target: median loss, median rho, fraction of seeds certified
        at=g[min(ks,key=lambda k:abs(k-K_TARGET))]
        rho_t=np.array([x[0] for x in at]); loss_t=np.array([x[1] for x in at])
        frac_cert=float(np.mean(rho_t<RHO))
        res[cfg]=dict(band_mean=float(bands.mean()), band_sd=float(bands.std()),
                      loss_med=loss_med, loss_t_med=float(np.median(loss_t)),
                      rho_t_med=float(np.median(rho_t)), frac_cert=frac_cert,
                      admissible=frac_cert>=0.5)
    return ks,res

def figure(res, path):
    cfgs=sorted(ORDER,key=lambda c:res[c]["band_mean"],reverse=True)
    x=np.arange(len(cfgs))
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2))

    # (a) certified band, sorted, with sd, target line; highlight the winner
    bm=[res[c]["band_mean"] for c in cfgs]; bs=[res[c]["band_sd"] for c in cfgs]
    adm=[c for c in ORDER if res[c]["admissible"]]
    win=max(adm,key=lambda c:res[c]["band_mean"]) if adm else None
    bars=a.bar(x,bm,yerr=bs,capsize=3,color="#c7ccd1",edgecolor="k",linewidth=.6)
    for i,c in enumerate(cfgs):
        if c==win: bars[i].set_color("#4c78a8")
    a.axhline(K_TARGET,ls="--",color="#c44",lw=1.3)
    a.text(len(cfgs)-0.5,K_TARGET+0.006,fr"target $k^*_t={K_TARGET:.2f}$",
           color="#c44",ha="right",va="bottom",fontsize=9)
    a.set_xticks(x); a.set_xticklabels([LABEL[c] for c in cfgs],rotation=40,ha="right")
    a.set_ylabel(r"certified band  $k^*_{\mathrm{ef}}$")
    a.set_title(r"(a)  the certificate orders the configurations",fontsize=10,loc="left")
    a.set_ylim(0,0.5)

    # (b) at target: loss (log) per config, colored by certification
    loss_t=[res[c]["loss_t_med"] for c in cfgs]
    cols=["#4c78a8" if res[c]["frac_cert"]>=0.5 else "#c44" for c in cfgs]
    b.bar(x,loss_t,color=cols,edgecolor="k",linewidth=.6)
    b.set_yscale("log")
    b.axhspan(5e-5,2e-4,color="#bbb",alpha=.35,zorder=0)
    b.text(0,1.4e-4,"training-loss floor",fontsize=8,color="#555",va="bottom")
    b.set_xticks(x); b.set_xticklabels([LABEL[c] for c in cfgs],rotation=40,ha="right")
    b.set_ylabel(r"median final loss at $k^*_t$")
    b.set_title(fr"(b)  at $k^*_t={K_TARGET:.2f}$ the loss floor hides the difference",
                fontsize=10,loc="left")
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color="#4c78a8",label=r"$\rho(k^*_t)<0.05$"),
                      Patch(color="#c44",label=r"$\rho(k^*_t)\geq0.05$")],
             fontsize=8,loc="upper right")
    fig.tight_layout()
    fig.savefig(path+".pdf",bbox_inches="tight")
    fig.savefig(path+".png",dpi=130,bbox_inches="tight")
    print("written:",path+".pdf /.png")

def _sci(v):
    m,e=f"{v:.1e}".split("e"); return fr"${m}\times10^{{{int(e)}}}$"

def table(res, path):
    cfgs=sorted(ORDER,key=lambda c:res[c]["band_mean"],reverse=True)
    L=[r"\begin{tabular}{@{}lccc@{}}",r"\toprule",
       r"Configuration & $k^{*}_{\mathrm{ef}}$ band & loss at $k^*_t$ & certified \\",
       r"\midrule"]
    for c in cfgs:
        r=res[c]
        cert=r"yes" if r["admissible"] else r"no"
        L.append(fr"{LABEL[c]} & ${r['band_mean']:.2f}\pm{r['band_sd']:.2f}$ & "
                 fr"{_sci(r['loss_t_med'])} & {cert} \\")
    L+=[r"\botrule",r"\end{tabular}"]
    with open(path,"w") as f: f.write("\n".join(L)+"\n")
    print("written:",path)

if __name__=="__main__":
    d=sys.argv[1] if len(sys.argv)>1 else "."
    os.makedirs("out_sel",exist_ok=True)
    data=load(d); ks,res=analyse(data)
    print(f"RHO={RHO}  k_target={K_TARGET}\n")
    print(f"{'config':10}{'band mean±sd':>16}{'loss(sweep)':>13}{'loss@kt':>11}{'rho@kt':>9}{'cert@kt':>9}")
    for c in sorted(ORDER,key=lambda c:res[c]['band_mean'],reverse=True):
        r=res[c]
        print(f"{c:10}{r['band_mean']:8.3f}±{r['band_sd']:.3f}{r['loss_med']:13.1e}"
              f"{r['loss_t_med']:11.1e}{r['rho_t_med']:9.3f}{r['frac_cert']*100:7.0f}%")
    adm=[c for c in ORDER if res[c]["admissible"]]
    win=max(adm,key=lambda c:res[c]["band_mean"]) if adm else None
    print(f"\nadmissible at k*_t={K_TARGET}: {adm or '(none)'}")
    print(f"selection winner: {win}")
    figure(res,"out_sel/Fig_selection"); table(res,"out_sel/selection_table.tex")
