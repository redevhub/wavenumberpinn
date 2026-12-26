#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
block_steady_2d.py  :  seeded 2D steady-case study (directional modified
wavenumber for PINNs).

Direct 2D generalisation of the 1D steady study. The test problem is the
directional first-derivative equation on the periodic square [0,2pi)^2

    d . grad(u) = -sin(k . x),     d = (2,1)/sqrt(5)  (fixed oblique direction)

with harmonic wavevector k = m (2,1) (integer, hence periodic) swept in m, whose
exact solution is u = (1/K) cos(k . x) with K = k . d = |k|. A discrete solver
applied to e^{i k.x} returns i*kef*e^{i k.x}; the (complex, directional)
effective wavenumber kef is recovered from the network output alone by 2D
orthogonal projection onto cos(k.x), sin(k.x). Re[kef] measures directional
dispersion, Im[kef] directional dissipation, and the projection residual rho
flags where the recovery ceases to be valid.

Writes one JSON per configuration: steady2d_<name>.json.

Run (defaults reproduce the study):
    python block_steady_2d.py
Pick configs / seeds:
    python block_steady_2d.py --configs 4x64 act_sin F4 --seeds 0 1 2 3 4
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

L = 2.0 * math.pi
N_GRID = 128
K_MAX = math.pi / (L / N_GRID)                 # per-axis Nyquist = 64
DVEC = np.array([2.0, 1.0]); DVEC = DVEC / np.linalg.norm(DVEC)   # direction
DX, DY = float(DVEC[0]), float(DVEC[1])


# networks
class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class TanhGaussian(nn.Module):
    def forward(self, x):
        return torch.tanh(x) * torch.exp(-0.5 * x * x)


def act_class(name):
    return {"tanh": nn.Tanh, "sin": Sin, "tg": TanhGaussian}[name]


class MLP(nn.Module):
    """Plain MLP from 2-D input (architecture and activation studies)."""
    def __init__(self, width, depth, activation):
        super().__init__()
        A = act_class(activation)
        layers = [nn.Linear(2, width), A()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), A()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FourierFeatures2D(nn.Module):
    """Learnable 2D Fourier features: for F modes, B in R^{F x 2}."""
    def __init__(self, n_frequencies, f_max):
        super().__init__()
        g = torch.linspace(1.0, float(f_max), n_frequencies)
        B = torch.stack([g * DX, g * DY], dim=1)          # aligned with d
        self.B = nn.Parameter(B)                           # (F,2) learnable
        self.n = n_frequencies

    @property
    def out_features(self):
        return 2 * self.n + 2                              # sin,cos per mode + x,y

    def forward(self, x):                                  # x : (N,2) in [0,2pi]
        arg = x @ self.B.t()                               # (N,F)
        return torch.cat([torch.sin(arg), torch.cos(arg), x], dim=1)


class MLPCore(nn.Module):
    def __init__(self, in_features, width=64, depth=4):
        super().__init__()
        layers, fin = [], in_features
        for _ in range(depth):
            layers += [nn.Linear(fin, width), nn.Tanh()]
            fin = width
        layers += [nn.Linear(fin, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FourierModel(nn.Module):
    def __init__(self, features, core):
        super().__init__()
        self.features, self.core = features, core

    def forward(self, x):
        return self.core(self.features(x))


# training
def sample_interior(n, device):
    return torch.rand(n, 2, device=device, dtype=DTYPE) * L


def residual(model, x, kx, ky):
    x = x.clone().requires_grad_(True)
    u = model(x)
    g = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    ux, uy = g[:, 0:1], g[:, 1:2]
    src = torch.sin(kx * x[:, 0:1] + ky * x[:, 1:2])
    return DX * ux + DY * uy + src                         # d.grad u + sin(k.x)


def periodic_loss(model, n, device):
    """Match u on opposite edges (x: 0 vs 2pi, y: 0 vs 2pi)."""
    t = torch.rand(n, 1, device=device, dtype=DTYPE) * L
    z = torch.zeros_like(t)
    Lv = torch.full_like(t, L)
    lx = model(torch.cat([z, t], 1)) - model(torch.cat([Lv, t], 1))
    ly = model(torch.cat([t, z], 1)) - model(torch.cat([t, Lv], 1))
    return torch.mean(lx ** 2) + torch.mean(ly ** 2)


def train_steady2d(kx, ky, cfg, seed, epochs=120000, lr=1e-3,
                   n_int=4096, n_bc=256):
    torch.manual_seed(seed); np.random.seed(seed)
    K = kx * DX + ky * DY                                  # = |k|
    if cfg["kind"] == "steady":
        model = MLP(cfg["width"], cfg["depth"], cfg["activation"]).to(DEVICE)
        use_lbfgs = False
    else:
        f_max = max(cfg["n_modes"], 1.5 * math.hypot(kx, ky))
        ff = FourierFeatures2D(cfg["n_modes"], f_max).to(DEVICE)
        core = MLPCore(ff.out_features, width=64, depth=4).to(DEVICE)
        model = FourierModel(ff, core).to(DEVICE)
        use_lbfgs = True

    lr_eff = lr / (1.0 + 0.03 * math.hypot(kx, ky))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=400, min_lr=1e-6)
    pin = torch.zeros(1, 2, device=DEVICE)                 # (0,0) -> u = 1/K

    def total_loss():
        xi = sample_interior(n_int, DEVICE)
        r = residual(model, xi, kx, ky)
        lb = periodic_loss(model, n_bc, DEVICE)
        lp = (model(pin) - (1.0 / K)) ** 2
        return torch.mean(r ** 2) + lb + lp.squeeze()

    best, bad = float("inf"), 0
    for ep in range(epochs):
        opt.zero_grad()
        loss = total_loss()
        loss.backward()
        opt.step()
        lv = loss.item()
        sched.step(lv)
        if lv < 1e-5:
            break
        if lv < best - 1e-7:
            best, bad = lv, 0
        else:
            bad += 1
            if bad >= 1500:
                break

    if use_lbfgs:
        lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=800,
                               tolerance_grad=1e-9, tolerance_change=1e-11,
                               history_size=50, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            l = total_loss()
            l.backward()
            return l
        try:
            best = float(lb.step(closure))
        except RuntimeError:
            pass
    return model, best


# recovery / diagnostics
def diagnose(model, kx, ky):
    xs = np.arange(N_GRID) * (L / N_GRID)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    pts = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)
    with torch.no_grad():
        u = model(torch.tensor(pts, device=DEVICE)).cpu().numpy().ravel()
    c = np.cos(kx * pts[:, 0] + ky * pts[:, 1])
    s = np.sin(kx * pts[:, 0] + ky * pts[:, 1])
    A = (u @ c) / (c @ c)
    B = (u @ s) / (s @ s)
    kef = 1.0 / (A - 1j * B)
    fit = A * c + B * s
    rho = float(np.linalg.norm(u - fit) / max(np.linalg.norm(u), 1e-300))
    kmag = math.hypot(kx, ky)
    kstar = kmag / K_MAX
    return {"m": None, "kx": kx, "ky": ky, "kmag": kmag, "k_star": kstar,
            "Re_kef_star": float(kef.real) / K_MAX,
            "Im_kef_star": float(kef.imag) / K_MAX,
            "Re_kef_star_exact": kstar, "Im_kef_star_exact": 0.0,
            "rho": rho, "valid": rho < 0.05}


# configs  (mirror the 1D study)
CONFIGS = {
    "2x64":     dict(kind="steady", width=64,  depth=2, activation="tanh"),
    "2x128":    dict(kind="steady", width=128, depth=2, activation="tanh"),
    "4x64":     dict(kind="steady", width=64,  depth=4, activation="tanh"),
    "act_tanh": dict(kind="steady", width=128, depth=4, activation="tanh"),
    "act_sin":  dict(kind="steady", width=128, depth=4, activation="sin"),
    "act_tg":   dict(kind="steady", width=128, depth=4, activation="tg"),
    "F2":       dict(kind="fourier", n_modes=2),
    "F4":       dict(kind="fourier", n_modes=4),
    "F6":       dict(kind="fourier", n_modes=6),
}


def run_one(name, m, seed):
    cfg = CONFIGS[name]
    kx, ky = 2 * m, 1 * m                                  # k = m (2,1)
    model, loss = train_steady2d(float(kx), float(ky), cfg, seed)
    d = diagnose(model, float(kx), float(ky))
    d["m"] = m; d["final_loss"] = loss; d["seed"] = seed
    d["config"] = name; d["kind"] = cfg["kind"]
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--mstep", type=int, default=2,
                   help="step in m; k = m(2,1), kx=2m. default 2 (m=1,3,..)")
    p.add_argument("--mmaxfrac", type=float, default=0.5,
                   help="sweep |k| up to this fraction of Nyquist")
    a = p.parse_args()

    # m such that kx = 2m <= mmaxfrac * K_MAX  -> m <= mmaxfrac*K_MAX/2
    m_hi = int(a.mmaxfrac * K_MAX / 2.0)
    m_list = list(range(1, m_hi + 1, a.mstep))
    print(f"device={DEVICE}  dir=(2,1)/sqrt5  k_max={K_MAX:.0f}  seeds={a.seeds}")
    print(f"m values={m_list}  (kx=2m, ky=m)\n")

    for name in a.configs:
        rows = []
        for seed in a.seeds:
            print(f"[{name}] seed={seed}")
            for m in m_list:
                d = run_one(name, m, seed)
                rows.append(d)
                flag = "ok " if d["valid"] else "RHO"
                print(f"  m={m:3d} k*={d['k_star']:.3f} {flag} "
                      f"Re={d['Re_kef_star']:+.4f} Im={d['Im_kef_star']:+.4f} "
                      f"rho={d['rho']:.2e} loss={d['final_loss']:.1e}")
        out = f"steady2d_{name}.json"
        with open(out, "w") as fh:
            json.dump(rows, fh, indent=2)
        print(f"written: {out}")


if __name__ == "__main__":
    main()
