"""
block_burgers.py  -  nonlinear (steady viscous Burgers) extension.

    nu u'' - u u' + sin(k x) = 0 ,  x in [0,2pi), periodic,  mean(u)=0.

The nonlinearity u u' transfers energy from the forced mode k to its harmonics
2k,3k,... (a self-generated cascade, superposition no longer holds). One PINN is
trained per (config, seed, nu), nu controls the cascade depth. The recovered
field is saved, analisis_burgers.py compares it, harmonic by harmonic, against a
spectral Newton reference (ref_burgers.py) and reports the certified cascade
depth per configuration.

Usage:
  python -I block_burgers.py                         # 9 configs, 5 seeds, 3 nu
  python -I block_burgers.py --configs F4 4x64 --seeds 0 --nus 0.06
"""
import argparse, json, math, warnings
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*cuBLAS.*")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE  = torch.float32
N_GRID = 128
K_MAX  = 64.0
CHECK_EVERY = 100
K_FORCE = 4
NUS = [0.10, 0.06, 0.04]          # weak / medium / strong cascade (D~4/6/9)
W_BC, W_MEAN = 1.0, 1.0

# networks (same as the rest of the study)
class Sin(nn.Module):
    def forward(self, x): return torch.sin(x)
class TanhGaussian(nn.Module):
    def forward(self, x): return torch.tanh(x)*torch.exp(-0.5*x*x)
def act_class(n): return {"tanh": nn.Tanh, "sin": Sin, "tg": TanhGaussian}[n]

class MLP(nn.Module):
    def __init__(self, width, depth, activation):
        super().__init__(); A = act_class(activation)
        layers = [nn.Linear(1, width), A()]
        for _ in range(depth-1): layers += [nn.Linear(width, width), A()]
        layers += [nn.Linear(width, 1)]; self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FourierFeatures1D(nn.Module):
    def __init__(self, n_frequencies, init_freqs):
        super().__init__()
        freqs = torch.tensor([float(f) for f in init_freqs[:n_frequencies]],
                             dtype=DTYPE).unsqueeze(1)
        self.B = nn.Parameter(freqs); self.n_frequencies = freqs.shape[0]
    @property
    def out_features(self): return 2*self.n_frequencies + 1
    def forward(self, x):
        arg = x @ self.B.t()
        return torch.cat([torch.sin(arg), torch.cos(arg), x], dim=1)

class MLPCore(nn.Module):
    def __init__(self, in_features, width=64, depth=4):
        super().__init__(); layers, fin = [], in_features
        for _ in range(depth): layers += [nn.Linear(fin, width), nn.Tanh()]; fin = width
        layers += [nn.Linear(fin, 1)]; self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FourierModel(nn.Module):
    def __init__(self, features, core):
        super().__init__(); self.features = features; self.core = core
    def forward(self, x): return self.core(self.features(x))

# residual + losses
def pde_loss(model, nu, k, x_int, x_b):
    x = x_int.requires_grad_(True)
    u = model(x)
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    res = nu*u_xx - u*u_x + torch.sin(k*x)
    li = torch.mean(res**2)
    ub = model(x_b)
    lb = torch.mean((ub[0]-ub[-1])**2)                 # periodicity
    lm = torch.mean(model(x_int))**2                   # zero mean
    return li + W_BC*lb + W_MEAN*lm

def train_mlp(nu, k, width, depth, activation, seed, epochs=200000, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLP(width, depth, activation).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(1, 400//CHECK_EVERY), min_lr=1e-6)
    x_int = (torch.arange(N_GRID, device=DEVICE, dtype=DTYPE)*(2*math.pi/N_GRID)).reshape(-1,1)
    x_b = torch.tensor([[0.0],[2*math.pi]], device=DEVICE)
    patience = max(1, 2000//CHECK_EVERY); best, pc = float("inf"), 0
    for ep in range(epochs):
        opt.zero_grad(); loss = pde_loss(model, nu, k, x_int, x_b)
        loss.backward(); opt.step()
        if (ep+1) % CHECK_EVERY == 0:
            lv = loss.item(); sched.step(lv)
            if lv < 1e-6: break
            if lv < best-1e-8: best, pc = lv, 0
            else:
                pc += 1
                if pc >= patience: break
    # L-BFGS polish (same second optimiser as the Fourier configs, for a fair
    # nonlinear comparison across all architectures)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1500, max_eval=3000,
        tolerance_grad=1e-9, tolerance_change=1e-12, history_size=60,
        line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad(); l = pde_loss(model, nu, k, x_int, x_b); l.backward(); return l
    try: best = float(lbfgs.step(closure))
    except RuntimeError: pass
    return model, best

def train_fourier(nu, k, n_modes, seed, epochs=200000, lr=1e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    init = [k*(i+1) for i in range(n_modes)]            # seed on the cascade harmonics
    ff = FourierFeatures1D(n_modes, init).to(DEVICE)
    core = MLPCore(ff.out_features, 64, 4).to(DEVICE)
    model = FourierModel(ff, core).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(1, 600//CHECK_EVERY), min_lr=1e-6)
    x_int = (torch.arange(N_GRID, device=DEVICE, dtype=DTYPE)*(2*math.pi/N_GRID)).reshape(-1,1)
    x_b = torch.tensor([[0.0],[2*math.pi]], device=DEVICE)
    warmup = max(1, epochs//20); base = lr; start = lr*0.1
    for pg in opt.param_groups: pg["lr"] = start
    patience = max(1, 2500//CHECK_EVERY); best, pc = float("inf"), 0
    for ep in range(epochs):
        if ep < warmup:
            a = (ep+1)/warmup
            for pg in opt.param_groups: pg["lr"] = start + a*(base-start)
        opt.zero_grad(); loss = pde_loss(model, nu, k, x_int, x_b)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (ep+1) % CHECK_EVERY == 0:
            lv = loss.item(); sched.step(lv)
            if lv < 1e-6: break
            if lv < best-1e-9: best, pc = lv, 0
            else:
                pc += 1
                if pc >= patience: break
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1500, max_eval=3000,
        tolerance_grad=1e-9, tolerance_change=1e-12, history_size=60,
        line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad(); l = pde_loss(model, nu, k, x_int, x_b); l.backward(); return l
    try: best = float(lbfgs.step(closure))
    except RuntimeError: pass
    return model, best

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

def field_on_grid(model):
    xt = (torch.arange(N_GRID, dtype=DTYPE, device=DEVICE)*(2*math.pi/N_GRID)).reshape(-1,1)
    with torch.no_grad(): return model(xt).cpu().numpy().ravel()

def run_one(name, nu, seed):
    cfg = CONFIGS[name]
    if cfg["kind"] == "steady":
        model, loss = train_mlp(nu, K_FORCE, cfg["width"], cfg["depth"], cfg["activation"], seed)
    else:
        model, loss = train_fourier(nu, K_FORCE, cfg["n_modes"], seed)
    y = field_on_grid(model)
    return dict(config=name, kind=cfg["kind"], seed=seed, nu=nu, k=K_FORCE,
                final_loss=float(loss), y=y.tolist())

def main():
    global CHECK_EVERY
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--seeds", nargs="*", type=int, default=[0,1,2,3,4])
    p.add_argument("--nus", nargs="*", type=float, default=NUS)
    p.add_argument("--check_every", type=int, default=100)
    p.add_argument("--out", default="burgers_results.json")
    a = p.parse_args(); CHECK_EVERY = max(1, a.check_every)
    if DEVICE.type == "cuda":
        torch.zeros(1, device=DEVICE, requires_grad=True).sum().backward()
    print(f"device={DEVICE}  k={K_FORCE}  nus={a.nus}  seeds={a.seeds}\n")
    results = []
    for nu in a.nus:
        for name in a.configs:
            for seed in a.seeds:
                d = run_one(name, nu, seed); results.append(d)
                print(f"[nu={nu}|{name}] seed={seed}  loss={d['final_loss']:.1e}")
    with open(a.out, "w") as f: json.dump(results, f)
    print(f"\nwritten: {a.out}  ({len(results)} runs)")

if __name__ == "__main__":
    main()
