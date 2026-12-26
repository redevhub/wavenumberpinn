"""
block_multifreq.py  -  multi-frequency extension of block_steady_fast.py

Same steady operator, physics, networks and recovery as block_steady_fast.py,
but the forcing is a SUPERPOSITION of several wavenumbers at once:

    u'(x) + sum_{j in S} sin(k_j x) = 0 ,   u(0)=u(2pi)=sum_j 1/k_j

By linearity the exact solution is the superposition of the single-mode ones,

    u_ex(x) = sum_{j in S} (1/k_j) cos(k_j x) ,

so there must be NO energy at wavenumbers outside S.  A PINN, however, does not
respect superposition exactly: finite capacity and spectral bias produce
cross-mode coupling.  From a SINGLE multi-mode solve we recover, mode by mode,
the effective wavenumber k_ef(k_j) and a per-mode residual, and we measure the
spurious energy that leaks to wavenumbers k not in S.

One PINN is trained per (config, seed, packet).  Output: a JSON with, per run,
the recovered field y, the per-mode diagnostics and the leakage metric.

Usage:
  python -I block_multifreq.py                      # all 9 configs, 5 seeds, both packets
  python -I block_multifreq.py --configs F4 4x64 --seeds 0 --packets sparse
"""
import argparse, json, math, warnings
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*cuBLAS.*")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE  = torch.float32

L       = 2.0 * math.pi
N_GRID  = 128
K_MAX   = math.pi / (L / N_GRID)      # = 64
CHECK_EVERY = 100
RHO_THR = 0.05

# packets (integer wavenumbers)
PACKETS = {
    "sparse": [5, 15, 25],     # well separated: inside band / mid / edge
    "dense":  [21, 23, 25],    # adjacent high modes: stress spectral crowding
}

# networks (identical to block_steady_fast.py)
class Sin(nn.Module):
    def forward(self, x): return torch.sin(x)
class TanhGaussian(nn.Module):
    def forward(self, x): return torch.tanh(x) * torch.exp(-0.5 * x * x)
def act_class(name):
    return {"tanh": nn.Tanh, "sin": Sin, "tg": TanhGaussian}[name]

class MLP(nn.Module):
    def __init__(self, width, depth, activation):
        super().__init__()
        A = act_class(activation)
        layers = [nn.Linear(1, width), A()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), A()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FourierFeatures1D(nn.Module):
    def __init__(self, n_frequencies, f_max, init_freqs=None):
        super().__init__()
        if init_freqs is not None:
            # packet-aware init: seed the first frequencies ON the forced modes,
            # fill any remaining ones spread above the packet up to f_max.
            base = [float(k) for k in sorted(init_freqs)][:n_frequencies]
            extra = n_frequencies - len(base)
            if extra > 0:
                hi = float(max(f_max, max(base) + 1))
                base += list(np.linspace(max(base) + 1.0, hi, extra))
            freqs = torch.tensor(base, dtype=DTYPE).unsqueeze(1)
            n_frequencies = len(base)
        else:
            freqs = torch.linspace(1.0, float(f_max), n_frequencies).unsqueeze(1)
        self.B = nn.Parameter(freqs); self.n_frequencies = n_frequencies
    @property
    def out_features(self): return 2 * self.n_frequencies + 1
    def forward(self, x):
        arg = x @ self.B.t()
        return torch.cat([torch.sin(arg), torch.cos(arg), x], dim=1)

class MLPCore(nn.Module):
    def __init__(self, in_features, width=64, depth=4):
        super().__init__()
        layers, fin = [], in_features
        for _ in range(depth):
            layers += [nn.Linear(fin, width), nn.Tanh()]; fin = width
        layers += [nn.Linear(fin, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FourierModel(nn.Module):
    def __init__(self, features, core):
        super().__init__(); self.features = features; self.core = core
    def forward(self, x): return self.core(self.features(x))

# multi-mode forcing helpers
def forcing(x, modes):
    """sum_j sin(k_j x)   (x: tensor)"""
    s = torch.zeros_like(x)
    for k in modes: s = s + torch.sin(float(k) * x)
    return s

def anchor_value(modes):
    return float(sum(1.0 / float(k) for k in modes))   # u_ex(0)=sum 1/k_j

# training (multi-mode)
def train_steady(modes, width, depth, activation, seed,
                 epochs=200000, lr=1e-3, num_interior=N_GRID):
    torch.manual_seed(seed); np.random.seed(seed)
    kref = max(modes)
    model = MLP(width, depth, activation).to(DEVICE)
    lr_eff = lr / (1.0 + 0.03 * kref)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(1, 300 // CHECK_EVERY), min_lr=1e-6)
    x_int = torch.linspace(0, 2*math.pi, num_interior, device=DEVICE).reshape(-1, 1)
    x_b = torch.tensor([[0.0], [2*math.pi]], device=DEVICE)
    ua = anchor_value(modes)
    u_b = torch.tensor([[ua], [ua]], device=DEVICE)
    patience_checks = max(1, 500 // CHECK_EVERY)
    best, pc = float("inf"), 0
    for ep in range(epochs):
        opt.zero_grad(); x_int.requires_grad_(True)
        u = model(x_int)
        u_x = torch.autograd.grad(u, x_int, torch.ones_like(u), create_graph=True)[0]
        res = u_x + forcing(x_int, modes)
        loss_int = torch.mean(res ** 2)
        ub = model(x_b)
        loss_b = torch.mean((ub[0]-ub[-1])**2) + torch.mean((ub[0]-u_b[0])**2)
        loss = loss_int + loss_b
        loss.backward(); opt.step()
        if (ep + 1) % CHECK_EVERY == 0:
            lv = loss.item(); sched.step(lv)
            if lv < 1e-4: break
            if lv < best - 1e-6: best, pc = lv, 0
            else:
                pc += 1
                if pc >= patience_checks: break
    return model, best

def train_fourier(modes, n_modes, seed,
                  epochs=200000, lr=1e-4, num_interior=N_GRID):
    torch.manual_seed(seed); np.random.seed(seed)
    kref = max(modes)
    f_max = max(n_modes, int(1.5 * kref)); nF = min(n_modes, f_max)
    ff = FourierFeatures1D(nF, f_max, init_freqs=modes).to(DEVICE)
    core = MLPCore(ff.out_features, width=64, depth=4).to(DEVICE)
    model = FourierModel(ff, core).to(DEVICE)
    lr_eff = lr / (1.0 + 0.03 * kref)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(1, 600 // CHECK_EVERY), min_lr=1e-6)
    x_int = (torch.arange(num_interior, device=DEVICE, dtype=DTYPE)
             * (2*math.pi/num_interior)).reshape(-1, 1)
    x_b = torch.tensor([[0.0], [2*math.pi]], device=DEVICE)
    ua = anchor_value(modes); u_b = torch.tensor([[ua], [ua]], device=DEVICE)
    warmup = max(1, epochs // 20); base_lr = lr_eff; start_lr = base_lr * 0.1
    for pg in opt.param_groups: pg["lr"] = start_lr
    es_patience_epochs = 1500 if kref > 10 else 800
    patience_checks = max(1, es_patience_epochs // CHECK_EVERY)
    best, pc = float("inf"), 0
    def total_loss():
        x = x_int.requires_grad_(True); u = model(x)
        u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        res = u_x + forcing(x, modes); li = torch.mean(res**2)
        ub = model(x_b)
        lb = torch.mean((ub[0]-ub[-1])**2) + torch.mean((ub[0]-u_b[0])**2)
        return li + lb
    for ep in range(epochs):
        if ep < warmup:
            a = (ep + 1) / warmup
            for pg in opt.param_groups: pg["lr"] = start_lr + a*(base_lr-start_lr)
        opt.zero_grad(); loss = total_loss(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0); opt.step()
        if (ep + 1) % CHECK_EVERY == 0:
            lv = loss.item(); sched.step(lv)
            if lv < 1e-4: break
            if lv < best - 1e-7: best, pc = lv, 0
            else:
                pc += 1
                if pc >= patience_checks: break
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1000, max_eval=2000,
        tolerance_grad=1e-7, tolerance_change=1e-11, history_size=50,
        line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad(); l = total_loss(); l.backward(); return l
    try: best = float(lbfgs.step(closure))
    except RuntimeError: pass
    return model, best

# multi-mode recovery via full spectral projection
def project_mode(y, k):
    """physical cos/sin amplitudes of y at integer wavenumber k on the DFT grid"""
    x = np.arange(len(y)) * (2*np.pi/len(y))
    c = np.cos(k*x); s = np.sin(k*x)
    a = 2.0*np.dot(c, y)/len(y)          # alpha_k (cos)
    b = 2.0*np.dot(s, y)/len(y)          # beta_k  (sin)
    return a, b

def kef_from_amp(a, b, k):
    """same k_ef mapping as block_steady, from the mode's (cos,sin) amplitude"""
    cc = math.hypot(a, b)
    dd = math.pi/2 - math.atan2(-b, a)
    M1 = (1.0/k)/(cc + 1e-300)
    return M1*math.sin(dd), -M1*math.cos(dd)      # Re, Im (unscaled)

def diagnose_multi(y, modes):
    y = np.asarray(y, float); N = len(y)
    S = set(int(k) for k in modes)
    # per-mode diagnostics on the present modes
    per = []
    for k in sorted(S):
        a, b = project_mode(y, k)
        re, im = kef_from_amp(a, b, k)
        a_ex = 1.0/k                                  # exact cos amplitude
        rho_j = math.hypot(a - a_ex, b) / a_ex        # per-mode complex rel. error
        kstar = k / K_MAX
        per.append(dict(k=k, k_star=kstar,
                        Re_kef_star=re*kstar, Im_kef_star=im*kstar,
                        Re_kef_star_exact=kstar, Im_kef_star_exact=0.0,
                        rho=rho_j, valid=rho_j < RHO_THR))
    # leakage: energy on present modes vs on absent modes (full spectrum, m=1..N/2)
    amp2 = {}
    for m in range(1, N//2 + 1):
        a, b = project_mode(y, m)
        amp2[m] = a*a + b*b
    E_on  = sum(amp2[m] for m in amp2 if m in S)
    E_off = sum(amp2[m] for m in amp2 if m not in S)
    leak  = E_off / (E_on + 1e-300)
    return dict(modes=sorted(S), per_mode=per,
                E_on=E_on, E_off=E_off, leakage=leak,
                n_valid=int(sum(p["valid"] for p in per)))

# configs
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
    xt = (torch.arange(N_GRID, dtype=DTYPE, device=DEVICE)
          * (2*math.pi/N_GRID)).reshape(-1, 1)
    with torch.no_grad():
        return model(xt).cpu().numpy().ravel()

def run_one(name, modes, seed):
    cfg = CONFIGS[name]
    if cfg["kind"] == "steady":
        model, loss = train_steady(modes, cfg["width"], cfg["depth"],
                                   cfg["activation"], seed)
    else:
        model, loss = train_fourier(modes, cfg["n_modes"], seed)
    y = field_on_grid(model)
    d = diagnose_multi(y, modes)
    d.update(config=name, kind=cfg["kind"], seed=seed,
             final_loss=float(loss), y=y.tolist())
    return d

def main():
    global CHECK_EVERY
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--packets", nargs="*", default=list(PACKETS))
    p.add_argument("--check_every", type=int, default=100)
    p.add_argument("--out", default="multifreq_results.json")
    a = p.parse_args()
    CHECK_EVERY = max(1, a.check_every)
    if DEVICE.type == "cuda":
        torch.zeros(1, device=DEVICE, requires_grad=True).sum().backward()
    print(f"device={DEVICE}  K_MAX={K_MAX:.0f}  seeds={a.seeds}  packets={a.packets}")
    for name in a.packets: print(f"  packet {name}: k={PACKETS[name]}")
    print()
    results = []
    for pk in a.packets:
        modes = PACKETS[pk]
        for name in a.configs:
            for seed in a.seeds:
                d = run_one(name, modes, seed); d["packet"] = pk
                results.append(d)
                vmodes = "/".join(f"{p['k']}:{'ok' if p['valid'] else 'X'}"
                                  for p in d["per_mode"])
                print(f"[{pk}|{name}] seed={seed}  leak={d['leakage']:.2e}  "
                      f"loss={d['final_loss']:.1e}  modes[{vmodes}]")
    with open(a.out, "w") as f:
        json.dump(results, f)
    print(f"\nwritten: {a.out}  ({len(results)} runs)")

if __name__ == "__main__":
    main()
