#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ref_burgers.py  -  spectral Newton reference for steady viscous Burgers.

    nu u'' - u u' + sin(k x) = 0 ,   x in [0,2pi), periodic,  mean(u)=0.

Pseudo-spectral collocation on N points, analytic Jacobian, zero-mean enforced
by a bordered (Lagrange) constraint.  Returns the converged field and its
harmonic spectrum, used as ground truth for the Burgers diagnostic.
"""
import numpy as np

def fourier_diff_matrices(N, Lx=2*np.pi):
    """dense 1st/2nd spectral derivative matrices on a periodic grid"""
    kf = np.fft.fftfreq(N, d=Lx/N) * 2*np.pi          # wavenumbers
    I = np.eye(N)
    F = np.fft.fft(I, axis=0)
    D1 = np.real(np.fft.ifft((1j*kf)[:, None] * F, axis=0))
    D2 = np.real(np.fft.ifft((-(kf**2))[:, None] * F, axis=0))
    return D1, D2

def solve_steady_burgers(nu, k=4, N=256, tol=1e-12, itmax=100, Lx=2*np.pi):
    x = np.arange(N) * (Lx/N)
    D1, D2 = fourier_diff_matrices(N, Lx)
    f = np.sin(k*x)
    u = np.sin(k*x) / (nu * k**2)        # linear-balance initial guess
    ones = np.ones(N)
    for it in range(itmax):
        ux = D1 @ u
        R = nu*(D2 @ u) - u*ux + f
        J = nu*D2 - np.diag(ux) - (u[:, None]*D1)
        # bordered system for mean(u)=0
        A = np.zeros((N+1, N+1)); A[:N, :N] = J
        A[:N, N] = ones; A[N, :N] = ones
        rhs = np.concatenate([-R, [-(ones @ u)]])
        d = np.linalg.solve(A, rhs)
        u = u + d[:N]
        if np.linalg.norm(d[:N]) < tol*max(1.0, np.linalg.norm(u)):
            break
    res = np.linalg.norm(nu*(D2@u) - u*(D1@u) + f)
    return x, u, res, it

def solve_continuation(nu, k=4, N=256, schedule=None):
    """robust solve: ramp nu down from an easy value, warm-starting each step"""
    if schedule is None:
        hi = max(0.20, nu)
        schedule = sorted(set(list(np.linspace(hi, nu, 6)) + [nu]), reverse=True)
    x = np.arange(N)*(2*np.pi/N); D1, D2 = fourier_diff_matrices(N)
    u = np.sin(k*x) / (schedule[0]*k**2); ones = np.ones(N); f = np.sin(k*x)
    for nv in schedule:
        for _ in range(200):
            ux = D1@u; R = nv*(D2@u) - u*ux + f
            J = nv*D2 - np.diag(ux) - (u[:, None]*D1)
            A = np.zeros((N+1, N+1)); A[:N,:N]=J; A[:N,N]=ones; A[N,:N]=ones
            d = np.linalg.solve(A, np.concatenate([-R, [-(ones@u)]]))
            u = u + d[:N]
            if np.linalg.norm(d[:N]) < 1e-13*max(1.0, np.linalg.norm(u)): break
    res = float(np.linalg.norm(nu*(D2@u) - u*(D1@u) + f))
    return x, u, res

def reference_spectrum(nu, k=4, N=256, mmax=16):
    x, u, res = solve_continuation(nu, k, N)
    return harmonic_spectrum(u, k, mmax), u, x, res

def harmonic_spectrum(u, k, mmax=None):
    """complex coefficient c_m (physical cos/sin amplitudes) at harmonics m*k"""
    N = len(u); x = np.arange(N)*(2*np.pi/N)
    if mmax is None: mmax = (N//2)//k
    out = {}
    for m in range(1, mmax+1):
        kk = m*k
        if kk > N//2: break
        a = 2.0*np.dot(np.cos(kk*x), u)/N
        b = 2.0*np.dot(np.sin(kk*x), u)/N
        out[m] = complex(a, b)
    return out

if __name__ == "__main__":
    k = 4
    print(f"steady Burgers reference,  k={k},  N=256\n")
    print(f"{'nu':>8} {'res':>10} {'it':>4} {'|u|_max':>9}   harmonic amplitudes |c_m| (m=1..)")
    for nu in [0.20, 0.10, 0.06, 0.04, 0.03, 0.02, 0.015]:
        x, u, res, it = solve_steady_burgers(nu, k=k)
        sp = harmonic_spectrum(u, k, mmax=12)
        amps = [abs(sp[m]) for m in sorted(sp)]
        # cascade depth: harmonics above 0.5% of the fundamental
        c1 = amps[0]; depth = sum(1 for a in amps if a > 5e-3*c1)
        line = " ".join(f"{a:7.1e}" for a in amps[:8])
        print(f"{nu:8.3f} {res:10.1e} {it:4d} {np.max(np.abs(u)):9.3f}  D~{depth:2d}  {line}")
