# Modified Wavenumber Analysis Extended to Physics-Informed Neural Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21950119.svg)](https://doi.org/10.5281/zenodo.21950119)

Code, trained-network outputs and analysis scripts supporting the paper
*"Modified Wavenumber Analysis Extended to Physics-Informed Neural Networks"*
by R. Echeverría, A. Delgado, P. Barreiro and A. García-Gutiérrez
(Aerospace Engineering Department, I4 Institute, University of León).

Each PINN configuration is trained with **five random seeds** (0–4). The
repository reproduces the quantitative results and every figure of the paper:
the certified wavenumber bands (Table 1), the spectral figures (Fig. 3–6), the
dissipation recovery (Fig. 7) and the training-loss versus projection-residual
decoupling (Fig. 8). It also reproduces the four extensions of the paper
(Tables 2–5, Fig. 9–15): the two-dimensional generalisation, the diagnostic as a
model-selection criterion, the multi-frequency superposition error, and the
nonlinear Burgers cascade.

## Requirements

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, NumPy, Matplotlib and PyTorch 2.x. A GPU is optional;
the training scripts use CUDA automatically if available and fall back to CPU
otherwise. The analysis script (`analisis_final.py`) needs only NumPy and
Matplotlib.

## Repository layout

Run every script from the repository root.

```
.
├── README.md
├── requirements.txt
├── LICENSE
│
│   # --- reference implementation of the diagnostic ---
├── spectral_diagnostic.py          # recovery of k_eff + the two indicators (Sec. 2.2)
│
│   # --- seed studies (generate the 21 JSON result files) ---
├── block_steady.py                 # steady problem, 5 seeds   -> steady_*.json
├── block2_seeds.py                 # pure advection (nu = 0), 5 seeds -> advpura_*.json
├── block3_advdiff.py               # advection-diffusion (nu = 0.003), 5 seeds -> advdiff_*.json
│
│   # --- analysis: builds Table 1 and Fig. 3-8 ---
├── analisis_final.py               # reads the 21 JSON files, writes ./out/
│
│   # --- self-contained figures / verification ---
├── modified_wavenumber_effects.py  # Fig. 1 (illustrative)
├── kevv_baseline.py                # finite-difference verification (Fig. 2, Sec. 3.1)
├── block1_validity.py              # range-of-validity numbers (Sec. 3.3)
├── plotBaseline.py                 # plotting helpers for the FD baseline
│
│   # --- paper extensions (2D, selection, multi-frequency, Burgers) ---
├── block_steady_2d.py              # 2D steady, 5 seeds       -> steady2d_*.json (Sec. 3.5-3.6)
├── fig_verification_2d.py          # 2D directional FD verification (Fig. 9)
├── analisis_2d.py                  # reads steady2d_*.json    -> out2d/ (Fig. 10-12, Table 2)
├── seleccion_1d.py                 # model selection from steady_*.json -> out_sel/ (Fig. 13, Table 3)
├── block_multifreq.py              # multi-frequency, 5 seeds -> multifreq_results.json (Sec. 3.8)
├── analisis_multifreq.py           # reads multifreq_results.json -> out_mf/ (Fig. 14, Table 4)
├── ref_burgers.py                  # spectral Newton reference (imported by analisis_burgers.py)
├── block_burgers.py                # Burgers, 5 seeds, 3 nu   -> burgers_results.json (Sec. 3.9)
├── analisis_burgers.py             # reads burgers_results.json -> out_bg/ (Fig. 15, Table 5)
│
│   # --- seed-study results (inputs to analisis_final.py) ---
├── steady_2x64.json   steady_2x128.json   steady_4x64.json
├── steady_act_tanh.json   steady_act_sin.json   steady_act_tg.json
├── steady_F2.json   steady_F4.json   steady_F6.json
├── advpura_2x64.json   advpura_2x128.json   advpura_4x64.json
├── advpura_act_tanh.json   advpura_act_sin.json   advpura_act_tg.json
├── advpura_F2.json   advpura_F4.json   advpura_F6.json
├── advdiff_4x64.json   advdiff_act_tg.json   advdiff_F4.json
│
│   # --- extension results ---
├── steady2d_2x64.json   steady2d_2x128.json   steady2d_4x64.json
├── steady2d_act_tanh.json   steady2d_act_sin.json   steady2d_act_tg.json
├── steady2d_F2.json   steady2d_F4.json   steady2d_F6.json
├── multifreq_results.json
└── burgers_results.json

```

## Reproducing Table 1 and Figures 3–8

With the 21 JSON result files in the repository root:

```bash
python analisis_final.py
```

This writes to `./out/`:

- `tabla1_bands.tex`     — Table 1 (certified bands, mean ± s.d. over 5 seeds)
- `Fig3_arquitectura.*`  — architecture study (Sec. 3.2)
- `Fig4_activacion.*`    — activation study (Sec. 3.2)
- `Fig5_fourier.*`       — Fourier-feature study (Sec. 3.2)
- `Fig6_adveccion.*`     — advection dispersion / residual (Sec. 3.4)
- `Fig7_disipacion.*`    — dissipation, nu = 0 vs nu = 0.003 (Sec. 3.4)
- `Fig8_loss_vs_rho.*`   — training loss vs projection residual
- `bands_summary.txt`    — all band numbers

Each `Fig*` is written as both `.pdf` (for the manuscript) and `.png`.

## Self-contained figures and verification

```bash
python modified_wavenumber_effects.py   # Fig. 1
python kevv_baseline.py                 # Fig. 2 (analytic FD dispersion / dissipation)
python block1_validity.py               # range-of-validity numbers (Sec. 3.3)
```

## Paper extensions: 2D, model selection, multi-frequency and the Burgers cascade

These scripts reproduce the four extensions of the paper. Each trains the same
nine configurations with five random seeds.

### Two spatial dimensions (Sec. 3.5–3.6)

```bash
python fig_verification_2d.py   # Fig. 9  (directional FD verification; self-contained)
python block_steady_2d.py       # -> steady2d_*.json   (9 configs, 5 seeds)
python analisis_2d.py           # reads steady2d_*.json -> out2d/ (Fig. 10-12, Table 2)
```

### The diagnostic as a model-selection criterion (Sec. 3.7)

```bash
python seleccion_1d.py          # reads the steady_*.json already in the repo
                                # -> out_sel/ (Fig. 13, Table 3)
```

### Multi-frequency probing and the superposition error (Sec. 3.8)

```bash
python block_multifreq.py       # -> multifreq_results.json  (9 configs, 5 seeds, 2 packets)
python analisis_multifreq.py    # reads multifreq_results.json -> out_mf/ (Fig. 14, Table 4)
```

### Nonlinear case: the Burgers cascade (Sec. 3.9)

`ref_burgers.py` is the spectral-Newton reference (a library imported by the
analysis script; running it directly just prints the reference spectra).

```bash
python block_burgers.py         # -> burgers_results.json  (9 configs, 5 seeds, 3 viscosities)
python analisis_burgers.py      # reads burgers_results.json + ref_burgers -> out_bg/ (Fig. 15, Table 5)
```

The provided `steady2d_*.json`, `multifreq_results.json` and `burgers_results.json`
reproduce these figures directly; rerun the `block_*` scripts only to regenerate them.

## Retraining from scratch (optional)

The JSON files provided reproduce the figures exactly. To regenerate them, note
that each script trains every configuration over seeds 0–4:

```bash
python block_steady.py      # -> steady_*.json    (architecture, activation, Fourier)
python block2_seeds.py      # -> advpura_*.json   (advection,  nu = 0)
python block3_advdiff.py    # -> advdiff_*.json   (advection-diffusion, nu = 0.003)
```

The seeds are fixed (0–4), so retrained results are reproducible up to
backend-level floating-point nondeterminism.

## Citation

If you use this code, please cite the paper and this archived repository,
https://doi.org/10.5281/zenodo.21950119.

## License

Released under the MIT License. See [LICENSE](LICENSE).
