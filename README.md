# Ensemble Kalman Optimisation (EKO): code for the paper figures

Each script in `experiments/` reproduces one figure of the paper *Ensemble Kalman Optimisation: Breaking the Subspace Property by Randomisation* by Jonas Latz, Alix Leroy, Claudia Schillings and Simon Weissmann. Its PDFs go to `figures/<fig>/`.

| Script | Figure | Output files |
|---|---|---|
| `fig1_eko_vs_eki.py` | Fig. 1 | `error_observation_space_EKO.pdf`, `Covariance_trace.pdf` |
| `fig2_rate_vs_h_sigma.py` | Fig. 2 | `rates_vs_sigma2h.pdf`, `rates_vs_h_per_sigma.pdf` |
| `fig3_rate_vs_R_sigma.py` | Fig. 3 | `rates_vs_R_per_sigma.pdf`, `rates_vs_sigma_per_R.pdf` |
| `fig4_rate_vs_J_n.py` | Fig. 4 | `rates_per_J_vs_J.pdf`, `rho_vs_Jm1_over_n.pdf` |
| `fig5_deki_sweep.py` | Fig. 5 | `DEKI_rate_sweep.pdf` |
| `fig6_eko_vs_deki.py` | Fig. 6 | `error_observation_space_EKO_DEKI.pdf`, `Effective_rank_EKO_DEKI.pdf` |
| `fig7_8_darcy.py` | Figs. 7–8 | `obs_loss.pdf`, `param_error.pdf`, `cov_trace.pdf`, `field_reconstruction.pdf`, `fields_2x3.pdf` |

Library code is in `eko/`:

- `linear_problem.py`: the linear transport problem.
- `algorithms.py`: EKI, EKO, Reset EKO, unprojected EKO and DEKI.
- `darcy.py`: the Darcy problem, with EKI and EKO for it.
- `utils.py`: rate fit, parallel map and plotting helpers.

## Usage

```bash
pip install -r requirements.txt
python experiments/fig1_eko_vs_eki.py   # one figure
./run_all.sh                            # all figures
```

Each script saves its simulation output to `figures/<fig>/results.npz`. Add `--plot-only` to redraw a figure from that file without rerunning the simulation.

Independent runs are spread over `cpu_count - 2` processes. Set `EKO_WORKERS` to change the number. Every run uses a fixed seed, so results do not depend on the number of workers.

Approximate wall-clock times on 10 cores:

| Figure | Time |
|---|---|
| Figs. 1, 6 | about 1 min each |
| Fig. 2 | 2 min |
| Fig. 5 | 5 min |
| Figs. 7–8 | 35 min |
| Fig. 3 | 1.5 h |
| Fig. 4 | 5.5 h |

Tested with Python 3.12, NumPy 2.4, SciPy 1.17 and Matplotlib 3.10.
