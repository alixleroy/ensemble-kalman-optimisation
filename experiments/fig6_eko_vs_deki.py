"""Fig. 6: saturated EKO vs tuned DEKI (Fig. 5) vs EKO with partial AI noise, n = 120, J = 20, Gamma = 10 I."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, pmap, fit_rate, band, PAPER_RC
from eko.linear_problem import set_up_pb, best_in_subspace
from eko.algorithms import eko, deki
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update(PAPER_RC)

J, dy, d, gamma = 20, 50, 120, 0.1
Nstep, run = 2000, 10
np.random.seed(0)
U0 = gamma * np.random.randn(d, J)
G, tilde_z, u_map, l_opt, lam = set_up_pb(10., dy, d)
L = np.linalg.norm(G, 2)**2

h_eko = 0.25 / L
sigma2_eko, R_eko = 743.**2, 2.3e4                         # on the saturation plateau of the rate (Fig. 3)
mu = 1e7 / L                                               # best DEKI parameters of Fig. 5
theta, keep = 1e-3 * mu, 0.2

METHODS = ["EKO", "DEKI", "EKO, partial AI noise"]
COLORS = ["#ff7f0e", "#d62728", "#2ca02c"]


def simulate(task):
    m, i = task
    np.random.seed(1000 * m + i)
    if m == 1:
        return deki(U0, Nstep, G, mu, tilde_z, keep=keep, theta=theta)
    return eko(U0, Nstep, G, h_eko, tilde_z, sigma2_eko, R_eko, ai_dirs=2 * (m == 2))


def compute():
    out = pmap(simulate, [(m, i) for m in range(3) for i in range(run)])
    loss = np.array([o[0] for o in out]).reshape(3, run, Nstep)
    er = np.array([o[1][:, 1] for o in out]).reshape(3, run, Nstep)
    return dict(loss=loss, eff_rank=er)


folder = out_dir("fig6")
res = cached(os.path.join(folder, "results.npz"), compute)
nl = (res["loss"].mean(1) - l_opt) / l_opt
nl_std = res["loss"].std(1) / l_opt
fits = [fit_rate(y) for y in nl]

# (a) normalised observation loss with fitted rates
fig, ax = plt.subplots(figsize=(7, 5))
for m, (M, c) in enumerate(zip(METHODS, COLORS)):
    band(ax, nl[m], nl_std[m], f"{M}, rate ≈ {fits[m][0]:.2e}", c, "Normalised observation loss", step=1)
for m, (rate, start, end, b) in enumerate(fits):
    if np.isfinite(rate):
        xs = np.arange(start, end)
        ax.semilogy(xs + 1, np.exp(b - rate * xs), ":", color="k", linewidth=1.5,
                    label="Exponential fit" if m == 0 else None)
J_sub = 0.5 * np.linalg.norm(G @ best_in_subspace(G, tilde_z, U0) - tilde_z)**2
ax.axhline((J_sub - l_opt) / l_opt, color="k", alpha=0.8, linestyle="-.", linewidth=1.5, zorder=5,
           label="EKI subspace limit")
ax.legend(fontsize=12, frameon=True)
plt.tight_layout()
save(fig, folder, "error_observation_space_EKO_DEKI.pdf")

# (b) effective rank of the ensemble covariance
fig, ax = plt.subplots(figsize=(7, 5))
for m, (M, c) in enumerate(zip(METHODS, COLORS)):
    band(ax, res["eff_rank"][m].mean(0), res["eff_rank"][m].std(0), M, c, "Effective rank", step=1, lw=2.0)
    ax.legend(fontsize=14, frameon=True)
plt.tight_layout()
save(fig, folder, "Effective_rank_EKO_DEKI.pdf")
