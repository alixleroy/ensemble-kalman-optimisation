"""Fig. 2: EKO rate over a stepsize x noise sweep, R = 10."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, pmap, fit_rate, sci_label, legend_right, COLORS, MARKERS, LINESTYLES
from eko.linear_problem import set_up_pb
from eko.algorithms import eko
import numpy as np
import matplotlib.pyplot as plt

J, dy, d = 20, 50, 120
Nstep, run, R = 2000, 10, 10
G, tilde_z, u_map, l_opt, lam = set_up_pb(100., dy, d)
np.random.seed(42)
U0 = np.tile((u_map + 0.5 * np.random.randn(d))[:, None], (1, J))   # warm start

h_list = np.geomspace(2.31e2, 2.31e6, num=10)
sigma_list = np.geomspace(1e-2, 1e2, num=10)


def simulate(task):
    i, j, r = task
    np.random.seed(10000 * i + 100 * j + r)
    loss, _ = eko(U0, Nstep, G, h_list[i], tilde_z, sigma_list[j]**2, R, cov_info=False)
    return (loss - l_opt) / l_opt


def compute():
    tasks = [(i, j, r) for i in range(len(h_list)) for j in range(len(sigma_list)) for r in range(run)]
    loss = np.array(pmap(simulate, tasks)).reshape(len(h_list), len(sigma_list), run, Nstep)
    return dict(rates=np.array([[fit_rate(loss[i, j].mean(0))[0] for j in range(len(sigma_list))]
                                for i in range(len(h_list))]))


folder = out_dir("fig2")
rates = cached(os.path.join(folder, "results.npz"), compute)["rates"]


def style(ax, xlabel):
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel("Convergence rate", fontsize=16)
    ax.set_title(rf"$R = {R:g}$", fontsize=14)
    ax.tick_params(axis="both", which="both", labelsize=12)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6)
    legend_right(ax)


# (a) rate against sigma^2 h, markers coloured by h
fig, ax = plt.subplots(figsize=(7, 5))
prod = (sigma_list[None, :]**2 * h_list[:, None]).ravel()
order = np.argsort(prod)
ax.loglog(prod[order], rates.ravel()[order], color="k", linewidth=1.5, zorder=0)
for i, h in enumerate(h_list):
    ax.loglog(sigma_list**2 * h, rates[i], marker=MARKERS[i % 7], linestyle="none",
              color=COLORS[i], markersize=7, label=rf"$h = {sci_label(h)}$")
style(ax, r"$\sigma^2 h$")
save(fig, folder, "rates_vs_sigma2h.pdf")

# (b) rate against h, one curve per sigma
fig, ax = plt.subplots(figsize=(7, 5))
for j, s in enumerate(sigma_list):
    ax.loglog(h_list, rates[:, j], marker=MARKERS[j % 7], linestyle=LINESTYLES[j % 4], color=COLORS[j],
              linewidth=2, markersize=6, label=rf"$\sigma = {sci_label(s)}$")
style(ax, r"$h$")
save(fig, folder, "rates_vs_h_per_sigma.pdf")
