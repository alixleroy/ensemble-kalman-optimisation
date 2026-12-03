"""Fig. 4: EKO rate against ensemble size J and dimension n, h = 0.25/L, sigma = 30, R = 1000."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import PLOT_ONLY, cached, out_dir, save, pmap, fit_rate, legend_right, COLORS, MARKERS, LINESTYLES
from eko.linear_problem import set_up_pb
from eko.algorithms import eko
import numpy as np
import matplotlib.pyplot as plt

Jlist = [10, 20, 30, 50]
run = 10
sigma, R = 30., 1000.        # one pair for all (n, J), on the saturation plateau of the rate (Fig. 3)
# number of iterations per dimension n
NSTEP = {100: 500, 120: 600, 240: 1700, 360: 2900, 480: 4300, 600: 5600, 720: 7500,
         840: 9400, 960: 11400, 1080: 13000, 1200: 15500}
Dlist = list(NSTEP)
rate_of = lambda y: fit_rate(y, y_start=1e-6, floor=1e-11, min_points=5)[0]

pb = {}
for d in ([] if PLOT_ONLY else Dlist):
    G, tilde_z, u_map, l_opt, lam = set_up_pb(100., int(round(5 * d / 12)), d)
    np.random.seed(42)
    pb[d] = dict(G=G, tilde_z=tilde_z, l_opt=l_opt, h=0.25 / np.linalg.norm(G, 2)**2,
                 u0=u_map + 0.5 * np.random.randn(d))


def simulate(task):
    d, b, r = task
    P, Nstep, J = pb[d], NSTEP[d], Jlist[b]
    np.random.seed(1000 + r)
    loss, _ = eko(np.tile(P["u0"][:, None], (1, J)), Nstep, P["G"], P["h"], P["tilde_z"], sigma**2, R,
                  cov_info=False)
    return rate_of((loss - P["l_opt"]) / P["l_opt"])


def compute():
    tasks = [(d, b, r) for d in Dlist for b in range(len(Jlist)) for r in range(run)]
    return dict(rates_runs=np.array(pmap(simulate, tasks)).reshape(len(Dlist), len(Jlist), run))


folder = out_dir("fig4")
res = cached(os.path.join(folder, "results.npz"), compute)
mu, sd = np.nanmean(res["rates_runs"], -1), np.nanstd(res["rates_runs"], -1)
Jl, Dl = np.array(Jlist), np.array(Dlist)

# (a) rate / J against J, one curve per n
fig, ax = plt.subplots(figsize=(7, 5))
for a, d in enumerate(Dl):
    col = COLORS[a % 9]
    ax.loglog(Jl, mu[a] / Jl, marker=MARKERS[a % 7], linestyle=LINESTYLES[a % 4], color=col,
              linewidth=2, markersize=6, label=rf"$n = {d}$")
    ax.fill_between(Jl, (mu[a] - sd[a]) / Jl, (mu[a] + sd[a]) / Jl, color=col, alpha=0.2, linewidth=0)
ax.set_xticks(Jl)
ax.set_xticklabels([str(v) for v in Jl])
ax.minorticks_off()
ax.set_xlabel(r"$J$ (ensemble size)", fontsize=16)
ax.set_ylabel("Convergence rate / $J$", fontsize=16)
ax.tick_params(axis="both", labelsize=12)
ax.grid(True, which="both", linestyle="--", linewidth=0.6)
legend_right(ax)
fig.subplots_adjust(right=0.75)
save(fig, folder, "rates_per_J_vs_J.pdf")

# (b) rate against (J - 1) / n: colour = n, marker = J
fig, ax = plt.subplots(figsize=(7, 5))
for a, d in enumerate(Dl):
    col, x, ok = COLORS[a % 9], (Jl - 1) / d, np.isfinite(mu[a])
    ax.loglog(x[ok], mu[a, ok], color=col, linestyle=LINESTYLES[a % 4], linewidth=2, label=rf"$n = {d}$")
    ax.errorbar(x[ok], mu[a, ok], yerr=sd[a, ok], fmt="none", ecolor=col, capsize=3)
    for b in np.nonzero(ok)[0]:
        ax.loglog(x[b], mu[a, b], marker=MARKERS[b], color=col, markersize=7, linestyle="none")
X = (Jl[None, :] - 1) / Dl[:, None].astype(float)
ok = np.isfinite(mu)
xs = np.array([X[ok].min(), X[ok].max()])
ax.loglog(xs, 0.5 * mu.flat[np.argmin(np.where(ok, X, np.inf))] * xs / xs[0], color="k", linewidth=1.5,
          label=r"$\mathcal{O}\left(((J-1)/n)^{1}\right)$")
for b, J in enumerate(Jl):
    ax.plot([], [], marker=MARKERS[b], color="k", linestyle="none", label=rf"$J = {J}$")
ax.set_xlabel(r"$(J - 1) / n$", fontsize=16)
ax.set_ylabel(r"$\tilde\gamma$", fontsize=16)
ax.tick_params(axis="both", labelsize=12)
ax.grid(True, which="both", linestyle="--", linewidth=0.6)
legend_right(ax)
fig.subplots_adjust(right=0.75)
save(fig, folder, "rho_vs_Jm1_over_n.pdf")
