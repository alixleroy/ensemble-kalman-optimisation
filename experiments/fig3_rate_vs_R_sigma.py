"""Fig. 3: EKO rate over a radius x noise sweep, h = 0.25/L, with the limits R = 0 (Reset) and R = inf."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, pmap, fit_rate, sci_label, legend_right, COLORS, MARKERS, LINESTYLES
from eko.linear_problem import set_up_pb
from eko.algorithms import eko, eko_reset, eko_unprojected
import numpy as np
import matplotlib.pyplot as plt

J, dy, d = 20, 50, 120
Nstep, run = 10000, 10
G, tilde_z, u_map, l_opt, lam = set_up_pb(100., dy, d)
h = 0.25 / np.linalg.norm(G, 2)**2
np.random.seed(42)
u0 = u_map + 0.5 * np.random.randn(d)
U0 = np.tile(u0[:, None], (1, J))

sigma_list = np.array([5.71e-4, 2.86e-3, 5.71e-3, 5.71e-2, 5.71e-1, 2.86])
R_list = np.geomspace(1.01e-5, 1.01e2, num=15)
METHODS = ["eko", "np", "ml"]   # projected EKO, R = inf (no projection), R = 0 (Reset)


def simulate(task):
    method, i, j, r = task
    np.random.seed(100000 * METHODS.index(method) + 1000 * i + 50 * j + r)
    s = sigma_list[i]
    if method == "ml":
        loss = eko_reset(U0, Nstep, G, h, tilde_z, s)
    elif method == "np":
        loss = eko_unprojected(U0, Nstep, G, h, tilde_z, s)
    else:
        loss, _ = eko(U0, Nstep, G, h, tilde_z, s**2, R_list[j], cov_info=False)
    return fit_rate((loss - l_opt) / l_opt)[0]


def compute():
    nS, nR = len(sigma_list), len(R_list)
    tasks = ([("eko", i, j, r) for i in range(nS) for j in range(nR) for r in range(run)]
             + [(m, i, 0, r) for m in ("np", "ml") for i in range(nS) for r in range(run)])
    out = np.array(pmap(simulate, tasks))
    n = nS * nR * run
    return dict(rates=out[:n].reshape(nS, nR, run),
                rates_np=out[n:n + nS * run].reshape(nS, run),
                rates_ml=out[n + nS * run:].reshape(nS, run))


def gd_rate(s):
    """Fitted rate of GD with step h c0 s^2 from the same start (exact spectral formula)."""
    ev, V = np.linalg.eigh(G.T @ G)
    w = 0.5 * ev * (V.T @ (u0 - u_map))**2 / l_opt
    f = 1.0 - h * (1.0 - 1.0 / J) * s**2 * ev
    with np.errstate(over="ignore", invalid="ignore"):
        loss = (np.abs(f)[None, :]**(2 * np.arange(Nstep)[:, None]) * w).sum(axis=1)
    rate = fit_rate(loss)[0]
    return rate if rate > 0 else np.nan


folder = out_dir("fig3")
res = cached(os.path.join(folder, "results.npz"), compute)
mu, sd = np.nanmean(res["rates"], -1), np.nanstd(res["rates"], -1)
ref = {k: (np.nanmean(res[f"rates_{k}"], -1), np.nanstd(res[f"rates_{k}"], -1)) for k in ("np", "ml")}
REF_STYLE = {"np": ((0, (1, 1)), "x", 7, r"$R = \infty$ (non-projected)"),
             "ml": ((0, (4, 2)), "+", 9, r"$R = 0$ (Reset)")}

# (a) rate against R, one curve per sigma
fig, ax = plt.subplots(figsize=(7, 5))
for i, s in enumerate(sigma_list):
    col = COLORS[i]
    ax.loglog(R_list, mu[i], marker=MARKERS[i % 7], linestyle=LINESTYLES[i % 4], color=col,
              linewidth=2, markersize=6, label=rf"$\sigma = {sci_label(s, 1e-2)}$")
    ax.fill_between(R_list, np.maximum(mu[i] - sd[i], 1e-3 * mu[i]), mu[i] + sd[i], color=col, alpha=0.2, linewidth=0)
    for key, (ls, mk, ms, _) in REF_STYLE.items():
        m_, s_ = ref[key][0][i], ref[key][1][i]
        if np.isfinite(m_):
            ax.loglog(R_list, np.full(len(R_list), m_), color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=1.5)
            if s_ > 0:
                ax.axhspan(max(m_ - s_, 1e-3 * m_), m_ + s_, color=col, alpha=0.08, linewidth=0)
for s in sigma_list:
    ax.loglog(R_list, np.full(len(R_list), gd_rate(s)), color="0.5", linewidth=5, alpha=0.6, zorder=0)
ax.plot([], [], color="0.5", linewidth=5, alpha=0.6, label="GD (expected)")
for key, (ls, mk, ms, lab) in REF_STYLE.items():
    ax.plot([], [], color="k", linestyle=ls, marker=mk, markersize=ms if key == "ml" else None, label=lab)
ax.set_xlabel(r"$R$  (projection radius)", fontsize=16)
ax.set_ylabel("Convergence rate", fontsize=16)
ax.set_title(rf"$h = {h:.3g}$", fontsize=14)
ax.tick_params(axis="both", labelsize=12)
ax.yaxis.set_major_locator(plt.matplotlib.ticker.LogLocator(base=10, numticks=30))
ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.6)
legend_right(ax)
fig.subplots_adjust(right=0.75)
save(fig, folder, "rates_vs_R_per_sigma.pdf")

# (b) rate against sigma, one curve per R (every second R)
fig, ax = plt.subplots(figsize=(7, 5))
js = range(0, len(R_list), 2)
for c, j in enumerate(js):
    col = plt.cm.viridis(c / (len(js) - 1))
    ax.loglog(sigma_list, mu[:, j], marker=(MARKERS + ['<', '>'])[c], color=col, linewidth=2, markersize=6,
              label=rf"$R = {sci_label(R_list[j], 1e-2)}$")
    ax.fill_between(sigma_list, np.maximum(mu[:, j] - sd[:, j], 1e-3 * mu[:, j]), mu[:, j] + sd[:, j],
                    color=col, alpha=0.15, linewidth=0)
for key in ("ml", "np"):
    ls, mk, _, lab = REF_STYLE[key]
    ax.loglog(sigma_list, ref[key][0], color="k", linestyle=ls, marker=mk, markersize=9, linewidth=1.5, label=lab)
ax.set_xlabel(r"$\sigma$  (noise level)", fontsize=16)
ax.set_ylabel("Convergence rate", fontsize=16)
ax.set_title(rf"$h = {h:.3g}$", fontsize=14)
ax.tick_params(axis="both", labelsize=12)
ax.grid(True, which="major", linestyle="--", linewidth=0.6)
legend_right(ax)
fig.subplots_adjust(right=0.75)
save(fig, folder, "rates_vs_sigma_per_R.pdf")
