"""Fig. 5: DEKI rate over (mu, theta/mu, keep probability), n = 120, J = 20, Gamma = 10 I."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, pmap, fit_rate
from eko.linear_problem import set_up_pb
from eko.algorithms import deki
import itertools
import numpy as np
import matplotlib.pyplot as plt

J, dy, d, gamma = 20, 50, 120, 0.1
Nstep, run = 2000, 10
G, tilde_z, u_map, l_opt, lam = set_up_pb(10., dy, d)
L = np.linalg.norm(G, 2)**2
np.random.seed(0)
U0 = gamma * np.random.randn(d, J)

mu_fac = np.array([0.25, 1., 4, 16., 32., 100, 1e4, 1e5, 1e6, 1e7])   # mu * L
theta_rat = np.array([0.001, 0.01, 0.05, 0.1, 0.3])                    # theta / mu
keep_lst = np.array([0.2, 0.35, 0.5, 0.7, 0.9])                        # keep probability
shape = (len(mu_fac), len(theta_rat), len(keep_lst))


def simulate(task):
    i, j, k, r = task
    mu = mu_fac[i] / L
    np.random.seed(r)
    with np.errstate(all="ignore"):
        loss, _ = deki(U0, Nstep, G, mu, tilde_z, keep=keep_lst[k], theta=theta_rat[j] * mu)
    return (loss - l_opt) / l_opt


def compute():
    tasks = [idx + (r,) for idx in itertools.product(*map(range, shape)) for r in range(run)]
    loss = np.array(pmap(simulate, tasks)).reshape(shape + (run, Nstep))
    mean = loss.mean(axis=3)
    rate = np.array([fit_rate(y)[0] if np.all(np.isfinite(y)) else np.nan
                     for y in mean.reshape(-1, Nstep)]).reshape(shape)
    return dict(rate=rate)


folder = out_dir("fig5")
rate = cached(os.path.join(folder, "results.npz"), compute)["rate"]

fig, axs = plt.subplots(2, 2, figsize=(8, 7), constrained_layout=True, sharex=True, sharey=True)
pos = rate[np.isfinite(rate) & (rate > 0)]
norm = plt.matplotlib.colors.LogNorm(vmin=pos.min(), vmax=pos.max())
for t, ax in zip([0.001, 0.01, 0.1, 0.3], axs.flat):
    j = list(theta_rat).index(t)
    im = ax.imshow(rate[:, j, :], origin="lower", aspect="auto", cmap="viridis", norm=norm)
    ax.set_xticks(range(len(keep_lst)), [f"{v:g}" for v in keep_lst])
    ax.set_yticks(range(len(mu_fac)), [f"{v:g}" for v in mu_fac])
    ax.set_title(rf"$\theta_{{\mathrm{{DEKI}}}}/\mu_{{\mathrm{{DEKI}}}} = {t:g}$")
    for (a, b), v in np.ndenumerate(rate[:, j, :]):
        ax.text(b, a, "div" if np.isnan(v) else "no conv" if v <= 0 else f"{v:.1e}",
                ha="center", va="center", fontsize=6, color="w")
for ax in axs[1, :]:
    ax.set_xlabel(r"$\lambda_{\mathrm{DEKI}}$ (keep probability)")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\mu_{\mathrm{DEKI}} L$")
fig.colorbar(im, ax=axs, label="DEKI decay rate")
save(fig, folder, "DEKI_rate_sweep.pdf")
