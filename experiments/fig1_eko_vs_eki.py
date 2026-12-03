"""Fig. 1: EKO vs EKI on the small linear transport problem."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, band, pmap, PAPER_RC
from eko.linear_problem import set_up_pb, best_in_subspace
from eko.algorithms import eki, eko
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update(PAPER_RC)

J, dy, d, gamma = 10, 8, 20, 0.1
Nstep, run = 100000, 10
G, tilde_z, u_map, l_opt, lam = set_up_pb(50., dy, d)
np.random.seed(0)
U0 = gamma * np.random.randn(d, J)

h = 0.25 / np.linalg.norm(G, 2)**2
sigma2 = 0.3**2
sv = np.linalg.svd(G, compute_uv=False)
lmin, lmax = sv.min(), sv.max()
R = d * lmin * sigma2**2 / 4.
c0 = 1.0 - 1.0 / J
a = lmin * c0 * sigma2
S = 4.0 * (R**4 + lmax**2 * (d**2 + 2. * d) * sigma2**2 + 4.0 * lmax * d * c0 * R**2 * sigma2)
q_pred = 1.0 - 2.0 * h * a**2 / (a + 2.0 * h * S)      # predicted contraction factor
print(f"h={h:.3g}  sigma^2={sigma2:.3g}  R={R:.3g}  lam={lam:.3g}  predicted rate={-np.log(q_pred):.3e}")


def run_eko(i):
    np.random.seed(i)
    lo, C = eko(U0, Nstep, G, h, tilde_z, sigma2, R)
    return lo, C[:, 2], C[:, 3]


def compute():
    lo_eki, C_eki = eki(U0, Nstep, G, h, tilde_z)
    lo, fro, op = map(np.array, zip(*pmap(run_eko, range(run))))
    return dict(loss_eki=lo_eki, fro_eki=C_eki[:, 2], loss_eko=lo, fro_eko=fro, op_eko=op)


folder = out_dir("fig1")
res = cached(os.path.join(folder, "results.npz"), compute)
c_eki, c_eko, c_op = "#2380c2", "#d62728", "#ff7f0e"

# (a) normalised observation loss
fig, ax = plt.subplots(figsize=(7, 5))
nl_eki = (res["loss_eki"] - l_opt) / l_opt
nl_eko = (res["loss_eko"] - l_opt) / l_opt
band(ax, nl_eki, 0 * nl_eki, "EKI", c_eki, "Normalised observation loss")
band(ax, nl_eko.mean(0), nl_eko.std(0), "EKO", c_eko, "Normalised observation loss")
k = np.arange(1, Nstep + 1)
ax.semilogy(k, nl_eko.mean(0)[0] * q_pred**(k - 1), "--", color=c_eko, alpha=0.6, linewidth=2,
            label=f"Predicted rate ≈ {-np.log(q_pred):.2e}")
J_sub = 0.5 * np.linalg.norm(G @ best_in_subspace(G, tilde_z, U0) - tilde_z)**2
ax.axhline((J_sub - l_opt) / l_opt, color="k", alpha=0.8, linestyle="-.", linewidth=1.5, zorder=5,
           label="EKI subspace limit")
ax.legend()
plt.tight_layout()
save(fig, folder, "error_observation_space_EKO.pdf")

# (b) covariance norms and bounds
fig, ax = plt.subplots(figsize=(7, 5))
band(ax, res["fro_eki"], 0 * res["fro_eki"], r"EKI $\|C\|_F$", c_eki, "Covariance norm", lw=2.0)
band(ax, res["fro_eko"].mean(0), res["fro_eko"].std(0), r"EKO $\|C\|_F$", c_eko, "Covariance norm", lw=2.0)
band(ax, res["op_eko"].mean(0), res["op_eko"].std(0), r"EKO $\|BCB^\top\|_{\mathrm{op}}^2$", c_op,
     "Covariance norm", lw=2.0)
ax.axhline(np.sqrt(d) * sigma2 * c0, color=c_eko, alpha=0.7, linestyle="--", label=r"Lower bound on $\|C\|_F$")
ax.axhline(S / 2.0, color=c_op, alpha=0.7, linestyle="--",
           label=r"Upper bound on $\mathbb{E}\|BCB^\top\|_{\mathrm{op}}^2$")
ax.legend(fontsize=12, frameon=True, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.tight_layout()
save(fig, folder, "Covariance_trace.pdf")
