"""Figs. 7-8: EKI vs EKO (constant noise, and sigma^2 -> 0 with h sigma^2 or h fixed) on the Darcy problem."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eko.utils import cached, out_dir, save, pmap, PAPER_RC
from eko.darcy import set_up_darcy, eki_nl, eko_nl
import numpy as np
import matplotlib.pyplot as plt

N, J, Nstep = 32, 15, 3000
gamma = 0.1                                   # scale of the initial ensemble
h_eki, h_eko, R_eko, sigma2_eko = 1e-5, 1., 100., 1e-3
sigma2_to0 = lambda n: max(sigma2_eko * 1e4**(-n / 1000), 1e-14)

METHODS = ["EKI", "EKO", "EKO noise 0", "EKO noise 0 h fixed"]
COLORS = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
LABELS = ["EKI", "EKO", r"EKO, $\sigma^2\to 0$, $h$ increasing ($h\,\sigma^2$ fixed)",
          r"EKO, $\sigma^2\to 0$, $h$ fixed"]
P = {}


def simulate(m):
    U0 = gamma * np.random.default_rng(0).standard_normal((P["d"], J))
    np.random.seed(1000 * m)
    if m == 0:
        return eki_nl(U0, Nstep, P["fwd"], h_eki, P["tilde_z"], P["u_map"])
    return eko_nl(U0, Nstep, P["fwd"], h_eko, P["tilde_z"], P["u_map"], sigma2_eko, R_eko,
                  sigma2_schedule=sigma2_to0 if m >= 2 else None, scale_h=(m == 2))


def compute():
    np.random.seed(42)
    f = lambda X: 13 * np.pi**2 * np.sin(2 * np.pi * X[0]) * np.sin(3 * np.pi * X[1])
    fwd, tilde_z, u_true, basis, d, u_map, l_opt, lam = set_up_darcy(
        N, dmin=10, sigma=0.1, lx=0.1, ly=0.05, eps=1e-3, f=f, eps_noise=1e-3, lam_scale=10.)
    print(f"d = {d}, lam = {lam:.4g}, l_opt = {l_opt:.4g}")
    P.update(fwd=fwd, tilde_z=tilde_z, u_map=u_map, d=d)
    out = pmap(simulate, range(4))
    return dict(loss=np.array([o[0] for o in out]), err=np.array([o[1] for o in out]),
                tr=np.array([o[2] for o in out]), fields=np.array([basis @ o[3] for o in out]),
                field_map=basis @ u_map, field_true=basis @ u_true, l_opt=l_opt)


folder = out_dir("fig7_8")
res = cached(os.path.join(folder, "results.npz"), compute)
iters = np.arange(1, Nstep + 1)[::10]


def curves(data, ylabel, title, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    for y, c, lab in zip(data, COLORS, LABELS):
        ax.semilogy(iters, y[::10], color=c, linewidth=2.5, label=lab)
    ax.set_xlabel("Iteration index", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=13)
    if title:
        ax.set_title(title, fontsize=13)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax.legend(fontsize=12)
    plt.tight_layout()
    save(fig, folder, fname)


# Fig. 7
curves(res["err"], r"$\|u - u_{\rm MAP}\|^2 \,/\, \|u_{\rm MAP}\|^2$", "Parameter error — Darcy problem",
       "param_error.pdf")
curves((res["loss"] - res["l_opt"]) / res["l_opt"], "Normalised observation loss",
       None, "obs_loss.pdf")
curves(res["tr"], r"$\mathrm{tr}(\widehat{C})$", None, "cov_trace.pdf")

# Fig. 8: a(x) reconstructions (rows: EKO variants; columns: field, - MAP, - truth)
plt.rcParams.update(PAPER_RC)
fmap, ftrue, recs = res["field_map"], res["field_true"], res["fields"][1:]
names = [r"EKO, constant $\sigma^2$", r"EKO, $\sigma^2\to 0$, $h\,\sigma^2$ fixed", r"EKO, $\sigma^2\to 0$, $h$ fixed"]
row_labels = ["EKO\nconstant $\\sigma^2$", "EKO, $\\sigma^2\\to 0$\n$h\\,\\sigma^2$ fixed", "EKO, $\\sigma^2\\to 0$\n$h$ fixed"]
col_titles = ["Reconstruction $a$", "Reconstruction $-$ MAP", "Reconstruction $-$ truth"]
FS_COL, FS_ROW, FS_ERR, FS_TICK = 24, 22, 18, 16
vmin, vmax = min(f.min() for f in [*recs, fmap, ftrue]), max(f.max() for f in [*recs, fmap, ftrue])
etrue = max(np.abs(f - ftrue).max() for f in recs)
fig, axs = plt.subplots(3, 3, figsize=(17, 14))
for r, (f, lab) in enumerate(zip(recs, row_labels)):
    emap = np.abs(f - fmap).max()
    rel = lambda g: np.linalg.norm(f - g) / np.linalg.norm(g)
    panels = [(f, "viridis", vmin, vmax, None),
              (f - fmap, "RdBu_r", -emap, emap, f"rel. error {rel(fmap):.1e}"),
              (f - ftrue, "RdBu_r", -etrue, etrue, f"rel. error {rel(ftrue):.2f}")]
    for c, (img, cmap, lo, hi, err) in enumerate(panels):
        ax = axs[r, c]
        im = ax.imshow(img.reshape(N, N), cmap=cmap, vmin=lo, vmax=hi)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(col_titles[c], fontsize=FS_COL, pad=14)
        if c == 0:
            ax.set_ylabel(lab, fontsize=FS_ROW, labelpad=12)
        if err:
            ax.set_xlabel(err, fontsize=FS_ERR)
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.ax.tick_params(labelsize=FS_TICK)
        if c == 1:
            cb.formatter.set_powerlimits((0, 0))
            cb.ax.yaxis.get_offset_text().set_fontsize(FS_TICK)
            cb.update_ticks()
plt.tight_layout()
save(fig, folder, "field_reconstruction.pdf")

panels = [(ftrue, r"$u^\dagger$ (truth)"), (fmap, r"$u_{\rm MAP}$"), (res["fields"][0], "EKI")] + list(zip(recs, names))
vmin, vmax = min(f.min() for f, _ in panels), max(f.max() for f, _ in panels)
fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
for ax, (f, title) in zip(axs.ravel(), panels):
    im = ax.imshow(f.reshape(N, N), cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=13)
    ax.axis("off")
fig.colorbar(im, ax=axs, shrink=0.8)
fig.suptitle(r"$a(x)$ — Darcy problem (run 0)", fontsize=14)
save(fig, folder, "fields_2x3.pdf")
