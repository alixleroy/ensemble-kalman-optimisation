"""2D Darcy problem (Figs. 7-8): FEM forward map, KL prior, whitened Tikhonov formulation, EKI and EKO."""
import numpy as np
from numpy.linalg import solve
from scipy.linalg import eigh
from scipy.optimize import least_squares, brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def fem_prep(N, f):
    """P1 FEM on the unit square, N x N cells: sparse pattern, local stiffness, load vector, obs. indices."""
    h = 1.0 / N
    X = np.linspace(0, 1, N + 1)
    XX, YY = np.meshgrid(X, X)
    pos = np.vstack([XX.ravel(), YY.ravel()])
    n_node, n_ele = (N + 1)**2, 2 * N**2

    P1 = (np.arange(1, N + 1)[:, None] + (np.arange(N) * (N + 1))[None, :]).T.ravel()
    t = np.array([0, 1, N + 1])
    ele2node = np.vstack([P1[:, None] + t, P1[:, None] + N + 2 - t]) - 1
    orient = np.vstack([np.ones((N**2, 2)), -np.ones((N**2, 2))])

    p = np.arange(N + 1)
    idx_eff = (p[:, None] + p[None, :] * (N + 1))[1:-1, 1:-1].ravel()
    dis = N // 8
    p = np.arange(dis // 2, N, dis)
    idx_obs = (p[:, None] + p[None, :] * (N - 1)).ravel()

    # 7-point quadrature on the reference triangle
    s15 = np.sqrt(15)
    qx = np.array([1/3, (6+s15)/21, (9-2*s15)/21, (6+s15)/21, (6-s15)/21, (9+2*s15)/21, (6-s15)/21])
    qy = np.array([1/3, (6+s15)/21, (6+s15)/21, (9-2*s15)/21, (6-s15)/21, (6-s15)/21, (9+2*s15)/21])
    qw = np.array([9/80, *[(155+s15)/2400]*3, *[(155-s15)/2400]*3])
    Q = np.vstack([qx, qy])
    phi = np.vstack([1 - Q[0] - Q[1], Q[0], Q[1]])

    aloc = (0.5 * np.array([[2, -1, -1], [-1, 1, 0], [-1, 0, 1]])).ravel()
    Ki = np.tile(ele2node, (1, 3)).ravel()
    Kj = np.repeat(ele2node, 3, axis=1).ravel()

    F = np.zeros(n_node)
    for n in range(n_ele):
        idx = ele2node[n]
        Xq = pos[:, idx[0]][:, None] + h * orient[n][:, None] * Q
        F[idx] += np.sum(qw * phi * f(Xq), axis=1)
    F = F[idx_eff] / N**2
    return n_ele, n_node, Ki, Kj, aloc, F, idx_eff, idx_obs


def kl_prior(N, dmin, sigma, lx, ly, eps):
    """Truncated KL basis of a separable Gaussian covariance, keeping (1 - eps) of the variance."""
    p = np.linspace(0.5 / N, 1 - 0.5 / N, N)
    Lx, Ux = eigh(np.exp(-0.5 * (p[:, None] - p[None, :])**2 / lx**2))
    Ly, Uy = eigh(np.exp(-0.5 * (p[:, None] - p[None, :])**2 / ly**2))
    Lx, Ux, Ly, Uy = Lx[::-1], Ux[:, ::-1], Ly[::-1], Uy[:, ::-1]
    D_full = np.kron(Ly, Lx)
    order = np.argsort(D_full)[::-1]
    frac = np.cumsum(D_full[order]) / D_full.sum()
    d = max(dmin, int(np.argmax(frac >= 1 - eps)) + 1)
    D, order = D_full[order[:d]], order[:d]
    basis = np.column_stack([sigma * N * np.sqrt(D[i]) * np.kron(Uy[:, order[i] // N], Ux[:, order[i] % N])
                             for i in range(d)])
    return basis, d


def map_estimate(fwd_reg, tilde_z, x0):
    return least_squares(lambda v: fwd_reg(v) - tilde_z, x0, method="lm",
                         xtol=1e-15, ftol=1e-15, gtol=1e-15).x


def discrepancy_lambda(fwd, y, d, sigma, eps_noise, lam_min=1e-6, lam_max=1e6, xtol=1e-2):
    """lam such that ||fwd(u_MAP) - y||^2 / eps_noise^2 = dy."""
    dy = y.shape[0]
    tz = np.concatenate([y / eps_noise, np.zeros(d)])
    state = {"u": np.zeros(d)}

    def J_data(log_lam):
        c = np.sqrt(10.0**log_lam) / sigma
        state["u"] = map_estimate(lambda X: np.concatenate([fwd(X) / eps_noise, c * X]), tz, state["u"])
        return np.linalg.norm(fwd(state["u"]) - y)**2 / eps_noise**2

    lo, hi = np.log10(lam_min), np.log10(lam_max)
    if J_data(lo) > dy or J_data(hi) < dy:
        raise ValueError("discrepancy target not bracketed")
    return 10.0**brentq(lambda t: J_data(t) - dy, lo, hi, xtol=xtol)


def set_up_darcy(N, dmin, sigma, lx, ly, eps, f, eps_noise, lam=None, lam_scale=1.0):
    """
    -div(exp(a) grad v) = f, v = 0 on the boundary, a = Phi u; v observed with noise eps_noise. Uses the global np.random state.
    Returns fwd_reg(u) = [fwd(u)/eps_noise; sqrt(lam)/sigma u], tilde_z, u_true, basis, d, u_map, l_opt, lam.
    """
    basis, d = kl_prior(N, dmin, sigma, lx, ly, eps)
    u_true = sigma * np.random.randn(d)
    n_ele, n_node, Ki, Kj, aloc, F, idx_eff, idx_obs = fem_prep(N, f)

    def fwd(u):
        kappa = np.exp(basis @ u)
        Kval = np.tile(aloc, n_ele) * np.repeat(np.concatenate([kappa, kappa]), 9)
        K = coo_matrix((Kval, (Ki, Kj)), shape=(n_node, n_node)).tocsc()
        return spsolve(K[idx_eff[:, None], idx_eff], F)[idx_obs]

    y = fwd(u_true)
    y = y + eps_noise * np.random.randn(y.shape[0])
    if lam is None:
        lam = discrepancy_lambda(fwd, y, d, sigma, eps_noise)
    lam = lam_scale * lam
    c = np.sqrt(lam) / sigma
    fwd_reg = lambda u: np.concatenate([fwd(u) / eps_noise, c * u])
    tilde_z = np.concatenate([y / eps_noise, np.zeros(d)])
    u_map = map_estimate(fwd_reg, tilde_z, np.zeros(d))
    l_opt = 0.5 * np.linalg.norm(fwd_reg(u_map) - tilde_z)**2
    return fwd_reg, tilde_z, u_true, basis, d, u_map, l_opt, lam


def _ensemble_out(fwd, U):
    return np.column_stack([fwd(U[:, j]) for j in range(U.shape[1])])


def eki_nl(U0, Nstep, fwd, h, tilde_z, u_map):
    """Tamed EKI. Returns loss of the mean, parameter error, tr C, final mean."""
    U = U0.copy()
    J = U.shape[1]
    loss, err, tr = np.zeros(Nstep), np.zeros(Nstep), np.zeros(Nstep)
    for n in range(Nstep):
        Y = _ensemble_out(fwd, U)
        dU = U - U.mean(axis=1, keepdims=True)
        dY = Y - Y.mean(axis=1, keepdims=True)
        denom = 1 + h * np.sum(dY * dY, axis=1) / (J - 1)
        U = U - h * dU @ (dY.T @ ((Y - tilde_z[:, None]) / denom[:, None])) / (J - 1)
        u_mean = U.mean(axis=1)
        err[n] = np.linalg.norm(u_mean - u_map)**2 / np.linalg.norm(u_map)**2
        loss[n] = 0.5 * np.linalg.norm(fwd(u_mean) - tilde_z)**2
        tr[n] = np.sum((U - u_mean[:, None])**2) / (J - 1)
        if np.any(np.isnan(U)):
            break
    return loss, err, tr, u_mean


def eko_nl(U0, Nstep, fwd, h, tilde_z, u_map, sigma2, R, sigma2_schedule=None, scale_h=False):
    """
    EKO for a nonlinear map; ball ||fwd(u_i) - fwd(u_0)|| <= R measured on the predicted outputs.
    sigma2_schedule(n): noise variance at step n; scale_h: keep h * sigma2 fixed.
    Returns anchor loss, parameter error, tr C, final anchor.
    """
    U = U0.copy()
    d, J = U.shape
    s, alpha = np.sqrt(sigma2), np.sqrt(h / (J - 1.))
    loss, err, tr = np.zeros(Nstep), np.zeros(Nstep), np.zeros(Nstep)
    for n in range(Nstep):
        dU = U - U.mean(axis=1, keepdims=True)
        Y = _ensemble_out(fwd, U)
        dY = Y - Y.mean(axis=1, keepdims=True)
        if sigma2_schedule is not None:
            s = np.sqrt(sigma2_schedule(n))
            if scale_h:
                alpha = np.sqrt(h * sigma2 / sigma2_schedule(n) / (J - 1.))
        noise = s * np.random.normal(0.0, 1.0, (d, J))
        noise[:, 0] = 0.0

        x = solve(np.eye(J) + alpha**2 * dY.T @ dY, alpha * dY.T @ (tilde_z[:, None] - Y))
        U = U + alpha * dU @ x
        Y_new = Y + alpha * dY @ x
        Z = U - U[:, [0]]
        norms = np.linalg.norm(Y_new - Y_new[:, [0]], axis=0)
        out = norms > R
        Z[:, out] *= R / norms[out]
        Z[:, 0] = 0.
        U = U[:, [0]] + Z + noise

        err[n] = np.linalg.norm(U[:, 0] - u_map)**2 / np.linalg.norm(u_map)**2
        tr[n] = np.sum(dU**2) / (J - 1.0)
        loss[n] = 0.5 * np.linalg.norm(fwd(U[:, 0]) - tilde_z)**2
    return loss, err, tr, U[:, 0].copy()
