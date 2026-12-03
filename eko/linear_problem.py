"""Whitened linear transport problem (Figs. 1-6)."""
import numpy as np


def discrepancy_lambda(A, y, R, sigma2, lam_min=1e-6, lam_max=1e8, n_iter=60):
    """lam such that ||A x_MAP - y||^2 / sigma2 = dy (bisection on log10 lam)."""
    dy = A.shape[0]
    AtA, Aty, RtR = A.T @ A / sigma2, A.T @ y / sigma2, R.T @ R

    def J_data(lam):
        x = np.linalg.solve(AtA + lam * RtR, Aty)
        return np.linalg.norm(A @ x - y)**2 / sigma2

    lo, hi = np.log10(lam_min), np.log10(lam_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if J_data(10**mid) < dy:
            lo = mid
        else:
            hi = mid
    return 10**mid


def set_up_pb(sigma2, dy, d, gamma=0.1, a0=0.2, lam=None, seed_problem=10, seed_observation=20):
    """
    Periodic linear transport on [0, 1], d grid points, dy observations with noise variance sigma2.
    Returns G = Sigma^{-1/2} [A; I], tilde_z = Sigma^{-1/2} [y; 0], u_map, l_opt, lam.
    """
    rng_pb = np.random.default_rng(seed_problem)
    rng_obs = np.random.default_rng(seed_observation)

    dx = 1 / d
    R = gamma * np.sqrt(dx) * np.eye(d)          # prior C0^{-1/2}
    u_true = rng_pb.multivariate_normal(np.zeros(d), np.linalg.inv(R.T @ R))

    # forward map: transport with speed a for T = 1, linear interpolation
    a = a0 + 0.8 * rng_pb.random()
    Xo0 = np.mod(np.linspace(1 / dy, 1, dy) - a, 1)
    left = np.floor(Xo0 / dx).astype(int)
    left[left == 0] = d - 1
    right = (left + 1) % d
    w = (Xo0 % dx) / dx
    A = np.zeros((dy, d))
    A[np.arange(dy), left] = 1 - w
    A[np.arange(dy), right] = w

    y = A @ u_true + np.sqrt(sigma2) * rng_obs.normal(size=dy)
    if lam is None:
        lam = discrepancy_lambda(A, y, R, sigma2)

    S = np.zeros((dy + d, dy + d))               # Sigma^{-1/2}
    S[:dy, :dy] = np.eye(dy) / np.sqrt(sigma2)
    S[dy:, dy:] = np.sqrt(lam) * R
    F = np.vstack([A, np.eye(d)])
    G = S @ F
    tilde_z = S @ np.concatenate([y, np.zeros(d)])
    u_map = np.linalg.solve(G.T @ G, G.T @ tilde_z)
    l_opt = 0.5 * np.linalg.norm(G @ u_map - tilde_z)**2
    return G, tilde_z, u_map, l_opt, lam


def best_in_subspace(G, tilde_z, U0):
    """Minimiser of 0.5||G u - tilde_z||^2 over the affine span of U0 (EKI limit)."""
    u_bar = U0.mean(axis=1)
    Us, S, _ = np.linalg.svd(U0 - u_bar[:, None], full_matrices=False)
    V = Us[:, S > 1e-10]
    alpha = np.linalg.lstsq(G @ V, tilde_z - G @ u_bar, rcond=None)[0]
    return u_bar + V @ alpha
