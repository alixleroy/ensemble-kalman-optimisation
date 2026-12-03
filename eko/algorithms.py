"""EKI, EKO, Reset EKO and DEKI for the linear problem min 0.5||G u - tilde_z||^2."""
import numpy as np
from numpy.linalg import solve


def cov_stats(dU, G):
    """[tr C, effective rank, ||C||_F, ||G C G^T||_op^2] with C = dU dU^T / (J-1)."""
    J = dU.shape[1]
    C = dU @ dU.T / (J - 1.)
    tr, fro = np.trace(C), np.linalg.norm(C, 'fro')
    return [tr, tr**2 / fro**2, fro, np.linalg.norm(G @ C @ G.T, 2)**2]


def eki(U0, Nstep, G, h, tilde_z):
    """EKI with stepsize h / max_j ||u_j - u_mean||^2/(J-1). Returns loss of the mean and covariance stats."""
    U = U0.copy()
    J = U.shape[1]
    alpha = np.sqrt(h / (J - 1))
    loss, Cinfo = np.zeros(Nstep), np.zeros((Nstep, 4))
    for n in range(Nstep):
        u_mean = U.mean(axis=1)
        dU = U - u_mean[:, None]
        GdU = G @ dU
        innov = tilde_z[:, None] - G @ U
        x = solve(np.eye(J) + alpha**2 * GdU.T @ GdU, alpha * GdU.T @ innov)
        z_wb = innov - alpha * GdU @ x      # = (I_m + a^2 Y Y^T)^{-1} innov by Woodbury (see eko)
        hn = h / (np.max(np.sum(dU**2, axis=0)) / (J - 1) + 1e-12)
        U = U + hn / (J - 1) * (dU @ GdU.T @ z_wb)

        C = dU @ dU.T / (J - 1.)
        tr, fro = np.trace(C), np.linalg.norm(C, 'fro')
        Cinfo[n] = [tr, tr**2 / fro**2, fro, np.linalg.eigvalsh(C)[-1]]
        loss[n] = 0.5 * np.linalg.norm(G @ u_mean - tilde_z)**2
    return loss, Cinfo


def project_ball(U, G, R):
    """Pull every particle into the ball ||G(u - u_0)|| <= R around the anchor u_0 = U[:, 0]."""
    Z = U - U[:, [0]]
    norms = np.linalg.norm(G @ Z, axis=0)
    out = norms > R
    Z[:, out] *= R / norms[out]
    Z[:, 0] = 0.
    return U[:, [0]] + Z


def eko(U0, Nstep, G, h, tilde_z, sigma2, R, ai_dirs=0, cov_info=True):
    """
    EKO: Kalman step, projection on the ball of radius R around the anchor, noise N(0, sigma2 I)
    on all particles but the anchor. ai_dirs > 0: particles 2..ai_dirs+1 are instead moved along
    the last anchor steps ("partial AI noise", Fig. 6). Returns anchor loss and covariance stats.

    Kalman step in ensemble space. With Y = G dU, a^2 = h/(J-1), C^uz = dU Y^T/(J-1), C^zz = Y Y^T/(J-1),
        u_j <- u_j + h C^uz (I_m + h C^zz)^{-1} (tilde_z - G u_j)
             = u_j + a^2 dU Y^T (I_m + a^2 Y Y^T)^{-1} innov_j.
    Woodbury: (I_m + a^2 Y Y^T)^{-1} = I_m - a Y (I_J + a^2 Y^T Y)^{-1} a Y^T, which gives the
    push-through identity Y^T (I_m + a^2 Y Y^T)^{-1} = (I_J + a^2 Y^T Y)^{-1} Y^T, so
        u_j <- u_j + a dU x_j,   x_j = (I_J + a^2 Y^T Y)^{-1} a Y^T innov_j.
    Only a J x J system is solved (m = dy + n >> J), and the step needs no m x m matrix.
    """
    U = U0.copy()
    d, J = U.shape
    s = np.sqrt(sigma2)
    alpha = np.sqrt(h / (J - 1.))
    loss, Cinfo = np.zeros(Nstep), np.zeros((Nstep, 4))
    hist = []                                       # past anchors, most recent first
    for n in range(Nstep):
        dU = U - U.mean(axis=1, keepdims=True)
        GdU = G @ dU

        noise = s * np.random.normal(0.0, 1.0, (d, J))
        noise[:, 0] = 0.
        if ai_dirs:
            xs = [U[:, 0].copy()] + hist
            for j in range(min(n, ai_dirs)):
                dj = xs[j] - xs[j + 1]
                noise[:, j + 1] = s * np.random.normal() / max(np.linalg.norm(G @ dj), 1e-14) * dj
            hist = xs[:ai_dirs]

        innov = tilde_z[:, None] - G @ U
        x = solve(np.eye(J) + alpha**2 * GdU.T @ GdU, alpha * GdU.T @ innov)   # J x J (see docstring)
        U = project_ball(U + alpha * dU @ x, G, R) + noise

        if cov_info:
            Cinfo[n] = cov_stats(dU, G)
        loss[n] = 0.5 * np.linalg.norm(G @ U[:, 0] - tilde_z)**2
    return loss, Cinfo


def eko_reset(U0, Nstep, G, h, tilde_z, sigma):
    """Limit R -> 0 of EKO: only the anchor moves, the other particles are reset to anchor + sigma xi."""
    U = U0.copy()
    d, J = U.shape
    alpha = np.sqrt(h / (J - 1.))
    loss = np.zeros(Nstep)
    for n in range(Nstep):
        dU = U - U.mean(axis=1, keepdims=True)
        GdU = G @ dU
        noise = sigma * np.random.normal(0., 1., (d, J))
        noise[:, 0] = 0.
        innov = tilde_z - G @ U[:, 0]
        x = solve(np.eye(J) + alpha**2 * GdU.T @ GdU, alpha * GdU.T @ innov)
        U = (U[:, 0] + alpha * dU @ x)[:, None] + noise   # Kalman step of the anchor (Woodbury, see eko)
        loss[n] = 0.5 * np.linalg.norm(G @ U[:, 0] - tilde_z)**2
    return loss


def eko_unprojected(U0, Nstep, G, h, tilde_z, sigma):
    """Limit R -> inf of EKO: Kalman step and noise sigma xi on all particles but the anchor, no projection."""
    U = U0.copy()
    d, J = U.shape
    alpha = np.sqrt(h / (J - 1.))
    loss = np.zeros(Nstep)
    for n in range(Nstep):
        dU = U - U.mean(axis=1, keepdims=True)
        GdU = G @ dU
        noise = sigma * np.random.normal(0., 1., (d, J))
        noise[:, 0] = 0.
        innov = tilde_z[:, None] - G @ U
        x = solve(np.eye(J) + alpha**2 * GdU.T @ GdU, alpha * GdU.T @ innov)   # Woodbury, see eko
        U = U + alpha * dU @ x + noise
        loss[n] = 0.5 * np.linalg.norm(G @ U[:, 0] - tilde_z)**2
    return loss


def deki(U0, Nstep, G, mu, tilde_z, keep=0.5, theta=None):
    """
    Dropout Ensemble Kalman Inversion (DEKI).

    Reference:
        S. Liu, S. Reich, and X. T. Tong,
        "Dropout Ensemble Kalman Inversion for High Dimensional
        Inverse Problems",
        SIAM Journal on Numerical Analysis.
        https://doi.org/10.1137/23M159860X

    This Python implementation is adapted from the original MATLAB
    code kindly provided by the authors.

    The adaptation includes a few numerical modifications to improve
    convergence and numerical stability in our experiments:

        - Direct normalisation of the ensemble deviations.
        - Ensemble-space update using the Woodbury identity.
        - Empirical adjustment of the deviation-to-mean stepsize ratio.

    Python adaptation by Alix Leroy for the numerical experiments in:

        "Ensemble Kalman Optimisation:
        Breaking the Subspace Property by Randomisation."

    We gratefully acknowledge the original authors for sharing
    their implementation.
    """
    theta = 0.1 * mu if theta is None else theta
    u = U0.mean(axis=1)
    dU = U0 - u[:, None]
    d, J = dU.shape
    log_s = 0.0
    loss, Cinfo = np.zeros(Nstep), np.zeros((Nstep, 4))
    alpha = np.sqrt(mu / (J - 1.0))
    for n in range(Nstep):
        Cnorm = np.max(np.sum(dU**2, axis=0)) / (J - 1)
        dU /= np.sqrt(Cnorm)
        log_s += 0.5 * np.log(Cnorm)

        dU_ = np.random.binomial(1, keep, size=(d, 1)) * dU
        Y, Y_ = G @ dU, G @ dU_
        r = G @ u - tilde_z
        x = solve(np.eye(J) + alpha**2 * Y_.T @ Y_, alpha * Y_.T @ r)
        u = u - mu / (J - 1.0) * (dU_ @ (Y_.T @ (r - alpha * Y_ @ x)))     # Woodbury, see eko
        dU = solve(np.eye(J) + theta / (J - 1.0) * Y.T @ Y, dU.T).T        # = dU (I_J + theta/(J-1) Y^T Y)^{-1}

        eigK = np.linalg.eigvalsh(dU.T @ dU / (J - 1))
        scale, tr, fro = np.exp(2 * log_s), eigK.sum(), np.linalg.norm(eigK)
        Cinfo[n] = [scale * tr, tr**2 / fro**2, scale * fro, scale * eigK[-1]]
        loss[n] = 0.5 * np.linalg.norm(G @ u - tilde_z)**2
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(dU))):
            loss[n:] = np.nan
            break
    return loss, Cinfo
