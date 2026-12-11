#!/usr/bin/env python3
"""Faster drop-in replacements for the pose solver and blob extractor in fit_tetra_poses.

fit_tetra_poses.fit_pose uses scipy least_squares with numerical Jacobians. Here the 6-DoF reprojection problem (SO(3) increment + translation,
4 tetra corners, soft-L1 loss) is solved with an analytic Jacobian, either through scipy (make_fit_pose, "jac") or a small hand-written
Levenberg-Marquardt with iteratively reweighted least squares (make_fit_pose_lm). make_blobs_with_mass computes blob statistics with bincount
instead of scipy.ndimage reductions. patch()/unpatch() swap these into the fit_tetra_poses module in place.
"""
import numpy as np
from scipy.optimize import least_squares


def _skew(v):
    """Return the 3x3 skew-symmetric (cross-product) matrix of vector v."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _exp(w):
    """Rodrigues' formula: rotation matrix exp([w]x) for a rotation vector w, with a Taylor expansion for tiny angles."""
    th = np.sqrt(w @ w)
    K = _skew(w)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def _jl(w):
    """Left Jacobian of SO(3) at rotation vector w; maps an increment of w to the corresponding left-multiplied rotation perturbation."""
    th = np.sqrt(w @ w)
    K = _skew(w)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K + K @ K / 6.0
    return np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * K @ K


def make_fit_pose(fit):
    """Build a fit_pose(R, t, half, meas, wts) closure bound to `fit`'s camera model, using scipy least_squares with an analytic Jacobian.
    Same interface and result as fit_tetra_poses.fit_pose: returns refined R, t and per-corner pixel reprojection errors."""
    def fit_pose(R, t, half, meas, wts):
        """Refine (R, t) so the projected tetra corners match the 2D measurements `meas`, weighted by `wts`, with a robust soft-L1 loss.
        Parameters are a rotation-vector increment applied on the left of R and a translation increment."""
        # Corner offsets of the tetra in camera axes (vertices scaled by half-size, rotated by the current R); the pose increment rotates these about the tetra centre.
        Q = (R @ (half * fit.TETRA_VERTS).T).T
        sw = np.sqrt(wts)
        f, cx, cy = fit.F_PX, fit.CX - 0.5, fit.CY - 0.5
        cache = {}

        def corners(x):
            """Return (rotation E, camera-space corners) for increment x, memoised on the last x so resid and jac do not recompute it."""
            key = x.tobytes()
            if key not in cache:
                cache.clear()
                E = _exp(x[:3])
                cache[key] = (E, (Q @ E.T) + t + x[3:])
            return cache[key]

        def resid(x):
            """Weighted 2D reprojection residuals (8 values: u,v for each of 4 corners) for increment x."""
            _, P = corners(x)
            z = -P[:, 2]
            uv = np.stack([f * P[:, 0] / z + cx, -f * P[:, 1] / z + cy], 1)
            return ((uv - meas) * sw[:, None]).ravel()

        def jac(x):
            """Analytic Jacobian (8x6) of the residuals: pinhole projection derivative composed with the derivative of rotating the corners by E(w).
            Rotation columns use d(E q)/dw = -[E q]x * Jl(w); translation columns are the projection Jacobian itself."""
            E, P = corners(x)
            z = -P[:, 2]
            J = np.zeros((4, 2, 3))
            # Derivative of pixel (u, v) w.r.t. the 3D point: u = f*x/z + cx, v = -f*y/z + cy with z = -P_z (camera looks down -z).
            J[:, 0, 0] = f / z
            J[:, 0, 2] = f * P[:, 0] / z ** 2
            J[:, 1, 1] = -f / z
            J[:, 1, 2] = -f * P[:, 1] / z ** 2
            J *= sw[:, None, None]
            EQ = Q @ E.T
            Jl = _jl(x[:3])
            dw = np.stack([-_skew(p) @ Jl for p in EQ])
            out = np.empty((4, 2, 6))
            out[:, :, :3] = J @ dw
            out[:, :, 3:] = J
            return out.reshape(8, 6)

        # x_scale makes rotation (rad) and translation (camera units) comparable; soft_l1 downweights outlier blobs.
        sol = least_squares(resid, np.zeros(6), jac=jac, loss="soft_l1", f_scale=1.5,
                            x_scale=[0.05] * 3 + [0.01] * 3)
        # Compose the solved rotation increment on the left of the initial R.
        R_new = _exp(sol.x[:3]) @ R
        t_new = t + sol.x[3:]
        err = np.hypot(*(fit.project(fit.corners_of(R_new, t_new, half)) - meas).T)
        return R_new, t_new, err
    return fit_pose


def make_fit_pose_lm(fit, f_scale=1.5, max_iter=50):
    """Same fit_pose interface as make_fit_pose, but solved with a hand-written damped Gauss-Newton (LM) loop on the soft-L1 cost; no scipy call per fit."""
    xs = np.array([0.05] * 3 + [0.01] * 3)

    def fit_pose(R, t, half, meas, wts):
        """Robust LM solve of the same 6-parameter reprojection problem; returns refined R, t and per-corner pixel errors."""
        Q = (R @ (half * fit.TETRA_VERTS).T).T
        sw = np.sqrt(wts)[:, None]
        f, cx, cy = fit.F_PX, fit.CX - 0.5, fit.CY - 0.5

        def rj(x, need_j=True):
            """Return residuals (and, if need_j, the Jacobian scaled by x_scale) for the scaled parameter vector x."""
            E = _exp(x[:3]); EQ = Q @ E.T; P = EQ + t + x[3:]
            z = -P[:, 2]
            r = ((np.stack([f * P[:, 0] / z + cx, -f * P[:, 1] / z + cy], 1) - meas) * sw).ravel()
            if not need_j:
                return r, None
            Jp = np.zeros((4, 2, 3))
            Jp[:, 0, 0] = f / z; Jp[:, 0, 2] = f * P[:, 0] / z ** 2
            Jp[:, 1, 1] = -f / z; Jp[:, 1, 2] = -f * P[:, 1] / z ** 2
            Jp *= sw[:, :, None]
            Jl = _jl(x[:3])
            J = np.empty((4, 2, 6))
            J[:, :, :3] = Jp @ np.stack([-_skew(p) @ Jl for p in EQ]); J[:, :, 3:] = Jp
            return r, J.reshape(8, 6) * xs

        def cost(r):
            """Soft-L1 (pseudo-Huber) cost of residuals r with scale f_scale."""
            return f_scale ** 2 * np.sum(np.sqrt(1 + (r / f_scale) ** 2) - 1)

        # LM works in scaled coordinates u (x = xs * u); lam is the damping factor.
        u = np.zeros(6)
        r, J = rj(xs * u); c = cost(r); lam = 1e-3
        for _ in range(max_iter):
            # IRLS weights of the soft-L1 loss, giving the normal equations A du = -g.
            w = 1.0 / np.sqrt(1 + (r / f_scale) ** 2)
            A = J.T @ (w[:, None] * J); g = J.T @ (w * r)
            if np.max(np.abs(g)) < 1e-10:
                break
            while True:
                # Damped step; if the cost does not decrease, increase damping (lam *= 4) and retry.
                du = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
                r2, _ = rj(xs * (u + du), need_j=False); c2 = cost(r2)
                if c2 < c or lam > 1e8:
                    break
                lam *= 4
            if c2 >= c:
                break
            u += du; dc = c - c2; c = c2; lam = max(lam / 4, 1e-9)
            r, J = rj(xs * u)
            if dc < 1e-10 * max(c, 1e-12) or np.linalg.norm(du) < 1e-10 * (np.linalg.norm(u) + 1e-10):
                break
        x = xs * u
        R_new = _exp(x[:3]) @ R
        t_new = t + x[3:]
        err = np.hypot(*(fit.project(fit.corners_of(R_new, t_new, half)) - meas).T)
        return R_new, t_new, err
    return fit_pose


def make_blobs_with_mass(fit):
    """Return a faster blobs_with_mass(L, ...) that uses np.bincount instead of scipy.ndimage reductions."""
    from scipy.ndimage import label

    def blobs_with_mass(L, rel_thresh=0.25, min_px=4, max_blobs=8, abs_thresh=0.15):
        """Connected components of the thresholded hue map: returns (centroids (x, y), masses) of the heaviest blobs with at least min_px pixels."""
        if L.max() < abs_thresh:
            return np.zeros((0, 2)), np.zeros(0)
        m = L > max(rel_thresh * L.max(), abs_thresh)
        lab, k = label(m)
        if k == 0:
            return np.zeros((0, 2)), np.zeros(0)
        # Per-pixel label statistics via bincount: area, mass and mass-weighted x/y sums give each blob's centroid.
        ys, xs = np.nonzero(lab)
        lb = lab[ys, xs]; Lv = L[ys, xs].astype(np.float64)
        area = np.bincount(lb, minlength=k + 1)[1:]
        mass = np.bincount(lb, Lv, minlength=k + 1)[1:]
        my = np.bincount(lb, Lv * ys, minlength=k + 1)[1:]
        mx = np.bincount(lb, Lv * xs, minlength=k + 1)[1:]
        keep = [i for i in np.argsort(-mass) if area[i] >= min_px][:max_blobs]
        return (np.array([[mx[i] / mass[i], my[i] / mass[i]] for i in keep]).reshape(-1, 2),
                np.array([mass[i] for i in keep]))
    return blobs_with_mass


def patch(fit, solver="jac", blobs=False):
    """Replace fit.fit_pose (analytic-Jacobian scipy or LM) and optionally fit.blobs_with_mass with the fast versions; originals are saved for unpatch()."""
    unpatch(fit)
    # Stash the originals on the module so unpatch() can restore them.
    fit.fit_pose_orig, fit.blobs_with_mass_orig = fit.fit_pose, fit.blobs_with_mass
    fit.fit_pose = make_fit_pose(fit) if solver == "jac" else make_fit_pose_lm(fit)
    if blobs:
        fit.blobs_with_mass = make_blobs_with_mass(fit)


def unpatch(fit):
    """Restore the original fit_pose and blobs_with_mass if patch() was applied."""
    if hasattr(fit, "fit_pose_orig"):
        fit.fit_pose, fit.blobs_with_mass = fit.fit_pose_orig, fit.blobs_with_mass_orig
        del fit.fit_pose_orig, fit.blobs_with_mass_orig
