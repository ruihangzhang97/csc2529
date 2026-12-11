"""Temporal ("proxy point") trajectory metrics used by evaluation/evaluate.py.

A proxy point p0 is a fixed point in the object frame (here the mesh vertex centroid).
Pred and GT trajectories are compared through where p0 lands in the camera frame.
Positions are in meters; rotation errors in degrees. Abbreviations:
  ATE  absolute translation error of the proxy point per frame
  ARE  absolute rotation error per frame
  TVE  translational velocity error (difference of per-frame displacement vectors)
  RVE  rotational velocity error (angle between predicted and GT relative rotations)
"""
import numpy as np
from scipy.spatial.transform import Rotation


def project_point(pose, p0):
    """Transform object-frame point p0 into the camera frame using a 4x4 pose (R p0 + t)."""
    return pose[:3, :3] @ p0 + pose[:3, 3]


def rotation_error_deg(R_pred, R_gt):
    """Geodesic angle in degrees between two rotation matrices."""
    R_rel = R_pred.T @ R_gt
    trace = np.clip((np.trace(R_rel) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(trace))


def relative_rotation(R_curr, R_prev):
    """Rotation from the previous to the current frame: R_curr @ R_prev^T."""
    return R_curr @ R_prev.T


def rotation_to_angle(R):
    """Rotation angle in degrees of a single rotation matrix."""
    trace = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(trace))


def compute_proxy_metrics(pred_poses, gt_poses, p0, fps=30.0):
    """Compute per-frame ATE/ARE, per-step TVE/RVE, and end-of-sequence drift.

    Returns arrays 'ate' (m), 'are' (deg), 'tve' (m, length n-1), 'rve' (deg, length n-1) and
    scalar 'trans_drift' (final ATE as % of GT path length) and 'rot_drift' (final ARE in deg
    per meter of GT path length). `fps` is accepted but not used.
    """

    n = len(pred_poses)
    assert n == len(gt_poses), f"pred {n} vs gt {len(gt_poses)}"

    # Camera-frame trajectory of the proxy point under predicted and GT poses.
    p_pred = np.array([project_point(pred_poses[t], p0) for t in range(n)])
    p_gt = np.array([project_point(gt_poses[t], p0) for t in range(n)])

    # ATE: distance between predicted and GT proxy-point positions at each frame.
    ate = np.linalg.norm(p_pred - p_gt, axis=1)

    are = np.array(
        [
            rotation_error_deg(pred_poses[t][:3, :3], gt_poses[t][:3, :3])
            for t in range(n)
        ]
    )

    # Per-step displacement vectors; TVE is the norm of their difference.
    vel_pred = np.diff(p_pred, axis=0)
    vel_gt = np.diff(p_gt, axis=0)
    tve = np.linalg.norm(vel_pred - vel_gt, axis=1)

    # RVE: angle of (pred relative rotation)^T @ (GT relative rotation) for each consecutive pair.
    rve = []
    for t in range(1, n):
        R_rel_pred = relative_rotation(pred_poses[t][:3, :3], pred_poses[t - 1][:3, :3])
        R_rel_gt = relative_rotation(gt_poses[t][:3, :3], gt_poses[t - 1][:3, :3])
        R_diff = R_rel_pred.T @ R_rel_gt
        rve.append(rotation_to_angle(R_diff))
    rve = np.array(rve)

    # GT path length along the proxy trajectory (floored at 1e-6 to avoid division by zero);
    # the final ATE/ARE are normalized by it to give drift.
    gt_distances = np.cumsum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1))
    total_dist = gt_distances[-1] if gt_distances[-1] > 1e-6 else 1e-6
    trans_drift_pct = (ate[-1] / total_dist) * 100
    rot_drift_deg_per_m = are[-1] / total_dist

    return {
        "ate": ate,
        "are": are,
        "tve": tve,
        "rve": rve,
        "trans_drift": float(trans_drift_pct),
        "rot_drift": float(rot_drift_deg_per_m),
    }


def summarize_proxy_metrics(metrics):
    """Reduce per-frame arrays to scalar stats (ATE/TVE in mm, ARE/RVE in deg).

    Note: 'trans_drift' is multiplied by 1000 here, so it is the drift percentage times 1000
    (as implemented); 'rot_drift' is passed through in deg/m.
    """
    ate = metrics["ate"]
    are = metrics["are"]
    tve = metrics["tve"]
    rve = metrics["rve"]
    trans_drift = metrics["trans_drift"]
    rot_drift = metrics["rot_drift"]

    return {
        "ate_mean_mm": float(np.mean(ate) * 1000),
        "ate_median_mm": float(np.median(ate) * 1000),
        "ate_max_mm": float(np.max(ate) * 1000),
        "are_mean_deg": float(np.mean(are)),
        "are_median_deg": float(np.median(are)),
        "are_max_deg": float(np.max(are)),
        "tve_mean_mm": float(np.mean(tve) * 1000),
        "tve_median_mm": float(np.median(tve) * 1000),
        "rve_mean_deg": float(np.mean(rve)),
        "rve_median_deg": float(np.median(rve)),
        "trans_drift": float(trans_drift * 1000),
        "rot_drift": float(rot_drift),
    }


def evaluate_sequence(pred_poses, gt_poses, mesh_vertices, fps=30.0):
    """Evaluate one pose sequence against GT using the mesh vertex centroid as proxy point.

    Returns (summary dict, raw per-frame metrics dict).
    """
    p0 = mesh_vertices.mean(axis=0)
    metrics = compute_proxy_metrics(pred_poses, gt_poses, p0, fps)
    return summarize_proxy_metrics(metrics), metrics
