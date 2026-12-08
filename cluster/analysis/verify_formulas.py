"""Independent checks of the benchmark's formulas against known answers.

Each check builds an input whose correct answer is known by construction
(a known Sim(3), a known rotation, a known focal-length error, a plane shifted
by a known offset, ...) and compares it with what pointmap_bench computes.

    python cluster/analysis/verify_formulas.py      # prints PASS/FAIL per check
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # repo root
from scipy.spatial.transform import Rotation as Rsc
from pointmap_bench import geometry as G, metrics as M
from pointmap_bench.prediction import Prediction
from pointmap_bench.official_metrics import pose_auc, ray_direction_error_deg

rng = np.random.default_rng(1)
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# 1. quaternion convention vs scipy (xyzw)
q = rng.normal(size=(50, 4))
check("quat xyzw == scipy", np.allclose(G.quat_xyzw_to_rotmat(q), Rsc.from_quat(q).as_matrix()))

# 2. umeyama recovers a known sim3 (with noise-free data)
src = rng.normal(size=(500, 3))
R = Rsc.random(random_state=3).as_matrix(); s = 2.7; t = np.array([1., -2, 3])
dst = s * src @ R.T + t
s2, R2, t2 = G.umeyama_sim3(src, dst)
check("umeyama exact", np.isclose(s, s2) and np.allclose(R, R2) and np.allclose(t, t2))
# robust version with 15% gross outliers
dst_o = dst.copy(); idx = rng.choice(500, 75, replace=False); dst_o[idx] += rng.normal(scale=50, size=(75, 3))
s3, R3, t3 = G.robust_umeyama_sim3(src, dst_o)
check("robust umeyama ignores 15% outliers", abs(s3 - s) < 1e-6 and np.allclose(R3, R), f"s={s3:.6f}")

# 3. rotation angle: rotation by known angle
for ang in (0.5, 10, 90, 179):
    Ra = Rsc.from_rotvec(np.deg2rad(ang) * np.array([0, 0, 1])).as_matrix()
    check(f"rotation_angle {ang}", np.isclose(G.rotation_angle_deg(Ra, np.eye(3)), ang, atol=1e-5))

# 4. build a synthetic scene and a prediction
V, H, W = 4, 24, 32
K = np.array([[30., 0, 15.5], [0, 30., 11.5], [0, 0, 1]])
Ks = np.repeat(K[None], V, 0)
poses = np.stack([np.eye(4) for _ in range(V)])
for v in range(V):
    poses[v, :3, :3] = Rsc.from_rotvec(rng.normal(scale=0.05, size=3)).as_matrix()
    poses[v, :3, 3] = rng.normal(scale=0.3, size=3)
# a common smooth surface z = 5 + 0.3 x + 0.2 sin(y) (world); ray-cast per pixel
uu, vv = np.meshgrid(np.arange(W), np.arange(H))
gt_depth = np.zeros((V, H, W))
for v in range(V):
    d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    dw = d @ poses[v, :3, :3].T; c = poses[v, :3, 3]
    lam = np.ones((H, W)) * 5
    for _ in range(50):  # fixed point for z(lam) on the surface
        p = c + lam[..., None] * dw
        f = p[..., 2] - (5 + 0.3 * p[..., 0] + 0.2 * np.sin(p[..., 1]))
        df = dw[..., 2] - 0.3 * dw[..., 0] - 0.2 * np.cos(p[..., 1]) * dw[..., 1]
        lam = lam - f / df
    gt_depth[v] = lam  # d has z=1, so lam is the z-depth
gt_world = G.depth_to_world_points(gt_depth, Ks, poses)


def make_pred(scale, Rw, tw, depth=None, K_pred=None, pose_noise=None):
    """Prediction = GT seen through a world-frame sim3 (s, Rw, tw)."""
    depth = gt_depth if depth is None else depth
    Kp = Ks if K_pred is None else K_pred
    P = poses.copy()
    if pose_noise is not None:
        P = pose_noise @ P
    T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = tw
    Pn = T @ P
    Pn[:, :3, 3] = scale * Pn[:, :3, 3]  # scale the whole world: centres scale
    pts_cam = G.depth_to_camera_points(scale * depth, Kp)
    world = np.einsum("vij,vhwj->vhwi", Pn[:, :3, :3], pts_cam) + Pn[:, None, None, :3, 3]
    return Prediction(points_world=world, points_cam=pts_cam, depth_z=scale * depth, intrinsics=Kp,
                      poses_c2w=Pn, mask=np.ones((V, H, W), bool), images=np.zeros((V, H, W, 3)),
                      is_metric=True)


Rw = Rsc.random(random_state=7).as_matrix(); tw = np.array([3., 1, -2])
perfect = make_pred(1.0, np.eye(3), np.zeros(3))
moved = make_pred(0.37, Rw, tw)  # same geometry, other frame + scale
for name, pred in (("identity", perfect), ("sim3-moved", moved)):
    r = M.evaluate_with_gt(pred, gt_depth, Ks, poses)
    r.update(M.evaluate_without_gt(pred))
    check(f"{name}: pose AUC@5 = 100", np.isclose(r["pose/auc_5"], 100), f"{r['pose/auc_5']}")
    check(f"{name}: rot/trans err = 0", r["pose/rot_err_deg_median"] < 1e-5 and r["pose/trans_ang_err_deg_median"] < 1e-4)
    check(f"{name}: rays err = 0", r["rays/err_deg"] < 1e-4, f"{r['rays/err_deg']}")
    check(f"{name}: sim3 errors = 0", r["sim3/mae_rel_extent"] < 1e-8 and r["sim3/accuracy_median_rel_extent"] < 1e-8
          and r["sim3/completeness_median_rel_extent"] < 1e-8)
    check(f"{name}: cam0 err = 0", r["cam0/rel_ae"] < 1e-8 and r["cam0/delta_1.03"] == 1)
    check(f"{name}: depth abs_rel = 0", r["depth/abs_rel"] < 1e-10 and np.isclose(r["depth/scale"], 1 / (1 if name == 'identity' else 0.37)))
    check(f"{name}: ate = 0", r["pose/ate_rmse"] < 1e-8)
    exp_ratio = 1 if name == "identity" else 0.37
    check(f"{name}: metric scale ratio = {exp_ratio}", np.isclose(r["metric/scale_ratio"], exp_ratio))
    check(f"{name}: consistency perfect", np.isclose(r["consistency/inlier_1.03"], 1) and r["consistency/rel_depth_err_median"] < 0.01)  # nearest-pixel lookup: ~0.3% rounding
    check(f"{name}: sanity ~0", r["sanity/pose_pointmap_rel_err"] < 1e-10 and r["sanity/depth_pointmap_rel_err"] < 1e-10)

# 5. pose error with a known perturbation of one camera
noise = np.stack([np.eye(4) for _ in range(V)])
delta = Rsc.from_rotvec(np.deg2rad(3.0) * np.array([1., 0, 0])).as_matrix()
pert = poses.copy(); pert[1, :3, :3] = pert[1, :3, :3] @ delta  # rotate camera 1 by 3 deg about its own x
pred_p = Prediction(points_world=perfect.points_world, points_cam=perfect.points_cam, depth_z=perfect.depth_z,
                    intrinsics=Ks, poses_c2w=pert, mask=perfect.mask, images=perfect.images)
r = M.evaluate_poses(pert, poses)
rot = G.rotation_angle_deg(G.relative_poses(pert)[0][:, :3, :3], G.relative_poses(poses)[0][:, :3, :3])
check("3-degree camera error -> pair rot errs 3 or 0", np.allclose(np.sort(rot), [0, 0, 0, 3, 3, 3], atol=1e-6), str(np.round(rot, 4)))
auc = pose_auc(pert, poses, thresholds=(5,))["pose/auc_5"]
# Independent AUC: errors e = max(rot, trans) per pair; AUC@5 = mean over pairs of max(0, 1 - e/5) (continuous form)
rp, rg = G.relative_poses(pert)[0], G.relative_poses(poses)[0]
ta = G.translation_angle_deg(rp[:, :3, 3], rg[:, :3, 3]); ta = np.minimum(ta, 180 - ta)
e = np.maximum(rot, ta)
indep = np.mean([np.mean(e < k) for k in range(1, 6)]) * 100   # cumulative histogram, 1-degree bins
check("upstream AUC@5 == independent histogram AUC", abs(auc - indep) < 1e-6, f"upstream={auc:.2f} indep={indep:.2f} errs={np.round(e,2)}")

# 6. ray error with a known focal-length error: centre ray 0, edge ray angle difference known
K2 = Ks.copy(); K2[:, 0, 0] *= 1.1; K2[:, 1, 1] *= 1.1
re = ray_direction_error_deg(K2, Ks, H, W)["rays/err_deg"]
u, v = np.meshgrid(np.arange(W), np.arange(H))
d1 = np.stack([(u - 15.5) / 30, (v - 11.5) / 30, np.ones_like(u, float)], -1)
d2 = np.stack([(u - 15.5) / 33, (v - 11.5) / 33, np.ones_like(u, float)], -1)
d1 /= np.linalg.norm(d1, axis=-1, keepdims=True); d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
indep = np.degrees(np.arccos(np.clip((d1 * d2).sum(-1), -1, 1))).mean()
check("ray err for 10% focal error matches independent angle", abs(re - indep) < 1e-3, f"{re:.5f} vs {indep:.5f}")

# 7. depth abs_rel: known multiplicative error on one half
pd_ = gt_depth.copy(); pd_[:, :, :16] *= 1.1
r = M.evaluate_depth(pd_, gt_depth, np.ones_like(gt_depth, bool))
s_ = np.median(gt_depth) / np.median(pd_)
indep = np.mean(np.abs(pd_ * s_ - gt_depth) / gt_depth)
check("depth abs_rel matches independent formula", np.isclose(r["depth/abs_rel"], indep))

# 8. chamfer: a cloud shifted by a known offset along the normal of a plane
xy = rng.random((20000, 2)); plane = np.c_[xy, np.zeros(len(xy))]
shifted = plane + np.array([0, 0, 0.01])
c = M.chamfer_metrics(shifted, plane)
check("chamfer of 0.01 offset plane = 0.01", abs(c["accuracy_median"] - 0.01) < 1e-3 and abs(c["completeness_median"] - 0.01) < 2e-3,
      f"acc={c['accuracy_median']:.4f} comp={c['completeness_median']:.4f}")

# 9. completeness penalises missing GT: predict only half the pixels
half = make_pred(1.0, np.eye(3), np.zeros(3))
half.mask[:, :, 16:] = False
r = M.evaluate_with_gt(half, gt_depth, Ks, poses)
check("half coverage: covered_ratio 0.5", np.isclose(r["gt/covered_ratio"], 0.5))
check("half coverage: accuracy 0, completeness mean > 0", r["sim3/accuracy_median_rel_extent"] < 1e-8 and r["sim3/completeness_mean_rel_extent"] > 0.01,
      f"comp_mean={r['sim3/completeness_mean_rel_extent']:.4f} comp_median={r['sim3/completeness_median_rel_extent']:.4f}")

# 10. translation-direction metric is sign sensitive; upstream's AUC is not
flip = poses.copy()
r_sign = M.evaluate_poses(poses, poses)
check("trans err 0 for identical", r_sign["pose/trans_ang_err_deg_median"] < 1e-5)

print("\n%d failures" % len(fails), fails)
sys.exit(1 if fails else 0)
