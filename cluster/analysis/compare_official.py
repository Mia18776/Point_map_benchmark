"""Compare upstream's own dense_n_view benchmark with ours, per scene, on all 8 upstream metrics.

    python compare_official.py OUT.json  model=official_dir:our_run_dir ...

official_dir is a run of cluster/run_official.slurm (it holds upstream's
*per_scene_results.json); our_run_dir holds our results.csv for the same model,
e.g. pmb_runs/final/main/eth3d_130sets_native. Prints, per model, both pose
AUC@5 and ray errors and the largest per-scene difference over the 8 metrics,
and writes one table row per model to OUT.json.
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

NAMES = {
    "pose_auc_5": "pose/auc_5", "ray_dirs_err_deg": "rays/err_deg",
    "pointmaps_abs_rel": "official/pointmaps_abs_rel",
    "pointmaps_inlier_thres_103": "official/pointmaps_inlier_thres_103",
    "z_depth_abs_rel": "official/z_depth_abs_rel", "z_depth_inlier_thres_103": "official/z_depth_inlier_thres_103",
    "pose_ate_rmse": "official/pose_ate_rmse", "metric_scale_abs_rel": "official/metric_scale_abs_rel",
}
DISPLAY = {"mapanything": "MapAnything", "mapanything_apache": "MapAnything (Apache)", "mast3r": "MASt3R",
           "pi3x": "Pi3-X", "da3": "DA3", "pi3": "Pi3", "vggt": "VGGT"}

rows = []
for arg in sys.argv[2:]:
    model, dirs = arg.split("=")
    off_dir, ours_dir = dirs.split(":")
    per_scene = json.load(open(glob.glob(f"{off_dir}/*per_scene_results.json")[0]))
    ours = pd.read_csv(f"{ours_dir}/results.csv", low_memory=False)
    ours = ours[(ours.status == "ok") & (ours.model == model)]
    ours["wai_scene"] = ours.scene.str.rsplit("_set", n=1).str[0]
    diffs = {}
    for up, mine in NAMES.items():
        if mine not in ours:
            continue
        d = [abs(np.mean(m[up]) - ours[ours.wai_scene == s][mine].mean()) for s, m in per_scene.items()]
        diffs[up] = max(d)
    off_auc = np.mean([v for m in per_scene.values() for v in m["pose_auc_5"]])
    off_ray = np.mean([v for m in per_scene.values() for v in m["ray_dirs_err_deg"]])
    worst = max(diffs, key=diffs.get)
    print(model, f"AUC off {off_auc:.4f} ours {ours['pose/auc_5'].mean():.4f} | ray off {off_ray:.4f} "
          f"ours {ours['rays/err_deg'].mean():.4f} | max per-scene diff over 8 metrics {diffs[worst]:.2e} ({worst})")
    for k, v in sorted(diffs.items()):
        print(f"    {k:28s} {v:.2e}")
    rows.append([DISPLAY[model], f"{off_auc:.4f}", f"{ours['pose/auc_5'].mean():.4f}", f"{off_ray:.4f}",
                 f"{ours['rays/err_deg'].mean():.4f}", f"{diffs[worst]:.1e}", ""])
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
