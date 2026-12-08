"""Per-set (paired) analyses behind the numbers in findings.md and results_conclusions.md.

Every model is run on exactly the same sets, so two models - or two settings of
one model - are compared set by set: the difference per set, its mean +- the
standard error of that mean, and on how many sets one side is better. A gap
smaller than about 2 standard errors is reported as "within the error".

Subcommands (all read results.csv files; RUNS defaults to $PMB_RUNS or
/home/woody/iwfa/iwfa137h/pmb_runs):

  tables      per-model mean of the main metrics: ETH3D all / single-camera /
              mixed-camera sets, and TartanAirV2
  paired      REF minus every other model, per metric (default REF = pi3x)
  calibrated  images only vs. images + GT intrinsics (--intrinsics-prior),
              per model, ETH3D split into single / mixed sets
  repro       a new run vs. a stored one, largest per-set difference

A set is "mixed" when its 8 views mix portrait and landscape originals - two
fields of view in one set. This is decided per set from the WAI scene_meta.json
of each view (frame w < h), not per scene.

Examples:
  python paired_analysis.py tables
  python paired_analysis.py paired --ref pi3x
  python paired_analysis.py calibrated
  python paired_analysis.py repro 1884855 eth3d_130sets_native
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

RUNS = os.environ.get("PMB_RUNS", "/home/woody/iwfa/iwfa137h/pmb_runs")
WAI_ETH3D = os.environ.get("PMB_WAI_ETH3D", "/home/woody/iwfa/iwfa137h/pmb_data/eth3d_wai")
DATASETS = {"eth3d": "eth3d_130sets_native", "tav2": "tav2_150sets_native"}

# (column, label, decimals, lower_is_better)
METRICS = [
    ("pose/auc_5", "AUC@5", 1, False),
    ("rays/err_deg", "intrinsics_deg", 2, True),
    ("sim3/accuracy_median_rel_extent", "accuracy", 4, True),
    ("sim3/completeness_median_rel_extent", "completeness", 4, True),
    ("sim3/fscore_0.01", "F@1%", 3, False),
    ("sim3/fscore_0.02", "F@2%", 3, False),
    ("sim3/fscore_0.05", "F@5%", 3, False),
    ("sim3/normal_consistency_mean", "normal_cons", 3, False),
    ("depth/abs_rel", "depth_abs_rel", 3, True),
    ("consistency/inlier_1.03", "multiview_cons", 3, False),
    ("metric/scale_abs_rel", "scale_err", 3, True),
]


def load(section, dataset, runs=RUNS):
    path = os.path.join(runs, "final", section, DATASETS[dataset], "results.csv")
    df = pd.read_csv(path, low_memory=False)
    return df[df.status == "ok"].copy()


_orient_cache = {}


def _orientation(wai_scene, wai_root):
    """{frame name without extension: True if portrait} for one WAI scene."""
    if wai_scene not in _orient_cache:
        with open(os.path.join(wai_root, wai_scene, "scene_meta.json")) as f:
            meta = json.load(f)
        out = {}
        for frame in meta["frames"]:
            name = os.path.splitext(frame.get("image", frame.get("file_path", "")))[0]
            w, h = frame.get("w", meta.get("w")), frame.get("h", meta.get("h"))
            out[name] = w < h
        _orient_cache[wai_scene] = out
    return _orient_cache[wai_scene]


def mark_mixed(df, wai_root=WAI_ETH3D):
    def is_mixed(row):
        orient = _orientation(row.wai_scene, wai_root)
        flags = [orient.get(v) for v in row.views.split()]
        if None in flags:
            raise KeyError(f"{row.scene}: a view is missing from scene_meta.json")
        return len(set(flags)) > 1

    df["mixed"] = df.apply(is_mixed, axis=1)
    return df


def mean_table(df, title):
    g = df.groupby("model")
    out = pd.DataFrame({lab: g[col].mean().round(dec) for col, lab, dec, _ in METRICS if col in df})
    out.insert(0, "sets", g.scene.nunique())
    print(f"\n## {title}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.sort_values("accuracy").to_string())


def paired_line(a, b, lower_is_better):
    """a, b: per-set values aligned on the same index. Returns (mean, se, better, n)."""
    d = (a - b).dropna()
    better = int((d < 0).sum() if lower_is_better else (d > 0).sum())
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), better, len(d)


def cmd_tables(args):
    eth = mark_mixed(load("main", "eth3d", args.runs), args.wai_eth3d)
    tav = load("main", "tav2", args.runs)
    n_mixed = eth.drop_duplicates("scene").mixed.sum()
    mean_table(eth, "ETH3D, all 130 sets")
    mean_table(eth[~eth.mixed], "ETH3D, single-camera sets")
    mean_table(eth[eth.mixed], f"ETH3D, mixed-camera sets ({n_mixed})")
    mean_table(tav, "TartanAirV2, 150 sets")


def cmd_paired(args):
    for dataset in ("eth3d", "tav2"):
        df = load("main", dataset, args.runs)
        print(f"\n## {dataset}: {args.ref} minus each model (mean +- SE, sets where {args.ref} is better)")
        for col, lab, dec, lower in METRICS:
            if col not in df:
                continue
            p = df.pivot_table(index="scene", columns="model", values=col)
            if args.ref not in p:
                raise SystemExit(f"model {args.ref} not in {dataset}")
            order = p.mean().sort_values(ascending=lower).index
            parts = []
            for other in order:
                if other == args.ref:
                    continue
                m, se, better, n = paired_line(p[args.ref], p[other], lower)
                flag = "" if abs(m) >= 2 * se else " (within error)"
                parts.append(f"{other} {m:+.{dec + 1}f}+-{se:.{dec + 1}f} {better}/{n}{flag}")
            rank = list(order).index(args.ref) + 1
            print(f"{lab:15s} {args.ref} rank {rank}: " + "; ".join(parts))


def cmd_calibrated(args):
    for dataset in ("eth3d", "tav2"):
        main = load("main", dataset, args.runs)
        cal = load("calibrated", dataset, args.runs)
        j = main.merge(cal, on=["model", "scene"], suffixes=("_m", "_c"))
        if not (j.views_m == j.views_c).all():
            raise SystemExit(f"{dataset}: main and calibrated runs used different views")
        if dataset == "eth3d":
            j = j.rename(columns={"views_m": "views", "wai_scene_m": "wai_scene"})
            j = mark_mixed(j, args.wai_eth3d)
            subsets = [("all", j), ("single", j[~j.mixed]), ("mixed", j[j.mixed])]
        else:
            subsets = [("all", j)]
        for name, part in subsets:
            print(f"\n## {dataset} {name}: images only -> + GT intrinsics (diff mean +- SE, sets improved)")
            for model, g in part.groupby("model"):
                cells = []
                for col, lab, dec, lower in METRICS:
                    if col + "_m" not in g or col == "metric/scale_abs_rel":
                        continue
                    m, se, better, n = paired_line(g[col + "_c"], g[col + "_m"], lower)
                    cells.append(f"{lab} {g[col + '_m'].mean():.{dec}f}->{g[col + '_c'].mean():.{dec}f} "
                                 f"({m:+.{dec + 1}f}+-{se:.{dec + 1}f}, {better}/{n})")
                print(f"{model} [{len(g)} sets]\n    " + "\n    ".join(cells))


def cmd_repro(args):
    new = pd.read_csv(os.path.join(args.runs, args.run, "results.csv"), low_memory=False)
    old = pd.read_csv(os.path.join(args.runs, "final", args.section, args.stored, "results.csv"),
                      low_memory=False)
    m = old.merge(new, on=["model", "scene"], suffixes=("_old", "_new"))
    print(f"sets compared: {len(m)}; same views: {bool((m.views_digest_old == m.views_digest_new).all())}")
    rows = []
    for model, part in m.groupby("model"):
        row = {"model": model, "sets": len(part)}
        for col, lab, _, _ in METRICS:
            if col + "_old" in part and part[col + "_old"].notna().any():
                row[lab] = float(np.nanmax(np.abs(part[col + "_new"] - part[col + "_old"])))
        rows.append(row)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.2e}".format):
        print("max |new - stored| per set:")
        print(pd.DataFrame(rows).set_index("model"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=RUNS, help="pmb_runs folder (holds final/)")
    parser.add_argument("--wai-eth3d", default=WAI_ETH3D, help="WAI ETH3D root, for scene_meta.json")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables")
    p = sub.add_parser("paired")
    p.add_argument("--ref", default="pi3x")
    sub.add_parser("calibrated")
    p = sub.add_parser("repro")
    p.add_argument("run", help="job id or folder under RUNS")
    p.add_argument("stored", help="folder under final/<section>/, e.g. eth3d_130sets_native")
    p.add_argument("--section", default="main")
    args = parser.parse_args()
    {"tables": cmd_tables, "paired": cmd_paired, "calibrated": cmd_calibrated, "repro": cmd_repro}[args.cmd](args)


if __name__ == "__main__":
    main()
