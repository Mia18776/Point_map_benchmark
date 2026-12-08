#!/usr/bin/env python3
"""Checkpoints that upstream's own benchmark.py needs for MapAnything (run_official.slurm).

The harness loads MapAnything from the Hugging Face hub. Upstream's benchmark
script instead builds the model from its hydra config and loads a ``.pth``
given as ``model.pretrained``. This writes that ``.pth`` from the hub weights
(both licences) after checking that every parameter maps one-to-one onto the
config-built model: no missing or unexpected keys, identical shapes.

Building the config model with ``uses_torch_hub=false`` also downloads
DINOv2's ViT-G weights into $TORCH_HOME/hub/checkpoints, which the Slurm job
(offline) needs. Run once on the login node, with network:

    export HF_HOME=/home/woody/iwfa/iwfa137h/hf_cache TORCH_HOME=/home/woody/iwfa/iwfa137h/torch_cache
    python cluster/prepare_official_checkpoints.py --out-dir /home/woody/iwfa/iwfa137h/checkpoints
"""

import argparse
import os

import torch

REPOS = {
    "facebook/map-anything": "mapanything_hf_v1_1.pth",
    "facebook/map-anything-apache": "mapanything_apache_hf_v1_1.pth",
}
# Same revisions as setup_gpu_env.sh.
REVISIONS = {
    "facebook/map-anything": "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa",
    "facebook/map-anything-apache": "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mapanything-root", default=os.environ.get(
        "MAPANYTHING_ROOT", os.path.expanduser("~/map-anything")))
    args = parser.parse_args()

    import hydra
    from hydra.core.global_hydra import GlobalHydra
    from mapanything.models import MapAnything, init_model

    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(version_base=None,
                                     config_dir=os.path.join(args.mapanything_root, "configs")):
        cfg = hydra.compose(config_name="train", overrides=[
            "machine=default", "model=mapanything", "model/task=images_only",
            "model.encoder.uses_torch_hub=false"])
    reference = init_model(cfg.model.model_str, cfg.model.model_config, torch_hub_force_reload=False)
    expected = reference.state_dict()

    os.makedirs(args.out_dir, exist_ok=True)
    for repo, name in REPOS.items():
        state = MapAnything.from_pretrained(repo, revision=REVISIONS[repo]).state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        shapes = [k for k in state if k in expected and expected[k].shape != state[k].shape]
        if missing or unexpected or shapes:
            raise SystemExit(f"{repo} does not match the config model: missing {missing[:3]}, "
                             f"unexpected {unexpected[:3]}, shape mismatches {shapes[:3]}")
        path = os.path.join(args.out_dir, name)
        torch.save({"model": state}, path)
        print(f"{repo} -> {path}: {len(state)} tensors, all keys and shapes match")


if __name__ == "__main__":
    main()
