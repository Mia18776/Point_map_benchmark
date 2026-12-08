#!/bin/bash
# One-time setup on the login node: GPU env, model extras, weights, synthetic data.
set -euo pipefail
source /home/woody/iwfa/iwfa137h/miniconda3/etc/profile.d/conda.sh
WOODY=/home/woody/iwfa/iwfa137h
CODE_DIR=${CODE_DIR:-$HOME/Point_map_benchmark_sets}   # this repository (wai-sets); run_benchmark.slurm's default
export HF_HOME=$WOODY/hf_cache TORCH_HOME=$WOODY/torch_cache

conda env list | grep -q '^pmb-gpu ' || conda create -y -q -n pmb-gpu --clone pmb
conda activate pmb-gpu
TORCH="torch==2.14.1 torchvision==0.29.1"   # versions behind the reported results
pip install -q --force-reinstall --no-deps $TORCH --index-url https://download.pytorch.org/whl/cu126
pip install -q --index-url https://download.pytorch.org/whl/cu126 $TORCH   # pull matching nvidia-* deps
# Versions used for every result in final/ (v4, 2026-11). Upstream code moves:
# keep these pins to reproduce the numbers.
MAPANYTHING_COMMIT=3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9   # facebookresearch/map-anything
PI3_COMMIT=9fa3ddb3f8d53041f8b2738df404f62223bbaa7b           # yyfz/Pi3 (Pi3-X lives in pi3.models.pi3x)
MAST3R_COMMIT=6b9f16318a057d8f68ba110d4b638d3b74f69fee        # Nik-V9/mast3r (pulled by the mast3r extra)
DA3_COMMIT=b9db14819609697ac722e6dd7050bd9b6026216c           # Nik-V9/depth-anything-3 (pulled by the extra)
[ -d "$HOME/map-anything" ] || git clone https://github.com/facebookresearch/map-anything "$HOME/map-anything"
git -C "$HOME/map-anything" checkout -q "$MAPANYTHING_COMMIT"
pip install -q -e "$HOME/map-anything[depth-anything-3,mast3r,dust3r]"
pip install -q --no-deps --force-reinstall \
  "mast3r @ git+https://github.com/Nik-V9/mast3r.git@$MAST3R_COMMIT" \
  "depth_anything_3 @ git+https://github.com/Nik-V9/depth-anything-3.git@$DA3_COMMIT"
# croco/dust3r/DA3 pull in opencv-python 5.x, which shadows the headless 4.x
# build and cannot read EXR (WAI depth maps). Keep only the headless 4.x one.
pip uninstall -y -q opencv-python
pip install -q --force-reinstall --no-deps opencv-python-headless==4.10.0.84
# Not covered by the extras: DA3's wrapper needs addict, Pi3-X needs the pi3 package.
pip install -q --no-deps addict "pi3 @ git+https://github.com/yyfz/Pi3.git@$PI3_COMMIT"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# MASt3R metric checkpoint
CK=$WOODY/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
[ -s "$CK" ] || wget -q -O "$CK" https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth

# HuggingFace weights
python - <<'PY'
from huggingface_hub import snapshot_download
# Revisions of the weights used for the v4 results.
WEIGHTS = {
    "facebook/map-anything": "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa",
    "facebook/map-anything-apache": "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
    "yyfz233/Pi3": "ae722e7039287d0c8fde9f11f197f804f44b510c",
    "yyfz233/Pi3X": "bb1deea4d7423de5b30691739cb451a3f57dc1d5",
    "facebook/VGGT-1B": "860abec7937da0a4c03c41d3c269c366e82abdf9",
    "depth-anything/DA3-GIANT-1.1": "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19",
}
for r, rev in WEIGHTS.items():
    print("downloading", r, rev[:8]); snapshot_download(r, revision=rev)
PY

# Only for the cross-check with upstream's benchmark.py (run_official.slurm):
# MapAnything as .pth files for its hydra config, and DINOv2 in $TORCH_HOME.
python $CODE_DIR/cluster/prepare_official_checkpoints.py --out-dir $WOODY/checkpoints

# Synthetic scene with exact GT
cd $CODE_DIR
python scripts/make_synthetic_scene.py --output-dir $WOODY/pmb_data/synthetic/scene0 --num-views 6
echo SETUP DONE
