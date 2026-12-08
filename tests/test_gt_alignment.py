"""The GT of a folder scene must land on exactly the pixels load_images keeps.

load_images crops the RGB with a centred box, left = (w - W) // 2. An
intrinsics-aware crop rounds 0.5 * margin half-to-even instead, which is one
pixel further right when the margin is 3 mod 4. Here the margin is 7: the
image's red channel and the GT depth both encode the original column index, so
any shift between them shows up directly.
"""

import os

import numpy as np
import pytest

pytest.importorskip("mapanything")
PIL = pytest.importorskip("PIL.Image")

from pointmap_bench.data import load_ground_truth, load_views, views_to_rgb  # noqa: E402

WIDTH0, HEIGHT0 = 231, 112  # no downscaling to 224x112, horizontal margin 7
TARGET = (224, 112)


@pytest.fixture()
def folder_scene(tmp_path):
    cols = np.arange(WIDTH0, dtype=np.float64)
    rgb = np.zeros((HEIGHT0, WIDTH0, 3), dtype=np.uint8)
    rgb[..., 0] = cols[None, :].astype(np.uint8)  # red = original column
    path = os.path.join(tmp_path, "view0.png")
    PIL.fromarray(rgb).save(path)

    depth = np.repeat(cols[None, :] + 1.0, HEIGHT0, axis=0)  # depth = column + 1
    intrinsics = np.array([[100.0, 0, (WIDTH0 - 1) / 2], [0, 100.0, (HEIGHT0 - 1) / 2], [0, 0, 1]])
    gt_path = os.path.join(tmp_path, "gt.npz")
    np.savez(gt_path, depth_z=depth[None], intrinsics=intrinsics[None], poses_c2w=np.eye(4)[None])
    return path, gt_path, intrinsics


def test_gt_depth_and_intrinsics_follow_the_rgb_crop(folder_scene):
    path, gt_path, intrinsics = folder_scene
    views, size = load_views([path], norm_type="identity", patch_size=14, image_size=TARGET)
    assert size == TARGET
    red = views_to_rgb(views, "identity")[0, ..., 0] * 255.0
    gt = load_ground_truth(gt_path, [path], size)

    # Same original column under every pixel (up to resampling of a ramp).
    np.testing.assert_allclose(gt["depth_z"][0] - 1.0, red, atol=0.6)
    # Centred crop of a 7-pixel margin: 3 columns cut on the left.
    left = (WIDTH0 - TARGET[0]) // 2
    np.testing.assert_allclose(gt["depth_z"][0][:, 0], left + 1.0)
    np.testing.assert_allclose(gt["intrinsics"][0][0, 2], intrinsics[0, 2] - left, atol=1e-6)
    np.testing.assert_allclose(gt["intrinsics"][0][1, 2], intrinsics[1, 2], atol=1e-6)
    np.testing.assert_allclose(gt["intrinsics"][0][0, 0], intrinsics[0, 0], rtol=1e-6)
