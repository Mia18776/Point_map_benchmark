"""Tests for reading WAI dataset settings from map-anything's configs, and for
working out which files a WAI multi-view set needs before downloading them.

Neither needs any WAI data: the configs are written to a temporary directory
laid out like map-anything's ``configs/dataset``, and the sampler runs against a
stub dataset that behaves like ``mapanything.datasets.wai.*``.
"""

import sys
import types
from pathlib import Path

import pytest

from pointmap_bench.sources import available_wai_datasets, wai_dataset_spec

DEFAULTS = """
num_views: 2
principal_point_centered: false
train:
  variable_num_views: true
test:
  variable_num_views: false
"""

TEST_CONFIG = """
dataset_str:
  "{cls}(
    split='${{dataset.{name}_wai.test.split}}',
    resolution=${{dataset.{name}_wai.test.dataset_resolution}},
    principal_point_centered=${{dataset.{name}_wai.test.principal_point_centered}},
    seed=${{dataset.{name}_wai.test.seed}},
    transform='${{dataset.{name}_wai.test.transform}}',
    data_norm_type='${{dataset.{name}_wai.test.data_norm_type}}',
    ROOT='${{dataset.{name}_wai.test.ROOT}}',
    dataset_metadata_dir='${{dataset.{name}_wai.test.dataset_metadata_dir}}',
    variable_num_views=${{dataset.{name}_wai.test.variable_num_views}},
    num_views=${{dataset.{name}_wai.test.num_views}},
    covisibility_thres=${{dataset.{name}_wai.test.covisibility_thres}})"
split: 'test'
dataset_resolution: ${{dataset.resolution_test_{name}}}
principal_point_centered: ${{dataset.principal_point_centered}}
seed: 777
transform: 'imgnorm'
data_norm_type: ${{model.data_norm_type}}
ROOT: ${{root_data_dir}}/{dirname}
dataset_metadata_dir: ${{mapanything_dataset_metadata_dir}}
variable_num_views: ${{dataset.test.variable_num_views}}
num_views: ${{dataset.num_views}}
covisibility_thres: {thres}
"""


def write_configs(root: Path, datasets) -> Path:
    config_dir = root / "configs" / "dataset"
    config_dir.mkdir(parents=True)
    (config_dir / "default.yaml").write_text(DEFAULTS)
    for name, cls, dirname, thres in datasets:
        test_dir = config_dir / f"{name}_wai" / "test"
        test_dir.mkdir(parents=True)
        (test_dir / "default.yaml").write_text(
            TEST_CONFIG.format(name=name, cls=cls, dirname=dirname, thres=thres)
        )
    return root


@pytest.fixture
def configs(tmp_path):
    root = write_configs(
        tmp_path,
        [("eth3d", "ETH3DWAI", "eth3d", 0.025), ("scannetpp", "ScanNetPPWAI", "scannetppv2", 0.25)],
    )
    # A train-only dataset: has a config folder but no test split.
    (root / "configs" / "dataset" / "dl3dv_wai" / "train").mkdir(parents=True)
    return str(root)


def test_only_datasets_with_a_test_config_are_available(configs):
    assert available_wai_datasets(configs) == ["eth3d", "scannetpp"]


def test_spec_is_read_from_the_upstream_config(configs):
    spec = wai_dataset_spec("scannetpp", configs)
    assert spec.class_name == "ScanNetPPWAI"
    assert spec.data_dirname == "scannetppv2"
    # Literals come from the test config, ${dataset.*} references from the
    # shared defaults, and arguments the benchmark supplies are left out.
    assert spec.kwargs == {
        "split": "test",
        "principal_point_centered": False,
        "seed": 777,
        "transform": "imgnorm",
        "variable_num_views": False,
        "covisibility_thres": 0.25,
    }
    assert wai_dataset_spec("eth3d", configs).kwargs["covisibility_thres"] == 0.025


def test_unknown_dataset_lists_the_available_ones(configs):
    with pytest.raises(ValueError, match=r"\['eth3d', 'scannetpp'\]"):
        wai_dataset_spec("dl3dv", configs)


def test_an_argument_that_does_not_resolve_is_refused_not_guessed(configs):
    path = Path(configs) / "configs" / "dataset" / "eth3d_wai" / "test" / "default.yaml"
    path.write_text(path.read_text().replace("seed: 777", "seed: ${machine.seed}"))
    with pytest.raises(ValueError, match="'seed'"):
        wai_dataset_spec("eth3d", configs)


# --------------------------------------------------------------------------
# wai_sample_plan
# --------------------------------------------------------------------------

FRAMES = ["f0", "f1", "f2", "f3", "f4"]
MODALITIES = ["image", "depth", "pred_mask/moge2"]


def _scene_meta():
    return {
        "frame_names": {name: i for i, name in enumerate(FRAMES)},
        "frames": [
            {
                "frame_name": name,
                "image": f"images/{name}.png",
                "depth": f"depth/{name}.exr",
                "moge": f"moge/v0/mask/{name}.png",
            }
            for name in FRAMES
        ],
    }


@pytest.fixture
def stub_module(monkeypatch):
    """A module shaped like mapanything.datasets.wai.<name>.

    ``load_frame`` resolves each modality to a path and reads it through
    ``wai.core.load_data``, which is how map-anything's own one works.
    """
    core = pytest.importorskip("mapanything.utils.wai.core")
    module = types.ModuleType("stub_wai_dataset")
    paths = {"image": "image", "depth": "depth", "pred_mask/moge2": "moge"}

    def load_frame(scene_root, frame_key, modalities=None, scene_meta=None):
        frame = scene_meta["frames"][scene_meta["frame_names"][frame_key]]
        return {m: core.load_data(Path(scene_root, frame[paths[m]])) for m in modalities}

    module.load_frame = load_frame
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def make_dataset(module, indices, index_to_frame=lambda i: FRAMES[i]):
    class StubDataset:
        def _sample_view_indices(self, num_views, num_in_scene, covisibility):
            return list(indices)

        def _getitem_fn(self, key):
            meta = _scene_meta()
            chosen = self._sample_view_indices(len(indices), len(FRAMES), None)
            for i in chosen:
                data = module.load_frame(
                    "/data/scene", index_to_frame(i), modalities=MODALITIES, scene_meta=meta
                )
                data["image"].permute(1, 2, 0)  # what the real datasets do next

    StubDataset.__module__ = module.__name__
    return StubDataset()


def test_plan_lists_the_sampled_frames_and_every_file_they_need(stub_module):
    from pointmap_bench.sources import wai_sample_plan

    plan = wai_sample_plan(make_dataset(stub_module, [3, 0, 3]), index=0)

    assert plan["scene_root"] == "/data/scene"
    assert plan["frames"] == ["f3", "f0", "f3"]  # view order, repeats kept
    assert plan["files"] == [  # de-duplicated, relative, nested modality included
        "depth/f0.exr",
        "depth/f3.exr",
        "images/f0.png",
        "images/f3.png",
        "moge/v0/mask/f0.png",
        "moge/v0/mask/f3.png",
    ]


def test_plan_puts_everything_it_patched_back(stub_module):
    from mapanything.utils.wai import core

    from pointmap_bench.sources import wai_sample_plan

    load_frame, load_data = stub_module.load_frame, core.load_data
    dataset = make_dataset(stub_module, [1, 2])
    wai_sample_plan(dataset, index=0)

    assert stub_module.load_frame is load_frame
    assert core.load_data is load_data
    assert "_sample_view_indices" not in vars(dataset)


def test_plan_refuses_a_dataset_whose_frame_order_it_does_not_understand(stub_module):
    from pointmap_bench.sources import wai_sample_plan

    reversed_order = make_dataset(stub_module, [1, 2], index_to_frame=lambda i: FRAMES[-1 - i])
    with pytest.raises(RuntimeError, match="frame order"):
        wai_sample_plan(reversed_order, index=0)


def test_plan_refuses_a_dataset_that_bypasses_load_frame(stub_module):
    from pointmap_bench.sources import wai_sample_plan

    dataset = make_dataset(stub_module, [0, 1])
    dataset._getitem_fn = lambda key: None
    with pytest.raises(RuntimeError, match="loading code has changed"):
        wai_sample_plan(dataset, index=0)


def test_dataset_without_a_test_split_is_named_in_the_error(tmp_path):
    root = write_configs(tmp_path, [("eth3d", "ETH3DWAI", "eth3d", 0.025)])
    with pytest.raises(ValueError, match="No WAI test config"):
        wai_dataset_spec("tav2_wb", str(root))


# --------------------------------------------------------------------------
# Native (per-model) resolution
# --------------------------------------------------------------------------

RESOLUTION_OPTIONS = """
518_1_52_ar: (518, 336) # 3:2
512_1_52_ar: (512, 336)
518_1_00_ar: (518, 518)
518_many_ar: '[(518, 518), (518, 336)]'
"""


def write_benchmark_config(configs, long_side, **resolutions):
    config_dir = Path(configs) / "configs" / "dataset"
    (config_dir / "resolution_options").mkdir(exist_ok=True)
    (config_dir / "resolution_options" / "default.yaml").write_text(RESOLUTION_OPTIONS)
    lines = [
        f"resolution_test_{name}: ${{dataset.resolution_options.{option}}}"
        for name, option in resolutions.items()
    ]
    path = config_dir / f"benchmark_{long_side}_eth3d_snpp.yaml"
    path.write_text("defaults:\n  - default\n" + "\n".join(lines) + "\n")
    return path


def test_native_resolution_is_read_per_model_long_side(configs):
    from pointmap_bench.sources import wai_native_resolution

    write_benchmark_config(configs, 518, eth3d="518_1_52_ar", scannetpp="518_1_00_ar")
    write_benchmark_config(configs, 512, eth3d="512_1_52_ar")

    assert wai_native_resolution("eth3d", 518, configs) == (518, 336)
    assert wai_native_resolution("eth3d", 512, configs) == (512, 336)
    assert wai_native_resolution("scannetpp", 518, configs) == (518, 518)


def test_each_model_uses_upstream_benchmark_long_side():
    """Long sides from map-anything's bash_scripts/benchmark/dense_n_view/<model>.sh."""
    from pointmap_bench.models import MODEL_REGISTRY

    upstream = {
        "mapanything": 518,
        "mapanything_apache": 518,
        "mast3r": 512,
        "pi3": 518,
        "pi3x": 518,
        "vggt": 518,
        "da3": 504,
    }
    assert {k: MODEL_REGISTRY[k].wai_long_side for k in upstream} == upstream
    # Models whose output is in metres (Pi3X: metric_token / metric_head).
    metric = {k for k, spec in MODEL_REGISTRY.items() if spec.is_metric}
    assert metric == {"mapanything", "mapanything_apache", "mast3r", "pi3x"}
    # load_images' fixed_mapping only has 518 and 512 tables.
    assert all(spec.resolution_set in (518, 512) for spec in MODEL_REGISTRY.values())


def test_native_resolution_refuses_what_upstream_does_not_define(configs):
    from pointmap_bench.sources import wai_native_resolution

    write_benchmark_config(configs, 518, eth3d="518_1_52_ar")
    with pytest.raises(ValueError, match="--image-size"):
        wai_native_resolution("eth3d", 504, configs)  # no benchmark_504 config
    with pytest.raises(ValueError, match="--image-size"):
        wai_native_resolution("scannetpp", 518, configs)  # not in that config
    write_benchmark_config(configs, 518, eth3d="518_many_ar")
    with pytest.raises(ValueError, match="single"):
        wai_native_resolution("eth3d", 518, configs)


def test_wai_source_runs_each_model_at_its_native_resolution():
    pytest.importorskip("mapanything.utils.image")
    import numpy as np
    import torch

    from pointmap_bench.sources import WaiViewSource

    built = []

    def factory(norm_type, resolution, num_views):
        built.append((norm_type, resolution))
        width, height = resolution

        def view(i):
            return {
                "img": torch.zeros(3, height, width),
                "data_norm_type": norm_type,
                "true_shape": np.array([height, width]),
                "depthmap": np.ones((height, width, 1), dtype=np.float32),
                "camera_intrinsics": np.eye(3),
                "camera_pose": np.eye(4),
                "instance": f"f{i}",
            }

        class Dataset:
            def __getitem__(self, key):
                return [view(i) for i in range(num_views)]

        return Dataset()

    native = {518: (518, 336), 512: (512, 336)}
    source = WaiViewSource(factory, index=0, num_views=2, native_resolution=native.__getitem__)

    assert source.prepare("dinov2", patch_size=14, resolution_set=518).resolution == (518, 336)
    assert source.prepare("dust3r", patch_size=16, resolution_set=512).resolution == (512, 336)
    assert built == [("dinov2", (518, 336)), ("dust3r", (512, 336))]
    # An explicit shared size still wins.
    assert source.prepare("dinov2", 14, 518, image_size=(448, 336)).resolution == (448, 336)

    with pytest.raises(ValueError, match="patch size 16"):
        source.prepare("dust3r", patch_size=16, resolution_set=518)  # 518 % 16 != 0


# --------------------------------------------------------------------------
# Several sets per scene: upstream's "N @ dataset"
# --------------------------------------------------------------------------


def write_set_counts(configs, name="benchmark_518_eth3d_snpp.yaml", **counts):
    config_dir = Path(configs) / "configs" / "dataset"
    terms = " ".join(
        f"+ {n} @ ${{dataset.{dataset}_wai.test.dataset_str}}" for dataset, n in counts.items()
    )
    (config_dir / name).write_text(f'test_dataset: "{terms}"\n')


def test_set_count_is_read_from_upstream_benchmark_configs(configs):
    from pointmap_bench.sources import wai_benchmark_set_count

    write_set_counts(configs, eth3d=130, scannetpp=300)
    write_set_counts(configs, "benchmark_512_eth3d_snpp.yaml", eth3d=130, scannetpp=300)
    assert wai_benchmark_set_count("eth3d", configs) == 130
    assert wai_benchmark_set_count("scannetpp", configs) == 300
    with pytest.raises(ValueError, match="--wai-sets-per-scene"):
        wai_benchmark_set_count("tav2_wb", configs)

    # The single-view calibration benchmark is a different protocol.
    write_set_counts(configs, "benchmark_sv_calib_518_many_ar_eth3d.yaml", eth3d=260)
    assert wai_benchmark_set_count("eth3d", configs) == 130

    write_set_counts(configs, "benchmark_504_eth3d_snpp.yaml", eth3d=40)
    with pytest.raises(ValueError, match="disagree"):
        wai_benchmark_set_count("eth3d", configs)


def test_set_plan_gives_every_scene_each_repetition_once():
    pytest.importorskip("mapanything.datasets.base.easy_dataset")
    from pointmap_bench.sources import wai_set_plan

    plan = wai_set_plan(13, 130)
    assert len(plan) == 130 == len(set(plan))
    assert plan == [(scene, k) for scene in range(13) for k in range(10)]
    assert wai_set_plan(5, 5) == [(scene, 0) for scene in range(5)]


def test_set_plan_matches_upstream_for_a_partial_last_repetition():
    """With N not a multiple of the scene count, upstream's epoch-0 shuffle
    decides which scenes get the extra set; the plan must agree with it."""
    pytest.importorskip("mapanything.datasets.base.easy_dataset")
    from mapanything.datasets.base.easy_dataset import ResizedDataset

    from pointmap_bench.sources import wai_set_plan

    class Scenes:
        def __len__(self):
            return 5

    upstream = ResizedDataset(7, Scenes())
    upstream.set_epoch(0)
    expected = sorted(zip(map(int, upstream._idxs_mapping), map(int, upstream._idxs_seed_offset)))
    plan = wai_set_plan(5, 7)
    assert plan == expected
    assert sum(1 for _, k in plan if k == 1) == 2


def test_wai_source_samples_with_its_seed_offset_and_restores_it():
    pytest.importorskip("mapanything.utils.image")
    import numpy as np
    import torch

    from pointmap_bench.sources import WaiViewSource

    seen = []

    class Dataset:
        _seed_offset = 0

        def _set_seed_offset(self, offset):
            self._seed_offset = offset

        def __getitem__(self, key):
            seen.append((key, self._seed_offset))
            return [
                {
                    "img": torch.zeros(3, 28, 28),
                    "data_norm_type": "dinov2",
                    "true_shape": np.array([28, 28]),
                    "depthmap": np.ones((28, 28, 1), dtype=np.float32),
                    "camera_intrinsics": np.eye(3),
                    "camera_pose": np.eye(4),
                    "instance": f"s{self._seed_offset}_f{i}",
                }
                for i in range(2)
            ]

    dataset = Dataset()
    first = WaiViewSource(lambda *a: dataset, index=3, num_views=2, seed_offset=0)
    fourth = WaiViewSource(lambda *a: dataset, index=3, num_views=2, seed_offset=3)

    a = first.prepare("dinov2", 14, image_size=(28, 28))
    b = fourth.prepare("dinov2", 14, image_size=(28, 28))
    assert seen == [((3, 0), 0), ((3, 0), 3)]
    assert dataset._seed_offset == 0
    assert b.provenance["sampling/seed_offset"] == 3
    assert a.provenance["views_digest"] != b.provenance["views_digest"]


def test_sample_plan_passes_the_seed_offset_through(stub_module):
    from pointmap_bench.sources import wai_sample_plan

    dataset = make_dataset(stub_module, [0, 3])
    offsets = []
    dataset._seed_offset = 0
    dataset._set_seed_offset = lambda k: (offsets.append(k), setattr(dataset, "_seed_offset", k))
    real = dataset._getitem_fn
    dataset._getitem_fn = lambda key: (offsets.append(("read", dataset._seed_offset)), real(key))[1]

    wai_sample_plan(dataset, index=0, seed_offset=4)
    assert ("read", 4) in offsets
    assert dataset._seed_offset == 0
