import importlib
import io
import os
import sys
import types
import zipfile
from unittest import mock


def _ensure_torch_and_deps():
    """Import torch and stub missing optional packages if broken."""
    existing_np = sys.modules.get("numpy")
    if existing_np is None or not getattr(existing_np, "_snerf_stub", False):
        try:
            import numpy as np

            if not hasattr(np, "ndarray"):
                raise ImportError("incomplete numpy installation")
        except ImportError:
            sys.modules["numpy"] = None

    import torch

    if sys.modules.get("numpy") is None:
        np_stub = types.ModuleType("numpy")
        np_stub._snerf_stub = True
        np_stub.random = types.SimpleNamespace(seed=lambda *a, **k: None)
        sys.modules["numpy"] = np_stub
    else:
        np_mod = sys.modules["numpy"]
        if getattr(np_mod, "_snerf_stub", False) and not hasattr(np_mod, "random"):
            np_mod.random = types.SimpleNamespace(seed=lambda *a, **k: None)

    is_stub_np = getattr(sys.modules["numpy"], "_snerf_stub", False)
    for name in (
        "cv2",
        "skimage",
        "skimage.io",
        "PIL",
        "PIL.Image",
        "nuscenes",
        "nuscenes.nuscenes",
        "nuscenes.utils",
        "nuscenes.utils.geometry_utils",
        "nuscenes.utils.data_classes",
        "pyquaternion",
    ):
        if is_stub_np:
            sys.modules.setdefault(name, types.ModuleType(name))
        else:
            try:
                importlib.import_module(name)
            except ImportError:
                sys.modules.setdefault(name, types.ModuleType(name))

    if not hasattr(sys.modules["nuscenes.nuscenes"], "NuScenes"):
        sys.modules["nuscenes.nuscenes"].NuScenes = object
    if not hasattr(sys.modules["pyquaternion"], "Quaternion"):
        sys.modules["pyquaternion"].Quaternion = object
    if not hasattr(sys.modules["nuscenes.utils.geometry_utils"], "transform_matrix"):
        sys.modules["nuscenes.utils.geometry_utils"].transform_matrix = None
    if not hasattr(sys.modules["nuscenes.utils.geometry_utils"], "view_points"):
        sys.modules["nuscenes.utils.geometry_utils"].view_points = None
    if not hasattr(sys.modules["nuscenes.utils.data_classes"], "LidarPointCloud"):
        sys.modules["nuscenes.utils.data_classes"].LidarPointCloud = object
    return torch


torch = _ensure_torch_and_deps()

_SCRIPTS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "scripts",
        "depth_model",
        "scripts",
    )
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def _import_depth_pipeline_modules():
    saved = {k: sys.modules.get(k) for k in ("sepflow", "utils", "utils.utils")}
    sepflow_stub = types.ModuleType("sepflow")
    sepflow_stub.SepFlow = object
    utils_pkg = types.ModuleType("utils")
    utils_sub = types.ModuleType("utils.utils")
    utils_sub.InputPadder = object
    sys.modules["sepflow"] = sepflow_stub
    sys.modules["utils"] = utils_pkg
    sys.modules["utils.utils"] = utils_sub
    try:
        yoro_mod = importlib.import_module("YORO_1CAM_PIPELINE_REFINE")
        pipeline_mod = importlib.import_module("run_pipeline")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
    return yoro_mod, pipeline_mod


yoro, run_pipeline = _import_depth_pipeline_modules()


def _write_cuda_checkpoint(path, state_dict):
    """Save a CPU state_dict and retag its pickle storage device to cuda:0."""
    buf = io.BytesIO()
    torch.save({"state_dict": state_dict}, buf)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zin, zipfile.ZipFile(
        path, "w"
    ) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("data.pkl"):
                data = data.replace(b"X\x03\x00\x00\x00cpu", b"X\x06\x00\x00\x00cuda:0")
            zout.writestr(item, data)


class _DummySepFlow(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))


def test_load_sepflow_model_loads_cuda_checkpoint_on_cpu(tmp_path):
    """Regression test for #10: CUDA checkpoints must load on CPU machines."""
    ckpt_path = tmp_path / "sepflow_cuda.pth"
    expected_weight = torch.tensor([3.5, -1.25])
    _write_cuda_checkpoint(ckpt_path, {"module.weight": expected_weight})

    args = types.SimpleNamespace(model=str(ckpt_path))
    with mock.patch.object(yoro, "SepFlow", _DummySepFlow):
        model = yoro.load_sepflow_model(args, device="cpu")

    assert not model.training
    assert model.weight.device.type == "cpu"
    assert torch.equal(model.weight.detach(), expected_weight)


def test_default_device_matches_cuda_availability():
    """Module-level DEVICE must fall back to 'cpu' when CUDA is unavailable."""
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert yoro.DEVICE == expected


def test_run_pipeline_resolves_available_gpus_and_batches_all_channels():
    """run_pipeline must not assign non-existent GPU IDs or drop tail channels."""
    assert run_pipeline.resolve_gpu_list(None, available_gpus=0) == []
    assert run_pipeline.resolve_gpu_list(None, available_gpus=1) == ["0"]
    assert run_pipeline.resolve_gpu_list(None, available_gpus=4) == ["0", "1", "2", "3"]
    assert run_pipeline.resolve_gpu_list(["0,2"], available_gpus=4) == ["0", "2"]

    batches_1gpu = run_pipeline.build_channel_batches(run_pipeline.CHANNEL_LIST, ["0"])
    assert len(batches_1gpu) == 6
    assert [pair[1] for batch in batches_1gpu for pair in batch] == ["0"] * 6

    batches_4gpu = run_pipeline.build_channel_batches(
        run_pipeline.CHANNEL_LIST, ["0", "1", "2", "3"]
    )
    assert [len(b) for b in batches_4gpu] == [4, 2]
    assert [pair[0] for batch in batches_4gpu for pair in batch] == run_pipeline.CHANNEL_LIST

    batches_cpu = run_pipeline.build_channel_batches(run_pipeline.CHANNEL_LIST, [])
    assert len(batches_cpu) == 6
    assert [pair[1] for batch in batches_cpu for pair in batch] == [""] * 6
