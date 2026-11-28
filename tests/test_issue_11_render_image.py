import collections
import importlib
import os
import sys
import types
from unittest import mock

_SNERF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "s-nerf"))
if _SNERF_DIR not in sys.path:
    sys.path.insert(0, _SNERF_DIR)


def _ensure_torch_and_deps():
    """Import torch and stub missing optional vision packages if broken."""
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
        sys.modules["numpy"] = np_stub

    for name in ("cv2", "PIL", "PIL.Image"):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules.setdefault(name, types.ModuleType(name))
    return torch


torch = _ensure_torch_and_deps()
models = importlib.import_module("model.models")

Rays = collections.namedtuple(
    "Rays",
    ("origins", "directions", "viewdirs", "radii", "lossmult", "near", "far", "app"),
)


def _make_rays(height, width):
    num_rays = height * width
    origins = torch.arange(num_rays * 3, dtype=torch.float32).reshape(height, width, 3)
    return Rays(
        origins=origins,
        directions=torch.ones((height, width, 3)),
        viewdirs=torch.ones((height, width, 3)),
        radii=torch.ones((height, width, 1)),
        lossmult=torch.ones((height, width, 1)),
        near=torch.zeros((height, width, 1)),
        far=torch.ones((height, width, 1)),
        app=torch.zeros((height, width, 1)),
    )


def test_render_image_pads_partial_chunk_across_multiple_devices():
    """Regression test for #11: non-constant padding must support 2D ray chunks."""
    height, width = 3, 5  # 15 rays; chunk=8 leaves 7 rays (% 4 == 3 != 0)
    rays = _make_rays(height, width)
    observed_chunks = []

    def fake_render_fn(chunk_rays):
        batch = chunk_rays.origins.shape[0]
        observed_chunks.append(chunk_rays.origins.clone())
        rgb = chunk_rays.origins.clone()
        distance = torch.ones((batch,), dtype=torch.float32)
        acc = torch.ones((batch,), dtype=torch.float32)
        semantic = torch.zeros((batch, 2), dtype=torch.float32)
        return [(rgb, distance, acc, semantic)]

    with mock.patch("torch.cuda.device_count", return_value=4):
        rgb, distance, acc, semantic = models.render_image(
            fake_render_fn, rays, rank=0, chunk=8
        )

    assert [c.shape[0] for c in observed_chunks] == [8, 8]
    assert torch.equal(observed_chunks[1][7], observed_chunks[1][6])
    assert rgb.shape == (height, width, 3)
    assert torch.equal(rgb, rays.origins)
    assert distance.shape == (height, width)
    assert acc.shape == (height, width)
    assert semantic.shape == (height, width, 2)


def test_render_image_pads_single_ray_tail_chunk_and_handles_none_semantic():
    """Padding works when padding > chunk_size and semantic output is None."""
    height, width = 1, 9  # chunk=8 leaves 1 ray (% 4 == 1, padding=3 > 1)
    rays = _make_rays(height, width)

    def fake_render_fn(chunk_rays):
        batch = chunk_rays.origins.shape[0]
        rgb = torch.ones((batch, 3), dtype=torch.float32)
        distance = torch.ones((batch,), dtype=torch.float32)
        acc = torch.ones((batch,), dtype=torch.float32)
        return [(rgb, distance, acc, None)]

    with mock.patch("torch.cuda.device_count", return_value=4):
        rgb, distance, acc, semantic = models.render_image(
            fake_render_fn, rays, rank=0, chunk=8
        )

    assert rgb.shape == (height, width, 3)
    assert distance.shape == (height, width)
    assert acc.shape == (height, width)
    assert semantic is None


def test_render_image_handles_cpu_zero_cuda_devices():
    """Zero CUDA devices should not raise ZeroDivisionError."""
    height, width = 2, 3
    rays = _make_rays(height, width)

    def fake_render_fn(chunk_rays):
        batch = chunk_rays.origins.shape[0]
        return [
            (
                torch.zeros((batch, 3)),
                torch.zeros((batch,)),
                torch.zeros((batch,)),
                None,
            )
        ]

    with mock.patch("torch.cuda.device_count", return_value=0):
        rgb, distance, acc, semantic = models.render_image(
            fake_render_fn, rays, rank=0, chunk=4
        )

    assert rgb.shape == (height, width, 3)
    assert distance.shape == (height, width)
    assert acc.shape == (height, width)
    assert semantic is None
