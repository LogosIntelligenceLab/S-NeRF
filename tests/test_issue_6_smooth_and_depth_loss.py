import importlib
import os
import sys
import types
from unittest import mock

_SNERF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "s-nerf"))
if _SNERF_DIR not in sys.path:
    sys.path.insert(0, _SNERF_DIR)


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
        np_stub.integer = int
        np_stub.random = types.SimpleNamespace(seed=lambda *a, **k: None)
        sys.modules["numpy"] = np_stub
    else:
        np_mod = sys.modules["numpy"]
        if getattr(np_mod, "_snerf_stub", False):
            np_mod.integer = int
            if not hasattr(np_mod, "random"):
                np_mod.random = types.SimpleNamespace(seed=lambda *a, **k: None)

    is_stub_np = getattr(sys.modules["numpy"], "_snerf_stub", False)
    for name in (
        "cv2",
        "PIL",
        "PIL.Image",
        "imageio",
        "matplotlib",
        "matplotlib.pyplot",
        "scipy",
        "scipy.spatial",
        "scipy.spatial.transform",
        "torchvision",
        "torchvision.models",
        "pyquaternion",
        "torch.utils.tensorboard",
    ):
        if is_stub_np:
            sys.modules.setdefault(name, types.ModuleType(name))
        else:
            try:
                importlib.import_module(name)
            except ImportError:
                sys.modules.setdefault(name, types.ModuleType(name))

    if not hasattr(sys.modules["pyquaternion"], "Quaternion"):
        sys.modules["pyquaternion"].Quaternion = object
    if not hasattr(sys.modules["matplotlib.pyplot"], "axis"):
        sys.modules["matplotlib.pyplot"].axis = None
    if not hasattr(sys.modules["scipy.spatial.transform"], "Rotation"):
        sys.modules["scipy.spatial.transform"].Rotation = object
    if not hasattr(sys.modules["torch.utils.tensorboard"], "SummaryWriter"):
        sys.modules["torch.utils.tensorboard"].SummaryWriter = object
    return torch


torch = _ensure_torch_and_deps()
loss_mod = importlib.import_module("model.loss")
loss_factory = importlib.import_module("model.loss_factory")
confidence = importlib.import_module("model.confidence")
train_mod = importlib.import_module("train")


def test_split_rgb_and_smooth_outputs_preserves_smooth_distances():
    """Regression test for #6: pred_distance_smooth must not be empty."""
    n_rgb = 16
    n_patch = 2
    patch_sz = 4
    n_smooth = n_patch * patch_sz * patch_sz
    total = n_rgb + n_smooth

    sel_coords = torch.zeros((total, 2), dtype=torch.long)
    rgb_fine = torch.rand((total, 3))
    pred_distance = torch.linspace(1.0, 10.0, total)
    pred_distance_coarse = torch.linspace(1.0, 10.0, total)
    target_depth = torch.ones((total,))
    target_s = torch.rand((total, 3))

    (
        sel_coords_smooth,
        rgb_out,
        sel_coords_out,
        pred_dist_out,
        pred_dist_coarse_out,
        pred_distance_smooth,
        target_depth_out,
        target_s_out,
    ) = train_mod.split_rgb_and_smooth_outputs(
        sel_coords,
        rgb_fine,
        pred_distance,
        pred_distance_coarse,
        target_depth,
        target_s,
        n_rgb,
    )

    assert sel_coords_smooth.shape == (n_smooth, 2)
    assert pred_distance_smooth.shape == (n_smooth,)
    assert torch.equal(pred_distance_smooth, pred_distance[n_rgb:])
    assert rgb_out.shape == (n_rgb, 3)
    assert sel_coords_out.shape == (n_rgb, 2)
    assert pred_dist_out.shape == (n_rgb,)
    assert pred_dist_coarse_out.shape == (n_rgb,)
    assert target_depth_out.shape == (n_rgb,)
    assert target_s_out.shape == (n_rgb, 3)

    args = types.SimpleNamespace(
        skymask=False,
        N_patch=n_patch,
        patch_sz=patch_sz,
        smooth_lambda=0.02,
    )
    smooth_fn = loss_factory.SmoothLoss(args)
    image = torch.rand((16, 16, 3))
    skymask = torch.zeros((16, 16), dtype=torch.bool)
    smooth_loss = smooth_fn(image, skymask, sel_coords_smooth, pred_distance_smooth)
    assert torch.isfinite(smooth_loss)


def test_calc_depth_loss_empty_mask_returns_finite_zero():
    """Empty target or backcam mask must return 0.0 instead of NaN."""
    args = types.SimpleNamespace(
        coarse_depth_mult=0.2,
        disparity_depth=True,
        depth_conf=False,
        backcam=True,
    )
    depth_loss_fn = loss_factory.DepthLoss(args)
    backcam_mask = torch.zeros((4,), dtype=torch.bool)
    target_depth = torch.tensor([1.0, 2.0, 0.0, 0.0])
    pred_distance = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    pred_distance_coarse = torch.tensor([1.0, 2.0, 3.0, 4.0])
    confidence_depends = [None, None, 0, [0]]

    loss = confidence.calc_depth_loss(
        args,
        backcam_mask,
        target_depth,
        pred_distance,
        pred_distance_coarse,
        depth_loss_fn,
        confidence_depends,
    )

    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_disparity_depth_loss_clamps_zero_predictions():
    """Disparity depth loss must remain finite when pred_distance has zeros."""
    args = types.SimpleNamespace(coarse_depth_mult=0.2, disparity_depth=True)
    depth_loss_fn = loss_factory.DepthLoss(args)
    pred = torch.tensor([0.0, 2.0])
    pred_c = torch.tensor([0.0, 2.0])
    tgt = torch.tensor([1.0, 2.0])

    loss = depth_loss_fn(pred, pred_c, tgt)
    assert torch.isfinite(loss).all()


def test_reproj_conf_and_empty_smooth_loss_avoid_zero_division_nan():
    """Constant/saturated reprojection errors and empty smooth tensors stay finite."""
    args = types.SimpleNamespace(
        skymask=False,
        N_patch=2,
        patch_sz=4,
        smooth_lambda=0.02,
    )
    smooth_fn = loss_factory.SmoothLoss(args)
    empty_coords = torch.zeros((0, 2), dtype=torch.long)
    empty_dist = torch.zeros((0,), requires_grad=True)
    empty_loss = smooth_fn(
        torch.rand((8, 8, 3)),
        torch.zeros((8, 8), dtype=torch.bool),
        empty_coords,
        empty_dist,
    )
    assert torch.isfinite(empty_loss)
    assert empty_loss.item() == 0.0

    base_img = torch.zeros((2, 2, 3))
    base_depth = torch.ones((2, 2))
    pose = torch.eye(4)
    intr = torch.eye(3)
    proj_coord = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    fake_err = {"depth": torch.tensor([0.5, 0.8])}  # both > tau=0.2 -> constant tau
    fake_mask = torch.tensor([[True, True], [False, False]])

    with mock.patch.object(loss_mod, "reproj_err", return_value=(fake_err, fake_mask)):
        confs = loss_mod.get_reproj_conf(
            modes=["depth"],
            proj_coord=proj_coord,
            base_depends=(base_img, base_depth, pose, intr),
            repj_depends=([base_img], [base_depth], [pose], [intr]),
            tau=0.2,
        )

    assert torch.isfinite(confs["depth"]).all()
