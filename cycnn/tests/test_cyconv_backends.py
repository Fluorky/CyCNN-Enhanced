
import importlib.util

import pytest
import torch

from models.cyconvlayer import CyConv2d


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for legacy comparison"
)
def test_forward_backward_equivalence():
    if importlib.util.find_spec("CyConv2d_cuda") is None:
        pytest.skip("Legacy CUDA extension unavailable")

    torch.manual_seed(123)

    device = "cuda"

    legacy = CyConv2d(
        16, 16, kernel_size=3,
        padding=1, backend="legacy"
    ).to(device)

    optimized = CyConv2d(
        16, 16, kernel_size=3,
        padding=1, backend="torch"
    ).to(device)

    with torch.no_grad():
        optimized.weight.copy_(legacy.weight)

    x = torch.randn(
        2, 16, 32, 32, device=device
    )

    x_legacy = x.detach().clone().requires_grad_(True)
    x_torch = x.detach().clone().requires_grad_(True)

    y_legacy = legacy(x_legacy)
    y_torch = optimized(x_torch)

    torch.testing.assert_close(
        y_legacy, y_torch,
        rtol=1e-3, atol=1e-3
    )

    loss_legacy = y_legacy.square().mean()
    loss_torch = y_torch.square().mean()

    loss_legacy.backward()
    loss_torch.backward()

    torch.testing.assert_close(
        x_legacy.grad, x_torch.grad,
        rtol=1e-3, atol=1e-3
    )

    torch.testing.assert_close(
        legacy.weight.grad,
        optimized.weight.grad,
        rtol=1e-3, atol=1e-3
    )
