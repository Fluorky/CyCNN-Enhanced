"""Independent CPU oracle and strict CUDA comparisons (no training data)."""
import importlib.util
import os

import numpy as np
import pytest
import torch

from models.cyconvlayer import CyConv2d


def numpy_correlation(x, w, stride, padding, dilation):
    n, c, h, width = x.shape
    k, _, r, s = w.shape
    oh = (h + 2*padding - dilation*(r-1) - 1)//stride + 1
    ow = (width + 2*padding - dilation*(s-1) - 1)//stride + 1
    y = np.zeros((n, k, oh, ow), dtype=np.float64)
    for i in range(oh):
        for j in range(ow):
            for a in range(r):
                for b in range(s):
                    row = (i*stride+a*dilation-padding) % h
                    col = j*stride+b*dilation-padding
                    if 0 <= col < width:
                        y[:, :, i, j] += x[:, :, row, col] @ w[:, :, a, b].T
    return y


@pytest.mark.parametrize("stride,padding,dilation", [(1,1,1), (2,1,1), (1,0,1), (1,2,2)])
def test_torch_matches_independent_reference(stride,padding,dilation):
    torch.manual_seed(123)
    model = CyConv2d(2,3,3,stride=stride,padding=padding,dilation=dilation,backend="torch").double()
    x = torch.randn(2,2,5,7,dtype=torch.float64)
    expected = numpy_correlation(x.numpy(),model.weight.detach().numpy(),stride,padding,dilation)
    torch.testing.assert_close(model(x), torch.from_numpy(expected), atol=1e-12,rtol=1e-12)


def test_torch_gradcheck():
    torch.manual_seed(123)
    model = CyConv2d(1,1,3,padding=1,backend="torch").double()
    x = torch.randn(1,1,3,4,dtype=torch.float64,requires_grad=True)
    # Differentiate the actual module with respect to input and weight.
    def f(x, weight):
        return torch.func.functional_call(model, {"weight": weight}, (x,))
    assert torch.autograd.gradcheck(f, (x, model.weight), fast_mode=True)


def test_checkpoint_compatibility_and_channels_last():
    torch.manual_seed(123)
    legacy = CyConv2d(2,3,3,padding=1,backend="legacy")
    model = CyConv2d(2,3,3,padding=1,backend="torch")
    model.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.randn(2,2,8,8)
    torch.testing.assert_close(model(x),model(x.contiguous(memory_format=torch.channels_last)))


def require_cuda():
    if not torch.cuda.is_available() or importlib.util.find_spec("CyConv2d_cuda") is None:
        if os.environ.get("CYCNN_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA and legacy extension are required for this gate")
        pytest.skip("CUDA and legacy extension required")


@pytest.mark.parametrize("shape,out_channels,kernel,stride,padding", [
    ((2,16,32,32),16,3,1,1),
    ((2,3,32,32),16,3,1,1),
    ((1,32,16,16),64,3,1,1),
    ((2,16,32,32),32,3,2,1),
    ((1,32,16,16),64,1,2,0),
    ((2,64,8,8),64,3,1,1),
    ((1,16,2,2),16,3,1,1),
])
def test_forward_backward_equivalence(shape,out_channels,kernel,stride,padding):
    require_cuda()
    torch.manual_seed(123)
    old_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        kwargs = dict(kernel_size=kernel, stride=stride, padding=padding)
        legacy = CyConv2d(shape[1],out_channels,backend="legacy",**kwargs).cuda()
        optimized = CyConv2d(shape[1],out_channels,backend="torch",**kwargs).cuda()
        optimized.load_state_dict(legacy.state_dict(), strict=True)
        x = torch.randn(shape,device="cuda")
        xl = x.detach().clone().requires_grad_(True)
        xt = x.detach().clone().requires_grad_(True)
        yl, yt = legacy(xl), optimized(xt)
        torch.cuda.synchronize()
        torch.testing.assert_close(yl,yt,rtol=1e-3,atol=1e-3)
        # Shared nontrivial upstream gradient: avoid mean reduction masking errors.
        grad = torch.randn_like(yt)
        yl.backward(grad)
        yt.backward(grad)
        torch.cuda.synchronize()
        torch.testing.assert_close(xl.grad,xt.grad,rtol=1e-3,atol=1e-3)
        torch.testing.assert_close(legacy.weight.grad,optimized.weight.grad,rtol=1e-3,atol=2e-3)
        assert CyConv2d._workspace.numel() < 1024**3
    finally:
        torch.backends.cudnn.allow_tf32 = old_tf32
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


def numpy_vjp(x, w, grad, stride, padding, dilation):
    """Independent scatter derivative of the forward sampling relation."""
    dx = np.zeros_like(x, dtype=np.float64)
    dw = np.zeros_like(w, dtype=np.float64)
    h, width = x.shape[2:]
    for i in range(grad.shape[2]):
        for j in range(grad.shape[3]):
            upstream = grad[:, :, i, j]
            for a in range(w.shape[2]):
                for b in range(w.shape[3]):
                    row = (i*stride+a*dilation-padding) % h
                    col = j*stride+b*dilation-padding
                    if 0 <= col < width:
                        dx[:, :, row, col] += upstream @ w[:, :, a, b]
                        dw[:, :, a, b] += upstream.T @ x[:, :, row, col]
    return dx, dw


@pytest.mark.parametrize("height,width,kernel,stride,padding,dilation", [
    (6,8,3,2,1,1),     # original stride-two defect
    (5,7,3,2,1,1),     # odd angular extent: wrap changes stride parity
    (5,7,3,1,2,2),     # padding and dilation with generic kernel
    (3,5,1,1,2,1),     # several output rows contribute to one input row
    (4,7,3,2,2,1),     # stride and padding interact
    (5,7,1,3,0,1),     # sparse stride-three sampling
    (5,7,3,3,1,1),     # nontrivial stride-three boundary
])
def test_legacy_typical_against_independent_gradient_oracle(
    height,width,kernel,stride,padding,dilation
):
    require_cuda()
    rng = np.random.default_rng(42)
    # Small integers give exactly representable forward and VJP sums in FP32.
    x = rng.integers(-2,3,(1,2,height,width)).astype(np.float32)
    w = rng.integers(-2,3,(3,2,kernel,kernel)).astype(np.float32)
    expected = numpy_correlation(x,w,stride,padding,dilation)
    g = rng.integers(-2,3,expected.shape).astype(np.float32)
    dx,dw = numpy_vjp(x,w,g,stride,padding,dilation)
    model = CyConv2d(2,3,kernel,stride=stride,padding=padding,
                     dilation=dilation,backend="legacy").cuda()
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(w).cuda())
    xt = torch.from_numpy(x).cuda().requires_grad_(True)
    y = model(xt)
    y.backward(torch.from_numpy(g).cuda())
    torch.cuda.synchronize()
    np.testing.assert_array_equal(y.detach().cpu().numpy(),expected)
    np.testing.assert_array_equal(xt.grad.cpu().numpy(),dx)
    np.testing.assert_array_equal(model.weight.grad.cpu().numpy(),dw)


def test_cuda_bf16_torch_backend():
    require_cuda()
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable on this device")
    torch.manual_seed(123)
    model = CyConv2d(16,16,3,padding=1,backend="torch").cuda()
    x = torch.randn(2,16,16,16,device="cuda",requires_grad=True)
    with torch.autocast(device_type="cuda",enabled=False):
        expected = model(x).detach()
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        actual = model(x)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(),expected,rtol=0.03,atol=0.03)
    actual.float().square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(model.weight.grad).all()
