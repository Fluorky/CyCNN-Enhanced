
# cycnn/models/cyconvlayer.py

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class CyConv2dFunction(Function):
    @staticmethod
    def forward(ctx, input, weight, workspace,
                stride=1, padding=0, dilation=1):
        import CyConv2d_cuda

        ctx.save_for_backward(input, weight)
        ctx.workspace = workspace
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation

        return CyConv2d_cuda.forward(
            input, weight, workspace,
            stride, padding, dilation
        )

    @staticmethod
    def backward(ctx, grad_output):
        import CyConv2d_cuda

        input, weight = ctx.saved_tensors

        grad_input, grad_weight = CyConv2d_cuda.backward(
            input,
            grad_output.contiguous(),
            weight,
            ctx.workspace,
            ctx.stride,
            ctx.padding,
            ctx.dilation
        )

        return grad_input, grad_weight, None, None, None, None


class CyConv2d(nn.Module):
    _workspace = None
    _workspace_numel = 1024 * 1024 * 1024

    @staticmethod
    def _get_workspace(input):
        if not input.is_cuda:
            raise RuntimeError(
                "Legacy CyConv2d requires a CUDA tensor."
            )

        if (
            CyConv2d._workspace is None
            or CyConv2d._workspace.device != input.device
        ):
            CyConv2d._workspace = torch.zeros(
                CyConv2d._workspace_numel,
                dtype=torch.float32,
                device=input.device
            )

        return CyConv2d._workspace

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        backend=None
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.backend = (
            backend or os.environ.get(
                "CYCNN_CONV_BACKEND", "legacy"
            )
        ).lower()

        if self.backend not in ("legacy", "torch"):
            raise ValueError(
                f"Unsupported CyConv2d backend: {self.backend}"
            )

        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size
            )
        )

        nn.init.xavier_uniform_(self.weight)

    def _torch_forward(self, input):
        x = input
        p = self.padding

        if p > 0:
            # Zero padding along width
            x = F.pad(x, (p, p, 0, 0))

            # Circular padding along height
            x = F.pad(
                x,
                (0, 0, p, p),
                mode="circular"
            )

        return F.conv2d(
            x,
            self.weight,
            bias=None,
            stride=self.stride,
            padding=0,
            dilation=self.dilation
        )

    def forward(self, input):
        if self.backend == "torch":
            return self._torch_forward(input)

        workspace = self._get_workspace(input)

        return CyConv2dFunction.apply(
            input,
            self.weight,
            workspace,
            self.stride,
            self.padding,
            self.dilation
        )

    def extra_repr(self):
        return (
            f"C={self.in_channels}, "
            f"K={self.out_channels}, "
            f"kernel={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"dilation={self.dilation}, "
            f"backend={self.backend}"
        )
