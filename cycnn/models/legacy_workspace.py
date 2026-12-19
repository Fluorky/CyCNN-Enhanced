"""Conservative workspace bounds for the original float32 CUDA implementation."""

WORKSPACE_LIMIT = 1024 ** 3  # elements, not bytes (original 4 GiB limit)


def workspace_elements(input_shape, weight_shape, stride, padding, dilation):
    """Cover both Winograd backward phases as well as forward.

    The native Winograd dispatch ignores padding and assumes square images
    in the weight-gradient tile layout. Reject unsupported cases rather
    than guessing a different scientific result.
    """
    if len(input_shape) != 4 or len(weight_shape) != 4:
        raise ValueError("Legacy CyConv2d requires NCHW and KCRS tensors")
    n, c, h, w = map(int, input_shape)
    k, wc, r, s = map(int, weight_shape)
    if min(n, c, h, w, k, wc, r, s) <= 0 or c != wc:
        raise ValueError("Invalid legacy CyConv2d geometry")
    if stride <= 0 or dilation <= 0 or not 0 <= padding <= h:
        raise ValueError("Invalid legacy CyConv2d stride, dilation or padding")
    oh = (h + 2 * padding - dilation * (r - 1) - 1) // stride + 1
    ow = (w + 2 * padding - dilation * (s - 1) - 1) // stride + 1
    if min(oh, ow) <= 0:
        raise ValueError("Empty legacy CyConv2d output")
    # Native kernels use signed 32-bit intermediate index arithmetic.
    if max(n*c*h*w, n*k*oh*ow, k*c*r*s) >= 2**31 - 256:
        raise ValueError("Legacy CyConv2d index limit exceeded")
    if (stride, dilation, r, s) != (1, 1, 3, 3):
        return 1  # typical CUDA path does not use workspace
    if padding != 1 or h != w:
        raise ValueError("Legacy Winograd requires padding=1 and square images; use torch backend")

    def aligned(size):
        return (size + 15) // 16 * 16

    p, q = (h+3)//4, (w+3)//4
    forward = aligned(36*c*n*p*q) + aligned(36*k*n*p*q) + aligned(36*k*c)
    data_grad = 9*k*c + forward
    use_33 = ((h+1)//2)*((w+1)//2) == p*q
    ts, tp, tq = (16, (h+1)//2, (h+1)//2) if use_33 else (36, p, p)
    weight_grad = aligned(ts*c*n*tp*tq) + aligned(ts*k*n*tp*tq) + aligned(ts*k*c)
    needed = max(forward, data_grad, weight_grad)
    if needed > WORKSPACE_LIMIT:
        raise ValueError("Legacy Winograd workspace limit exceeded; reduce batch size or use torch backend")
    return needed
