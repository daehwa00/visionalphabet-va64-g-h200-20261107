"""Packed diagonal Early transport and ordered batch-slab adjoints."""

import ctypes as ct
from functools import cache, partial
from pathlib import Path

import torch
import triton
from torch import Tensor
from torch.func import vjp
from torch.library import custom_op

from alphabet.cuda_nvrtc import _CudaModule, _ensure_context
from alphabet.fused_stem_ops import _compile_source
from alphabet.nambu_cuda import SOURCE as NAMBU_SOURCE
from alphabet.nambu_readout import coefficients, components
from transport import add, conj, matrix_product, mul
from v60_paired_cuda import adjoint_with_states, paired_reference, paired_scan

ADJOINT_BATCH = 8
NATIVE_ADJOINT_BATCH = 32
SCRATCH = {(56, False): 7168, (56, True): 7168, (28, False): 3584, (28, True): 3584}


def pack_observable(layer):
    ar, ai, ore, oim = layer.observable_parameters()
    return torch.cat((ar, ai, layer.conj_anchor_re, layer.conj_anchor_im,
                      layer.vacuum_re[None], layer.vacuum_im[None],
                      ore.flatten(1).T, oim.flatten(1).T,
                      *coefficients(layer.bogoliubov_re, layer.bogoliubov_im)))


def polar_factors(xi, phase):
    return xi.exp(), (-xi).exp(), phase.cos(), phase.sin()


def write_source(direction, positive, gain):
    radius = (positive.square() + direction.square().sum(-1) + 1e-12).sqrt()
    midpoint = .5 * (gain * radius - 1)
    x, y, z = (direction * (.5 * gain).unsqueeze(-1)).unbind(-1)
    zero = torch.zeros_like(x)
    return (midpoint + z, zero), (x, -y), (x, y), (midpoint - z, zero)


def basis_entries(basis):
    return tuple(zip(*(part.unbind(-1) for part in basis.unflatten(-1, (4, 2)).unbind(-1)),
                     strict=True))


def hermitian(frame):
    return tuple(conj(frame[i]) for i in (0, 2, 1, 3))


def coefficient_planes(factors, pole):
    exp, inv, cosine, sine = factors.unbind(-1)
    zero = torch.zeros_like(sine)
    real = torch.stack((exp, cosine, cosine, inv), -1)
    imag = torch.stack((zero, -sine, sine, zero), -1)
    forward = mul(pole, (real, imag))
    reverse = mul(conj(pole), (real, torch.stack((zero, sine, -sine, zero), -1)))
    return tuple(torch.stack(p) for p in zip(forward, reverse, strict=True))


def horizontal_operands(direction, positive, gain, factors, basis, poles):
    frame = basis_entries(basis)
    rotated = matrix_product(matrix_product(hermitian(frame), write_source(direction, positive, gain), 2), frame, 2)
    real, imag = (torch.stack(p, -1) for p in zip(*rotated, strict=True))
    ar, ai, br, bi = poles.unbind(0)
    u = mul((br, bi), (real, imag)), mul((br, -bi), (real, imag))
    return *coefficient_planes(factors, (ar, ai)), *(torch.stack(p) for p in zip(*u, strict=True))


def vertical_operands(hr, hi, factors, poles):
    ar, ai, br, bi = poles.unbind(0)
    u = tuple(mul((br, -bi if d >= 2 else bi), (hr[d % 2], hi[d % 2])) for d in range(4))
    return *coefficient_planes(factors, (ar, ai)), *(torch.stack(p) for p in zip(*u, strict=True))


def project_readout(vr, vi, basis, weights, eps, coarse, dtype):
    basis = basis_entries(basis)
    entries = tuple(zip(*((v.movedim(0, 3)).unbind(-1) for v in (vr, vi)), strict=True))
    left = matrix_product(basis, entries, 2)
    right = hermitian(basis)

    def entry(row, column):
        return add(mul(left[2 * row], right[column]), mul(left[2 * row + 1], right[column + 2]))

    upper, cross, lower = entry(0, 0), entry(0, 1), entry(1, 1)
    packed = torch.cat((torch.stack((upper[0], cross[0]), -1).flatten(-2),
                        torch.stack((lower[0], cross[1]), -1).flatten(-2)), -1).to(dtype)
    result = packed_readout(packed, weights, eps)
    return result if coarse else result.to(dtype)


def packed_readout(packed, weights, eps):
    modes = weights.size(-1)
    ore = weights[18:34].T.reshape(modes, 4, 4)
    oim = weights[34:50].T.reshape(modes, 4, 4)
    vacuum = tuple(weights[16:18].unbind(0))
    _, _, _, (lr, li), (qr, qi) = components(
        packed.float(), (), (weights[:4], weights[4:8], ore, oim),
        (weights[8:12], weights[12:16]), vacuum,
        (weights[50:54], weights[54:58], weights[58:62]), eps, False,
    )
    return torch.cat(((lr + vacuum[0]) + qr, (li + vacuum[1]) + qi), -1)


def packed_readout_adjoint(packed, weights, grad, eps):
    # Disable contraction only in the readout VJP. FMA changes the result
    # at BF16 midpoints before the cotangent enters the native adjoint.
    with triton.knobs.language.scope():
        triton.knobs.language.default_fp_fusion = False
        return _packed_readout_adjoint(packed, weights, grad, eps)


@torch.compile(fullgraph=True, dynamic=False,
               options={"emulate_precision_casts": True, "max_autotune_pointwise": True,
                        "coordinate_descent_tuning": True, "compile_threads": 1})
def _packed_readout_adjoint(packed, weights, grad, eps):
    _, pullback = vjp(partial(packed_readout, weights=weights, eps=eps), packed)
    return pullback(grad)[0]


def reference(direction, positive, gain, factors, basis, poles, weights, eps, coarse, dtype):
    x, y = factors.unbind(-2)
    px, py = poles.unbind(0)
    hr, hi = paired_scan(*horizontal_operands(direction, positive, gain, x, basis, px), 2)
    vr, vi = paired_scan(*vertical_operands(hr, hi, y, py), 1, coarse)
    return project_readout(vr, vi, basis, weights, eps, coarse, dtype)


def scan_pullback(args, states, incoming, axis, coarse):
    if args[0].is_cuda:
        return adjoint_with_states(*args[:2], states, *incoming, axis, coarse)
    _, pullback = vjp(partial(paired_reference, axis=axis, coarse=coarse), *args)
    return pullback(incoming)


def coarse_quadrants(fields):
    return tuple(torch.stack(tuple(plane[d, :, 1 - d // 2::2, 1 - d % 2::2]
                                   for d in range(4))) for plane in fields)


def slab_adjoint(direction, positive, gain, factors, basis, poles, weights, grad, eps, coarse, dtype):
    x, y = factors.unbind(-2)
    px, py = poles.unbind(0)
    horizontal, source_vjp = vjp(horizontal_operands, direction, positive, gain, x, basis, px)
    hr, hi = h_states = paired_scan(*horizontal, 2)
    vertical, h_vjp = vjp(vertical_operands, hr, hi, y, py)
    v_states = paired_scan(*vertical, 1)
    vr, vi = coarse_quadrants(v_states) if coarse else v_states
    _, readout_vjp = vjp(partial(project_readout, eps=eps, coarse=coarse, dtype=dtype),
                         vr, vi, basis, weights)
    dvr, dvi, read_basis, dw = readout_vjp(grad)
    dhr, dhi, dy, dpy = h_vjp(scan_pullback(vertical, v_states, (dvr, dvi), 1, coarse))
    dr, dp, dg, dx, source_basis, dpx = source_vjp(scan_pullback(horizontal, h_states, (dhr, dhi), 2, False))
    return dr, dp, dg, torch.stack((dx, dy), -2), source_basis + read_basis, torch.stack((dpx, dpy)), dw


def rematerialized_adjoint(direction, positive, gain, factors, basis, poles, weights, grad, eps, coarse, dtype,
                           batch=ADJOINT_BATCH):
    site_gradients = []
    db, dp, dw = torch.zeros_like(basis), torch.zeros_like(poles), torch.zeros_like(weights)
    for inputs in zip(*(value.split(batch) for value in (direction, positive, gain, factors, grad)), strict=True):
        r, a, g, f, d = inputs
        sr, sa, sg, sf, cb, cp, cw = slab_adjoint(r, a, g, f, basis, poles, weights, d, eps, coarse, dtype)
        site_gradients.append((sr, sa, sg, sf))
        db, dp, dw = db + cb, dp + cp, dw + cw
    return *(torch.cat(values) for values in zip(*site_gradients, strict=True)), db, dp, dw


@custom_op("alphabet::v60_compact_early_backward", mutates_args={}, device_types=("cpu", "cuda"))
def _backward(drive: Tensor, direction: Tensor, positive: Tensor, gain: Tensor, factors: Tensor, basis: Tensor,
              poles: Tensor, weights: Tensor, projection: Tensor, grad: Tensor, eps: float, coarse: bool,
              packed: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    if drive.is_cuda:
        return native_adjoint(drive, direction, positive, gain, factors, basis, poles, weights,
                              projection, grad, eps, coarse)
    dtype = torch.bfloat16 if packed else torch.float32
    result = rematerialized_adjoint(direction, positive, gain, factors, basis,
                                    poles, weights, grad, eps, coarse, dtype)
    return tuple(t.contiguous() for t in result)


@_backward.register_fake
def _fake_backward(drive, direction, positive, gain, factors, basis, poles, weights, projection, grad,
                   eps, coarse, packed):
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format)
                 for t in (direction, positive, gain, factors, basis, poles, weights))


@cache
def _module(device):
    folder = Path(__file__).parent
    header = (folder / "v60_compact_forward.h").read_text()
    body = (folder / "v60_compact_forward.cu").read_text().split("\n", 1)[1]
    adjoint = (folder / "v60_compact_adjoint.cu").read_text().split("\n", 1)[1]
    source = "\n".join((header, body, adjoint, NAMBU_SOURCE.read_text()))
    image = _compile_source(torch.cuda.get_device_capability(device), source, fmad=False)
    return _CudaModule(image, device)


@cache
def _readout_stream(device):
    return torch.cuda.Stream(device=device)


@cache
def _transport_stream(device):
    return torch.cuda.Stream(device=device)


def _layout(drive, coarse):
    b, h, w, channels = drive.shape
    scale = 2 if coarse else 1
    return b, h // scale, w // scale, channels // 2


def launch_compact(drive, positive, gain, factors, basis, poles, weights, eps, coarse):
    b, oh, ow, modes = _layout(drive, coarse)
    length = drive.size(1)
    scratch = SCRATCH[length, coarse]
    result = drive.new_empty((b, oh, ow, 2 * modes), dtype=torch.float32 if coarse else drive.dtype)
    projection = drive.new_empty((b, oh, ow, 4, 2 * modes))
    pixels = b * oh * ow
    partials = weights.new_empty((pixels, modes, 5))
    device = drive.get_device()
    with torch.cuda.device(device):
        module = _module(device)
        _ensure_context(module.driver, device)
        stream = torch.cuda.current_stream(device).cuda_stream
        suffix = "fp32" if coarse else "bf16"
        scan, finish = f"compact_scan_{length}_{int(coarse)}", f"compact_finish_{modes}_{suffix}"
        if scan not in module.functions:
            module.load_function(scan, scratch)
        if finish not in module.functions:
            module.load_function(finish, 0)
        packed = tuple(t.contiguous() for t in (drive, gain, positive, factors, basis, poles, weights))
        ptrs = [ct.c_void_p(t.data_ptr()) for t in (*packed, partials, projection)]
        module.launch(scan, (b, modes // 2, 1), (32, 1, 1), scratch, stream, ptrs)
        module.launch(finish, (pixels, 1, 1), (modes, 1, 1), 0, stream,
                      [ct.c_void_p(partials.data_ptr()), ct.c_float(eps), ct.c_void_p(result.data_ptr())])
    return result, projection


def native_adjoint(drive, direction, positive, gain, factors, basis, poles, weights, projection, grad, eps, coarse):
    sites = tuple(torch.empty_like(t, memory_format=torch.contiguous_format)
                  for t in (direction, positive, gain, factors))
    db = torch.zeros_like(basis)
    dp = torch.zeros_like(poles)
    dw = torch.zeros_like(weights)
    inputs = drive, positive, gain, factors, projection, grad, *sites
    slabs = tuple(zip(*(value.split(NATIVE_ADJOINT_BATCH) for value in inputs), strict=True))
    device = drive.get_device()
    with torch.cuda.device(device):
        module = _module(device)
        _ensure_context(module.driver, device)
        main = torch.cuda.current_stream(device)
        readout = _readout_stream(device)
        alternate = _transport_stream(device)
        readout.wait_stream(main)
        alternate.wait_stream(main)

        def launch(name, grid, threads, tensors, scalar_args=()):
            if name not in module.functions:
                module.load_function(name, 0)
            stream = torch.cuda.current_stream(device).cuda_stream
            args = [ct.c_void_p(t.data_ptr()) for t in tensors]
            module.launch(name, grid, (threads, 1, 1), 0, stream, [*args, *scalar_args])

        def read_projection(projection, grad):
            with torch.cuda.stream(readout):
                dx, d_weights = packed_observable_backward(launch, projection, weights, grad, eps)
                ready = torch.cuda.Event()
                ready.record()
            return dx, d_weights, ready

        pending = read_projection(slabs[0][4], slabs[0][5])
        parameter_gradients = []
        for index, slab in enumerate(slabs):
            x, a, g, f, _, _, dr, da, dg, df = slab
            dx, cw, ready = pending
            if index + 1 < len(slabs):
                following = slabs[index + 1]
                pending = read_projection(following[4], following[5])
            stream = alternate if index % 2 else main
            with torch.cuda.stream(stream):
                cb, cp = native_transport_adjoint(launch, stream, ready, x, a, g, f, basis, poles,
                                                  dx, coarse, dr, da, dg, df)
            parameter_gradients.append((cb, cp, cw))
        main.wait_stream(alternate)
        for cb, cp, cw in parameter_gradients:
            for value in (cb, cp, cw):
                value.record_stream(main)
            db, dp, dw = db + cb, dp + cp, dw + cw
    return *sites, db, dp, dw


def packed_observable_backward(launch, projection, weights, grad, eps):
    dy = grad.float().contiguous()
    modes = weights.size(-1)
    pixels = projection.numel() // (8 * modes)
    per_cta = 128 // modes
    stride = 16 * per_cta
    blocks = (pixels + stride - 1) // stride
    tiles = blocks * per_cta
    pieces = weights.new_empty((tiles, weights.numel()))
    dw = torch.empty_like(weights)
    launch(f"nambu_backward_{modes}_bf16", (blocks, 1, 1), 128, (projection, weights, dy),
           (ct.c_int(pixels), ct.c_int(0), ct.c_float(eps), ct.c_void_p(0), ct.c_void_p(pieces.data_ptr())))
    launch("nambu_reduce_fp32", (weights.numel() // 32, 1, 1), 128, (pieces,),
           (ct.c_int(tiles), ct.c_int(weights.numel()), ct.c_void_p(dw.data_ptr())))
    del pieces
    return packed_readout_adjoint(projection, weights, dy, eps).contiguous(), dw


def native_transport_adjoint(launch, stream, ready, drive, positive, gain, factors, basis, poles,
                             projected_gradient, coarse, dr, da, dg, df):
    b, length, _, channels = drive.shape
    heads = channels // 4
    drive, gain, positive, factors, basis, poles = (
        tensor.contiguous() for tensor in (drive, gain, positive, factors, basis, poles)
    )
    history = factors.new_empty((b, length, length, heads, 2, 8))
    launch(f"compact_horizontal_replay_{length}", (b, length, 1), 2 * heads,
           (drive, gain, positive, factors, basis, poles, history))
    stream.wait_event(ready)
    projected_gradient.record_stream(stream)
    dh = torch.empty_like(history)
    vertical = factors.new_empty((2 * b * length, heads, 24))
    launch(f"compact_vertical_backward_{length}_{int(coarse)}", (b, length * heads // 32, 2), 32,
           (factors, basis, poles, history, projected_gradient, dh, df, vertical))
    horizontal = factors.new_empty((b * length, heads, 24))
    launch(f"compact_horizontal_backward_{length}", (b, length, 1), heads,
           (drive, gain, positive, factors, basis, poles, history, dh, dr, da, dg, df, horizontal))
    horizontal = horizontal.sum(0)
    vertical = vertical.sum(0)
    db = (horizontal[:, :8] + vertical[:, :8]).contiguous()
    dp = torch.stack(tuple(t[:, 8:].unflatten(-1, (4, 4)).transpose(0, 1) for t in (horizontal, vertical)))
    return db, dp


@custom_op("alphabet::v60_compact_early", mutates_args={}, device_types="cuda")
def _compact_op(drive: Tensor, direction: Tensor, positive: Tensor, gain: Tensor, factors: Tensor, basis: Tensor,
                poles: Tensor, weights: Tensor, eps: float, coarse: bool) -> tuple[Tensor, Tensor]:
    return launch_compact(drive, positive, gain, factors, basis, poles, weights, eps, coarse)


@_compact_op.register_fake
def _fake(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse):
    b, oh, ow, modes = _layout(drive, coarse)
    return (drive.new_empty((b, oh, ow, 2 * modes), dtype=torch.float32 if coarse else drive.dtype),
            drive.new_empty((b, oh, ow, 4, 2 * modes)))


@_compact_op.register_kernel("cpu")
def _cpu(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse):
    _, projection = _fake(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse)
    output = reference(direction, positive, gain, factors, basis, poles, weights, eps, coarse, drive.dtype)
    return output, projection


def _save(ctx, inputs, output):
    drive, direction, positive, gain, factors, basis, poles, weights, ctx.eps, ctx.coarse = inputs
    ctx.packed = drive.dtype == torch.bfloat16
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(drive, direction, positive, gain, factors, basis, poles, weights, output[1])


def _grad(ctx, grad, _projection_grad):
    return (None, *_backward(*ctx.saved_tensors, grad, ctx.eps, ctx.coarse, ctx.packed), None, None)


_compact_op.register_autograd(_grad, setup_context=_save)


def _compact(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse):
    return _compact_op(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse)[0]


def supports_compact(drive):
    supported = (drive.size(1), drive.size(-1)) in ((56, 64), (28, 128))
    return drive.is_cuda and drive.dtype == torch.bfloat16 and drive.size(1) == drive.size(2) and supported


def compact(drive, direction, positive, gain, factors, basis, poles, weights, eps, coarse):
    if supports_compact(drive):
        return _compact(drive.detach(), direction, positive, gain, factors, basis, poles, weights, eps, coarse)
    return reference(direction, positive, gain, factors, basis, poles, weights, eps, coarse, drive.dtype)
