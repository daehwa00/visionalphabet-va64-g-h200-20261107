"""Single-tile Late transport for the three controller families."""

import math

import torch

from lorentz import collapse_lanes, late_lanes, source_entries, states
from transport import unitary
import v63_tile as native


class TorqueController(torch.nn.Module):
    """One learned raw precession scalar per head."""

    def __init__(self, heads):
        super().__init__()
        self.phi = torch.nn.Parameter(torch.zeros(heads))

    def forward(self):
        zero = self.phi.new_zeros((self.phi.numel(), 20))
        return torch.cat((zero, self.phi[:, None], torch.zeros_like(self.phi[:, None])), -1)


def head_major(t):
    return t.movedim(3, 1).contiguous()


def pack_frame(entries):
    return torch.stack(tuple(torch.stack(p, -1) for p in entries), -2)


def diagonals(raw, axes):
    from v60_transport import controls, polar_factors

    packed = []
    for coords, axis in zip(raw, axes, strict=True):
        xi, rotation, _ = controls(coords, axis[0])
        exp, inv, cosine, sine = polar_factors(xi, rotation)
        zero = torch.zeros_like(exp)
        packed.append(torch.stack((torch.stack((exp, cosine, cosine, inv), -1),
                                   torch.stack((zero, -sine, sine, zero), -1)), -1))
    return head_major(torch.stack(packed, -3))


def inputs(block, centered, positive, direction, query, axes, unified):
    from v60_transport import bounded_source, in_scan_order, input_frame, scan_coefficients

    u = head_major(torch.stack(in_scan_order(centered), -1))
    q = head_major(torch.stack(native.normalize_query(query, unified), -1))
    poles, weights = scan_coefficients(axes)
    packed_axes = torch.stack(tuple(torch.stack((torch.stack(p, -1), torch.stack(w, -1)), 1)
                                    for p, w in zip(poles, weights, strict=True)), 1).contiguous()
    features, h = bounded_source(positive, direction)
    controller = getattr(block, "v60_transport", None)
    empty = u.new_empty((0,))
    basis = memory = packed_features = empty
    axis = getattr(block, "late_first_axis", 0)
    if hasattr(block, "memory_transport"):
        static_first = getattr(block, "pass1_mode", "learned") == "static"
        pass2 = getattr(block, "pass2_mode", "full")
        if pass2 == "torque_only":
            mode = native.STATIC_TORQUE if static_first else native.TORQUE
        elif pass2 == "no_torque":
            mode = native.STATIC_NO_TORQUE if static_first else native.NO_TORQUE
        else:
            mode = native.STATIC_MEMORY if static_first else native.MEMORY
        if static_first:
            frames = empty
        else:
            first = pack_frame(input_frame(block.transport(features), axes[axis][0], h))
            other = torch.zeros_like(first)
            frames = head_major(torch.stack((other, first) if axis else (first, other), -3))
        control = block.memory_transport
        if pass2 == "torque_only":
            memory = control()
        else:
            cap = (math.log(.995) - axes[1 - axis][0][..., :2].amax(-1)).clamp(0., 1.5)
            rows = torch.cat((control.weight, control.bias[..., None]), -1)
            if pass2 == "no_torque":
                rows = torch.cat((rows, torch.zeros_like(rows[:, :1])), 1)
            memory = torch.cat((rows.flatten(-2), cap[..., None]), -1).contiguous()
        packed_features = head_major(features)
    elif controller is not None and controller.kind == "diagonal":
        mode = native.DIAGONAL
        basis = pack_frame(unitary(.5 * controller.axis, global_phase=False, reverse=False)).contiguous()
        frames = diagonals(controller(features).unflatten(-1, (2, 2)).unbind(-2), axes)
    else:
        mode = native.INPUT
        if controller is None:
            eye = torch.eye(2, device=u.device, dtype=u.dtype).flatten()
            frames = torch.stack((eye, torch.zeros_like(eye)), -1).expand(*u.shape[:4], 2, 4, 2)
        else:
            coords = controller(features).unflatten(-1, (2, 2)).unbind(-2)
            frames = head_major(torch.stack(tuple(pack_frame(input_frame(raw, ax[0], h))
                                                  for raw, ax in zip(coords, axes, strict=True)), -3))
    return (u, q, frames, basis, packed_axes, packed_features, memory), mode, axis


def rel_anchor(block, centered, query, axes):
    fields, _ = states(centered, axes, coarse=False, early=False, scan=block.pole_scan)
    return late_lanes(fields, centered, query, True)


def lanes_from_tile(packed):
    return packed.permute(0, 2, 3, 4, 1, 5, 6).unbind(-1)


def reference_origin(block, args, mode, axis, unified, packed, centered, query, axes):
    # Anchor the CPU comparison to the archived static scan's association order.
    # This adds an input-dependent, controller-independent roundoff correction.
    # The corrected value retains both input and controller derivatives.
    u, q, frames, basis, poles, features, memory = args
    eye = torch.eye(2, device=u.device, dtype=u.dtype).flatten()
    frames_at_origin = (torch.stack((eye, torch.zeros_like(eye)), -1).expand_as(frames)
                        if frames.numel() else frames)
    memory_at_origin = torch.cat((torch.zeros_like(memory[..., :21]), memory[..., 21:]), -1)
    static = native.tile(u, q, frames_at_origin, basis, poles, features, memory_at_origin, mode, axis, unified)
    delta = lanes_from_tile(packed - static)
    anchor = rel_anchor(block, centered, query, axes)
    return tuple(a + d for a, d in zip(anchor, delta, strict=True))


def late_forward(block, source):
    if not source.is_cuda and hasattr(block, "v60_transport"):
        from v60_transport import late_forward as archived

        return archived(block, source)
    drive = block.reader(source)
    gain, write_axis = block.write_adapter(source)
    centered, (positive, _, _, direction), query = source_entries(drive, gain, write_axis)
    from lorentz import generators

    axes = generators(block.pole_scan, early=False)
    unified = getattr(block, "obs_mode", "relread") == "unified_rq"
    args, mode, axis = inputs(block, centered, positive, direction, query, axes, unified)
    if drive.is_cuda and drive.dtype == torch.bfloat16:
        grouped = native.tile(*args, mode, axis, unified, True)
        collapsed = block.path_collapse.collapse_grouped(grouped)
        injected = block.memory_projection(collapsed.to(drive.dtype))
        return block.post_fusion.forward_residual_packed(source, injected)
    packed = native.tile(*args, mode, axis, unified)
    if not drive.is_cuda and mode >= native.MEMORY and not unified:
        lanes = reference_origin(block, args, mode, axis, unified, packed, centered, query, axes)
    else:
        lanes = lanes_from_tile(packed)
    return collapse_lanes(block, source, drive, lanes)
