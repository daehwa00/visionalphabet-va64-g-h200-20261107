"""VA stem matrix exponential and compiler policy."""
import os
import torch
from torch import nn
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

def inductor_norms_enabled() -> bool:
    """Use native norm and activation ops with a Dynamo-guarded policy read."""
    policy = os.environ.get("ALPHABET_COMPILER_FEATURES", "off")
    return "inductor_norms" in [part.strip() for part in policy.split(",")]


@torch.library.custom_op("alphabet::fixed_orthogonal_exp", mutates_args=())
def _fixed_orthogonal_exp(matrix: torch.Tensor) -> torch.Tensor:
    """Evaluate the small Even42 stem exponential on the capture stream."""
    from .capture_safe_orthogonal import fixed_taylor_matrix_exp

    return fixed_taylor_matrix_exp(matrix, scaling_steps=3, compute_dtype=torch.float64)


@_fixed_orthogonal_exp.register_fake
def _fixed_orthogonal_exp_fake(matrix: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(matrix, memory_format=torch.contiguous_format)


def _save_stem_exp(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _stem_exp_adjoint(ctx, gradient):
    matrix, = ctx.saved_tensors
    adjoint = matrix.mT.contiguous()
    top = torch.cat((adjoint, gradient), dim=1)
    bottom = torch.cat((torch.zeros_like(matrix), adjoint), dim=1)
    block = torch.cat((top, bottom), dim=0)
    n = matrix.shape[0]
    return _fixed_orthogonal_exp(block)[:n, n:]


_fixed_orthogonal_exp.register_autograd(_stem_exp_adjoint, setup_context=_save_stem_exp)


class Even42StemMap(nn.Module):
    """Use the same block-exponential adjoint in both training engines."""

    def __init__(self, base: torch.Tensor):
        super().__init__()
        self.shape = base.shape
        self.register_buffer("base", base)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        lower = coordinates.tril()
        skew = lower - lower.mH
        return self.base @ _fixed_orthogonal_exp(skew)


class _Even42MatrixExpLowering(CustomGraphPass):
    def __init__(self, stem_width: int):
        self.stem_width = stem_width

    def __call__(self, graph: torch.fx.Graph) -> None:
        # Keep AOTAutograd's block exponential adjoint, including its input layout.
        # Replacing the parametrization before tracing changes BF16 gradients.
        for node in graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.linalg_matrix_exp.default:
                value = node.args[0].meta["val"]
                # AOTAutograd represents the adjoint as a 2-by-2 block exponential.
                if (
                    value.dtype == torch.float32 and value.ndim == 2
                    and value.shape[0] == value.shape[1]
                    and value.shape[0] in (self.stem_width, 2 * self.stem_width)
                ):
                    node.target = torch.ops.alphabet.fixed_orthogonal_exp.default

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,), extra=str(self.stem_width))
