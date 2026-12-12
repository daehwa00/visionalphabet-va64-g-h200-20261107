"""Complex fields at the shared Late observation and their rank diagnostics."""
import torch
from alphabet.bdg_nambu_readout import bogoliubov_coefficients


def prepared_states(collapse, paths):
    mixed = collapse._mix_paths_grouped(paths).movedim(0, -1)
    packed = mixed.reshape(*mixed.shape[:-2], 2, 32, 4)
    real, imag = packed.float().unbind(-3)
    field = torch.complex(real, imag).flatten(-2).transpose(-1,-2)
    channel = torch.complex(*collapse.channel_weights())
    # The runtime uses the conjugated coefficient on each source channel.
    field = field.unflatten(-2, (32, 4))
    correction = torch.einsum("...psd,psg->...pgd", field, channel.conj())
    mixed = (field + correction).flatten(-3,-2)
    real, imag = mixed.real, mixed.imag
    c, sr, si = (t.T for t in bogoliubov_coefficients(collapse.bogoliubov_re, collapse.bogoliubov_im,
                                                     collapse.bogoliubov_beta_max))
    return torch.complex((c + sr) * real + si * imag, si * real + (c - sr) * imag)


def hermitian_forms(collapse):
    real, imag = collapse.reconstructed()
    matrix = torch.complex(real.double(), imag.double())
    return (matrix + matrix.mH) * .5, (matrix - matrix.mH) * -.5j


def gram_metrics(first, second):
    a, b = first.abs().square().sum(-1), second.abs().square().sum(-1)
    dot = (first.conj() * second).sum(-1)
    trace = a + b
    denom = a.square() + b.square() + 2 * dot.abs().square()
    rank = trace.square() / torch.where(denom > 0, denom, 1.)
    cosine_denom = (a * b).sqrt()
    cosine = dot.abs() / torch.where(cosine_denom > 0, cosine_denom, 1.)
    return rank, cosine, (a, b)
