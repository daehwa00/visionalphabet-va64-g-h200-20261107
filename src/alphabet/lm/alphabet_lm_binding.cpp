#include <ATen/ATen.h>
#include <torch/library.h>

at::Tensor alphabet_lm_scan_cuda(const at::Tensor&, const at::Tensor&);
std::tuple<at::Tensor, at::Tensor> alphabet_lm_adjoint_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor alphabet_lm_evolution_cuda(
    const at::Tensor& u, const at::Tensor& delta, const at::Tensor& theta,
    const at::Tensor& poles, const at::Tensor& phi);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> alphabet_lm_evolution_backward_cuda(
    const at::Tensor& u, const at::Tensor& delta, const at::Tensor& theta,
    const at::Tensor& poles, const at::Tensor& phi, const at::Tensor& states,
    const at::Tensor& gradient);
at::Tensor alphabet_lm_readout_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, double);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> alphabet_lm_readout_backward_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, double);

TORCH_LIBRARY_IMPL(alphabet_lm, CUDA, m) {
    m.impl("scan", alphabet_lm_scan_cuda);
    m.impl("adjoint", alphabet_lm_adjoint_cuda);
    m.impl("evolution", alphabet_lm_evolution_cuda);
    m.impl("evolution_backward", alphabet_lm_evolution_backward_cuda);
    m.impl("readout", alphabet_lm_readout_cuda);
    m.impl("readout_backward", alphabet_lm_readout_backward_cuda);
}
