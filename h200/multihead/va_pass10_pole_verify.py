"""Compare the actual split-K pole weight gradient with an FP64 matrix product."""
import json
import torch
from va_v12_pole_grad import weight_grad

torch.manual_seed(1021)
for rows in (392, 1568, 25088, 100352):
    source = torch.randn(4, rows, 64, device="cuda", dtype=torch.bfloat16)
    gradient = (torch.randn_like(source).float() / rows).bfloat16()
    actual = weight_grad(source, gradient)
    ref = source.double().transpose(1, 2).bmm(gradient.double())
    error = (ref - actual).abs().max().item()
    result={"rows":rows,"max_abs":error}
    assert error <= 1e-6
    if rows in (25088,100352):
        from va_v12_pole_fused import joint_grad
        from alphabet.grouped_pole_gemm import grouped_pole_residual
        weight=(torch.randn(4,64,64,device="cuda")*.02).bfloat16()
        dx, dw = joint_grad(source,gradient,weight)
        expected_dx=grouped_pole_residual(gradient,weight.transpose(1,2),False)
        result["joint_weight_max_abs"]=(dw.double()-ref).abs().max().item()
        result["joint_input_max_abs"]=(dx.float()-expected_dx.float()).abs().max().item()
        assert result["joint_input_max_abs"]==0. and result["joint_weight_max_abs"]<=1e-6
    print(json.dumps(result),flush=True)
