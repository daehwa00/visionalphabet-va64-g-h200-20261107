import json,torch,ctypes,os
from va_v10_quadrature import coupling,matrix
torch.manual_seed(int(os.getenv('VA_ENERGY_SEED','725')))
rows=[]
for dtype in (torch.float64,torch.float32):
    u=torch.randn(65536,2,device='cuda',dtype=dtype);u[:256]=0
    c=torch.rand(65536,4,device='cuda',dtype=dtype);c[:,:2]*=torch.pi
    u.requires_grad_();c.requires_grad_()
    C,D=coupling(u,c)
    reference_residual=torch.linalg.matrix_norm(C@C.mT+D@D.mT-torch.eye(2,device='cuda',dtype=dtype)).max().item()
    lib=ctypes.CDLL(os.environ['ALPHABET_V10_LIBRARY'])
    fn=lib.alphabet_v10_coefficients
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
    out=torch.empty(65536,8,device='cuda',dtype=dtype)
    assert fn(u.data_ptr(),c.data_ptr(),out.data_ptr(),65536,int(dtype==torch.float64),torch.cuda.current_stream().cuda_stream)==0
    Cdev,Ddev=out.reshape(-1,2,2,2).unbind(1)
    residuals=torch.linalg.matrix_norm(Cdev@Cdev.mT+Ddev@Ddev.mT-torch.eye(2,device='cuda',dtype=dtype))
    worst=residuals.argmax().item();residual=residuals[worst].item()
    coefficient_error=max((Cdev-C).abs().max().item(),(Ddev-D).abs().max().item())
    sigma=torch.rand(65536,device='cuda',dtype=dtype)*2+1e-4
    delta=torch.rand_like(sigma)*3.9999+1e-4
    phase=torch.rand_like(sigma)*6
    rho=(-sigma*delta).exp();z=torch.stack((rho*phase.cos(),rho*phase.sin()),-1)
    zr,zi=z.unbind(-1);R=torch.stack((zr,-zi,zi,zr),-1).reshape(-1,2,2)
    excess=(torch.linalg.matrix_norm(Cdev@R,ord=2)-rho).max().item()
    grads=torch.autograd.grad((C.square()+D.square()).sum(),(u,c))
    finite=all(g.isfinite().all().item() for g in grads)
    row=dict(dtype=str(dtype),energy=residual,reference_energy=reference_residual,coefficient_error=coefficient_error,contraction_excess=excess,origin_grad_finite=finite,worst_input=u[worst].detach().tolist(),worst_controls=c[worst].detach().tolist(),worst_coefficients=out[worst].tolist())
    rows.append(row);print(json.dumps(row),flush=True)
    assert residual <= (1e-14 if dtype==torch.float64 else 1e-6)
    assert excess <= (1e-14 if dtype==torch.float64 else 1e-6) and finite
