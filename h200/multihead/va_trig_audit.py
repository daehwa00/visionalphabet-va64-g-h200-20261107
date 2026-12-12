"""FP32 activation, coupling and Rank-2 PSD audit of the E100 RAW model."""
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from alphabet.image_layers import fold_terminal_rms_for_inference
from alphabet.softball_ref3x3_fast import normalize
from architecture import early_blocks, late_blocks
import evaluation
import suite
import v8_backbone
from va_v10_quadrature import multiply
from va_trig_experiment import DATA, ROOT, VARIANT, Journal, load_raw, save_json
from va_trig_preflight import coefficients
from va_v12_states import prepared_states

ENERGY_IMAGES = 8


def native_residual(drive, control):
    c, d = coefficients(drive, control)
    identity = torch.eye(2, device=drive.device, dtype=drive.dtype)
    residual = float(torch.linalg.matrix_norm(c @ c.mT + d @ d.mT - identity).max())
    return c, d, residual


def scan_energy(drive, poles, controls, early):
    drive = drive[:ENERGY_IMAGES]
    if early:
        drive = torch.stack(drive.chunk(2, -1), -1)
    else:
        normalized = normalize(drive)
        real, imag = normalized.chunk(2, -1)
        a, b = torch.complex(real, imag).unflatten(-1, (32, 2)).unbind(-1)
        drive = .5 * torch.stack((a.conj(), b.conj(), a, a.abs().square().to(a.dtype),
                                  a * b.conj(), b, a.conj() * b,
                                  b.abs().square().to(b.dtype)), -1)
        drive = torch.view_as_real(drive.flatten(-2))
    control = controls.expand(*drive.shape[:-1], 4)
    worst_x = worst_y = 0.
    for direction in range(4):
        dims = tuple(dim for bit, dim in ((1, 2), (2, 1)) if direction & bit)
        u = drive.flip(dims)
        c, d, res = native_residual(u, control)
        worst_x = max(worst_x, res)
        px, _, wx, _ = poles[:, direction].unbind(-2)
        write = (d @ multiply(wx, u).unsqueeze(-1)).squeeze(-1)
        state = torch.zeros_like(u[:, :, 0])
        x = []
        for carry, force in zip(c.unbind(2), write.unbind(2), strict=True):
            state = (carry @ multiply(px, state).unsqueeze(-1)).squeeze(-1) + force
            x.append(state)
        _, _, res = native_residual(torch.stack(x, 2), control)
        worst_y = max(worst_y, res)
    return dict(x_native=worst_x, y_native_with_serial_x=worst_y, maximum=max(worst_x,worst_y),
                images=len(drive))


def inspect_parameters(block):
    controls = block.v8_controls
    theta = torch.pi * torch.stack((controls.b_raw, controls.d_raw), -1).sigmoid()
    report = dict(theta_mean_rad=theta.mean(0).tolist(), theta_head_std_rad=theta.std(0, correction=0).tolist(),
                  theta_spatial_std_rad=[0., 0.], theta_inversion_fraction=(theta.cos()<0).float().mean(0).tolist(),
                  anisotropy_mean_abs_rad=float((theta[:,0]-theta[:,1]).abs().mean()),
                  parameter_nan=sum(int(p.isnan().sum()) for p in block.parameters()),
                  parameter_inf=sum(int(p.isinf().sum()) for p in block.parameters()),
                  theta_nan=int(theta.isnan().sum()), theta_inf=int(theta.isinf().sum()))
    return report


def early_terms(u, weight):
    lane = weight.shape[0]
    # Uncollapsed serial output already includes directional variance normalization.
    real,imag = u.chunk(2,-1)
    z = torch.complex(real.float(),imag.float())
    packed = weight.reshape(lane,62)
    a = torch.view_as_complex(packed[:,:8].reshape(lane,4,2).contiguous()).T
    b = torch.view_as_complex(packed[:,8:16].reshape(lane,4,2).contiguous()).T
    s = torch.view_as_complex(packed[:,18:26].reshape(lane,4,2).contiguous()).T
    matrix = torch.view_as_complex(packed[:,26:58].reshape(lane,4,4,2).contiguous())
    c = packed[:,58:].T
    x = z*c+s*z.conj()
    linear=(a.conj()*z+b.conj()*z.conj()).sum(-2)
    form=torch.einsum("...di,ide,...ei->...i",x.conj(),matrix,x)
    denominator=(x.real.square()+x.imag.square()).mean(-2).add(1e-6).rsqrt()
    return linear,form*denominator


@torch.inference_mode()
def run():
    device=suite.configure_runtime()
    model=load_raw(device)
    model.load_state_dict(torch.load(ROOT/"frozen-fp32.pt",weights_only=True,map_location="cpu")["model"])
    fold_terminal_rms_for_inference(model)
    blocks=dict([(tag,block) for tag,block,*_ in early_blocks(model)]+list(late_blocks(model)))
    late=dict(late_blocks(model))
    rows={tag:inspect_parameters(block) for tag,block in blocks.items()}
    sums={tag:dict(linear=0.,quadratic=0.,sites_per_mode=0,max_native_error=0.) for tag in blocks}
    active=None
    samples=0
    correct=0
    ce=0.
    early_kernel=v8_backbone.serial_early_collapse
    late_kernel=v8_backbone.serial_late_raw

    def select(name,module,inputs,output):
        nonlocal active
        active=name

    def aggregate(name,l,q,actual=None):
        assert l.isfinite().all() and q.isfinite().all(),name
        entry=sums[name]
        entry["linear"]+=float((l.real.square()+l.imag.square()).sum(dtype=torch.float64))
        entry["quadratic"]+=float((q.real.square()+q.imag.square()).sum(dtype=torch.float64))
        entry["sites_per_mode"]+=l.numel()//l.shape[-1]
        if actual is not None:
            entry["max_native_error"]=max(entry["max_native_error"],float((l+q-actual).abs().max()))

    def early(drive,poles,controls,inverse,weight,coarse,**kwargs):
        tag=active
        row=rows[tag]
        if "energy" not in row:
            row["energy"]=scan_energy(drive,poles,controls,True)
        output=early_kernel(drive,poles,controls,inverse,weight,coarse,**kwargs)
        fields=v8_backbone.serial_early(drive,poles,controls,inverse,coarse,**kwargs)
        if not coarse:
            fields=fields[..., [0,2,1,3], :]
        l,q=early_terms(fields,weight)
        vacuum=torch.view_as_complex(weight[:,16:18].contiguous())
        aggregate(tag,l,q,torch.complex(*output.chunk(2,-1))-vacuum)
        return output

    def late_observation(drive,poles,controls,*args,**kwargs):
        tag=active
        row=rows[tag]
        first="energy" not in row
        if first:
            row["energy"]=scan_energy(drive,poles,controls,False)
        fields=late_kernel(drive,poles,controls,*args,**kwargs)
        collapse=late[tag].path_collapse
        z=prepared_states(collapse,fields)
        ar,ai,re,im=collapse.observable_parameters()
        anchor=torch.complex(ar,ai).T
        l=(anchor.conj()*z).sum(-1)
        q=torch.einsum("...mi,mij,...mj->...m",z.conj(),torch.complex(re,im),z)
        expected=torch.complex(*collapse.collapse_grouped(fields).chunk(2,-1)) if first else None
        aggregate(tag,l,q,expected)
        return fields

    handles=[]
    for name,block in blocks.items():
        handles.append(block.v8_controls.register_forward_hook(partial(select,name)))
        def activation(module,inputs,out,tag=name):
            value=out[0] if isinstance(out,tuple) else out
            row=rows[tag]
            row["activation_nan"]=row.get("activation_nan",0)+int(value.isnan().sum())
            row["activation_inf"]=row.get("activation_inf",0)+int(value.isinf().sum())
            if row["activation_nan"] or row["activation_inf"]:
                raise FloatingPointError(tag)
        handles.append(block.register_forward_hook(activation))

    loader=evaluation.sequential_loader(DATA,"val",workers=4,batch_size=32,persistent=True)
    try:
        with patch.object(v8_backbone,"serial_early_collapse",early), \
             patch.object(v8_backbone,"serial_late_raw",late_observation):
            for x,y in suite.data.device_batches(loader,device,channels_last=True):
                assert not Path("STOP").exists()
                output=model(x)[0]
                assert output.dtype==torch.float32 and output.isfinite().all()
                correct+=int((output.argmax(-1)==y).sum())
                ce+=float(torch.nn.functional.cross_entropy(output.double(),y,reduction="sum"))
                samples+=len(y)
                if samples%512==0:
                    print(f"Audited {samples} images",flush=True)
    finally:
        for h in handles:
            h.remove()
        suite.data.close_persistent_loader(loader)
    assert samples==5000 and len(rows)==14
    for tag,row in rows.items():
        term=sums[tag]
        assert term["sites_per_mode"]>=samples and term["max_native_error"]<=1e-4
        row.update(energy_residual_max=row["energy"]["maximum"], quadratic_to_linear_norm_ratio=
                   (term["quadratic"]/term["linear"])**.5, readout_term_norms=dict(
                   linear=term["linear"]**.5,quadratic=term["quadratic"]**.5,
                   sites_per_mode=term["sites_per_mode"],max_native_error=term["max_native_error"]))
    save_json(ROOT/"audit.json",dict(samples=samples,energy_images_per_block=ENERGY_IMAGES,precision="full_fp32",
                                    accuracy=correct/samples,ce=ce/samples,blocks=rows))


if __name__=="__main__":
    run()
