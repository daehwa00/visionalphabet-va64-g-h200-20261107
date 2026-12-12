import os, json, sys
from pathlib import Path

import torch
import recipe, suite, v8_backbone
from va_coherent_carry import scan, CoherentCarry
from va_v10_normalized_serial import late_raw
from va_v103_checks_parent import carry_identity, carry_adjoint, forward_contract, compiled_gradients

def mixed_reference(u,z,w):
    previous=z.flatten(-3,-2)
    zr,zi=previous.unbind(-1)
    a,b=u.float().chunk(2,-1)
    c,d,co,si=w.unbind(-1)
    return torch.cat((c*a+d*(co*zr-si*zi),c*b+d*(si*zr+co*zi)),-1).to(u.dtype)

def precision(n,dtype):
    torch.manual_seed(73)
    u=(torch.randn(2,n,n,128,device="cuda")*.1).to(dtype).requires_grad_()
    z=torch.randn(2,n,n,32,2,2,device="cuda").requires_grad_()
    link=CoherentCarry(64).cuda()
    link.r.data.uniform_(-.7,.7)
    w=link.weights()
    p=v8_backbone._axis_poles(*(torch.randn(256,2,device="cuda")*.2 for _ in range(4))).requires_grad_()
    c=torch.tensor([.7,.35,.31,.1],device="cuda").repeat(256,1).requires_grad_()
    out=scan(u,p,c,z,w,True,False)[0]
    ref=late_raw(mixed_reference(u,z,w),p,c,True,paired=True)
    v=torch.randn_like(out)/out.numel()**.5
    prm=(u,z,p,c,link.r,link.phi)
    ga=torch.autograd.grad(out,prm,v,retain_graph=True)
    gb=torch.autograd.grad(ref,prm,v)
    errors=[(a.float()-b.float()).abs().max().item() for a,b in zip(ga,gb)]
    diff=(out.float()-ref.float()).abs().max().item()
    print(json.dumps(dict(n=n,dtype=str(dtype),component="fused_link",forward=diff,grad_errors=errors)),flush=True)
    assert max(errors)<1e-6 and diff<=(1e-6 if dtype==torch.float32 else .0005)

def val():
    from alphabet.image_layers import fold_terminal_rms_for_inference
    from va_trig_experiment import DATA
    import evaluation
    from v8_backbone import TRIG_RESINIT, COHERENT_CARRY
    base=recipe.build(TRIG_RESINIT,"cuda").eval()
    model=recipe.build(COHERENT_CARRY,"cuda").eval()
    checkpoint=next((Path.home()/"daehwa/experiments").glob("in100-va-v10-trig*/run/frozen-fp32.pt"))
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)["model"]
    base.load_state_dict(state)
    missing,extra=model.load_state_dict(state,strict=False)
    assert len(missing)==14 and all(".coherent_carry." in k for k in missing) and not extra
    del state
    for m in (base,model): fold_terminal_rms_for_inference(m)
    loader=evaluation.sequential_loader(DATA,"val",workers=4,batch_size=128)
    hits=[0,0];ce=[0.,0.];delta=0.;samples=0
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for x,y in suite.data.device_batches(loader,torch.device("cuda"),channels_last=True):
            a,b=base(x)[0],model(x)[0]
            delta=max(delta,float((a-b).abs().max()))
            for j,z in enumerate((a,b)):
                hits[j]+=int((z.argmax(-1)==y).sum());ce[j]+=float(torch.nn.functional.cross_entropy(z.float(),y,reduction="sum"))
            samples+=len(y)
    print(json.dumps(dict(component="accuracy_at_zero",samples=samples,hits=hits,ce=[x/samples for x in ce],max_logit_delta=delta,checkpoint=str(checkpoint))),flush=True)
    assert samples==5000 and hits[0]==hits[1] and delta==0

if __name__=="__main__":
    torch.manual_seed(501)
    suite.configure_runtime()
    action=sys.argv[1]
    if action=="numerics":
        carry_identity();carry_adjoint()
        for n in (7,14):
            for dtype in (torch.float32,torch.bfloat16): precision(n,dtype)
        forward_contract()
    elif action=="sanitizer":
        carry_adjoint()
        for n in (7,14):precision(n,torch.bfloat16)
    elif action=="gradients":compiled_gradients()
    elif action=="accuracy":val()
