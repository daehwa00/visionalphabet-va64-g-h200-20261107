"""Count per-image projection MACs and validate the initialized scan controls."""
import json, math
import torch
import recipe
from architecture import early_blocks, late_blocks
from alphabet.memory_backbone import SwiGLU
from v8_backbone import NANO, TRIG_RESINIT

def count(variant,classes):
    model=recipe.build(variant,'cpu',classes=classes)
    blocks={tag:b for tag,b,*_ in early_blocks(model)}
    blocks.update(late_blocks(model))
    assert len(blocks)==(12 if variant==NANO else 14)
    rows={}
    def add(name,params,macs,**kw):
        rows[name]=dict(parameters=params,partial_macs=macs,**kw)
    total=lambda m:sum(p.numel() for p in m.parameters())
    base=model.backbone
    add('stem',sum(total(m) for m in (base.stem,base.input_norm,base.precomplex_fc,base.analysis)),
        112**2*3*32*9+56**2*32*64*9)
    for tag,b in blocks.items():
        transition=tag.startswith('stage')
        stage=int(tag[-1] if transition else tag[1])
        L=56>>(stage-1)
        r=b.pole_input_projection if transition else b.reader
        f,=[m for m in b.modules() if isinstance(m,SwiGLU)]
        c,d,h=r.input_channels,f.width,f.hidden
        if variant==NANO:
            widths=(64,96,128,160)
            assert c==widths[stage-1] and d==widths[stage-1+transition] and h==2*d
        controls=b.v8_controls
        assert controls.linear and not hasattr(controls,'second_phi')
        a=math.acos(2**(-1/L))
        theta=torch.stack([controls.b_raw,controls.d_raw],dim=1).sigmoid()*math.pi
        assert (theta-torch.tensor([2*a,a])).abs().max()<3e-7
        assert r.rank==4 and r.output_modes==(32 if stage==1 else 64)
        read=L**2*r.output_modes*(4*c+72)
        post=3*(L>>transition)**2*d*h
        add(tag,total(b),read+post,C=c,D=d,hidden=h,L=L,heads=len(theta),reader_macs=read,swiglu_macs=post)
    r=base.terminal.pole_input_projection
    head=total(base.classifier)
    assert head==513*classes
    add('terminal',total(model)-sum(v['parameters'] for v in rows.values())-head,49*r.output_modes*(4*r.input_channels+72))
    add('classifier',head,512*classes)
    return dict(parameters=total(model),partial_macs=sum(v['partial_macs'] for v in rows.values()),blocks=rows)

if __name__=='__main__':
    data={v:{k:count(v,k) for k in (100,1000)} for v in (NANO,TRIG_RESINIT)}
    assert data[TRIG_RESINIT][100]['partial_macs']==475047792
    print(json.dumps(data,indent=2))
