import torch as t, json
import va_v10_serial as native
t.manual_seed(501)
t.set_default_device('cuda')
def ref(u,p,c,late):
    if late:
        a,b=t.view_as_complex(u).unbind(-1)
        drive=t.stack([a.conj(),b.conj(),a,a.abs()**2,a*b.conj(),b,a.conj()*b,b.abs()**2],-1).flatten(-2)*.5
        v=t.stack([t.ones_like(a),a,b],-1)*2**-.5
    else:drive=t.complex(*u.chunk(2,-1))
    k,g,phi=c.T
    rot=t.polar(t.ones_like(phi),phi)
    def scan(x,z,w,axis):
        hist=[]
        s=0.
        for part in x.unbind(axis):
            q=w*part
            r=q.real.square()+q.imag.square()
            a=z*s
            vrot=rot*q
            s=a+vrot*(k*(g*r-(vrot.conj()*a).real)/(r+1e-4))
            hist.append(s)
        return t.stack(hist,axis)
    out=[]
    for i in (0,2,1,3):
        flip=[d for d in (1,2) if i&(3-d)]
        x,y,wx,wy=t.view_as_complex(p[:,i]).unbind(-1)
        r=scan(scan(drive.flip(flip),x,wx,2),y,wy,1).flip(flip)
        if late:
            m=r.unflatten(-1,(-1,8))
            matrix=t.cat([t.zeros_like(m[...,:1]),m],-1).unflatten(-1,(3,3))
            obs=2*(matrix*v.unsqueeze(-2)).sum(-1)-v*v.abs().square().sum(-1,keepdim=True)
            r=t.cat([obs,m[...,4:5]],-1).movedim(-1,0)
        out.append(t.cat([r.real,r.imag],-1))
    return t.stack(out,-2)
def check(late,paired=False):
    n=7 if late else 28
    l=256 if late else 64
    u=t.randn(1,n,n,*((32,2,2) if late else (2*l,)))*.3
    p=t.randn(l,4,4,2)*.1
    p[...,0]+=.63
    if paired:p[:,2:,::2]=p[:,:2,::2]
    c=t.rand(l,3)
    c[:,0]=c[:,0]*1.6+.1
    c[:,1]+=.5
    c[:,2]*=t.pi
    args=[z.requires_grad_() for z in (u,p,c)]
    dbl=[z.detach().double().requires_grad_() for z in args]
    packed=t.stack((c[:,0],c[:,1],c[:,2].cos(),c[:,2].sin()),-1)
    y=native.late(u,p,packed,False,True,paired) if late else native.early(u,p,packed,t.ones(n,n,l,4),False,paired)
    Y=ref(*dbl,late)
    w=t.randn_like(y)
    def get(y,args):
        du,dp,dc=t.autograd.grad(y,args,w)
        if paired:
            dp[:,:2,::2]+=dp[:,2:,::2]
            dp[:,2:,::2]=0
        return y,du,dp,*dc.T
    stats={}
    for key,a,b in zip(['out','du','dpole','dkappa','dg','dphi'],get(y,args),get(Y,dbl)):
        err=(a.double()-b).abs()
        stats[key]=dict(abs=err.max().item(),rel=(err/b.abs().clamp_min(1e-12)).max().item(),relative_inf=(err.max()/b.abs().max()).item())
    checks.append(dict(paired=paired,late=late,errors={k:v["relative_inf"] for k,v in stats.items()}))
    assert max(x['relative_inf'] for x in stats.values())<2e-5
checks=[]
for late in (False,True):
    for paired in (False,True):
        check(late,paired)
with open("parity.json","w") as f:json.dump(checks,f)
