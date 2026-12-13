"""Pack signed 2-D poles and zero-order hold factors with their pullback."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch import Tensor
from torch.library import triton_op,wrap_triton


@triton.jit
def _pack_axis(X,Fields,DX,rows,entries:tl.constexpr,pitch:tl.constexpr,
               axis:tl.constexpr,B:tl.constexpr,BACK:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    mask=i<rows
    j=(i//entries*pitch+i%entries)*2
    r=tl.load(X+j,mask,1.).to(tl.float32)
    t=tl.load(X+j+1,mask,0.).to(tl.float32)
    norm=r*r+t*t
    u=.5*libdevice.log(norm)
    v=libdevice.atan2(t,r)
    den=u*u+v*v
    small=den<1.e-6
    safe=tl.where(small,1.,den)
    a=(r-1.)*u+t*v
    b=t*u-(r-1.)*v
    cr=u*u-v*v
    ci=u*v+v*u
    if BACK:
        dr=tl.full((B,),0.,tl.float32)
        dt=tl.full((B,),0.,tl.float32)
        da=tl.full((B,),0.,tl.float32)
        db=tl.full((B,),0.,tl.float32)
    else:
        hr=tl.where(small,1.+u/2+tl.div_rn(cr,6.)+tl.div_rn(cr*u-ci*v,24.),tl.div_rn(a,safe))
        hi=tl.where(small,v/2+tl.div_rn(ci,6.)+tl.div_rn(cr*v+ci*u,24.),tl.div_rn(b,safe))
    for q in tl.static_range(4):
        offset=i*32+q*8+axis*2
        sign=1.-2.*((q>>axis)&1)
        if BACK:
            dr+=tl.load(Fields+offset,mask,0.)
            dt+=tl.load(Fields+offset+1,mask,0.)*sign
            da+=tl.load(Fields+offset+4,mask,0.)
            db+=tl.load(Fields+offset+5,mask,0.)*sign
        else:
            tl.store(Fields+offset,r,mask)
            tl.store(Fields+offset+1,t*sign,mask)
            tl.store(Fields+offset+4,hr,mask)
            tl.store(Fields+offset+5,hi*sign,mask)
    if BACK:
        # Differentiate the same quotient or cubic used by the forward path.
        pa=tl.where(small,0.,tl.div_rn(da,safe))
        pb=tl.where(small,0.,tl.div_rn(db,safe))
        ds=-(pa*a+pb*b)/safe
        sr=.5+u/3+cr/8
        si=v/3+ci/8
        du=tl.where(small,da*sr+db*si,pa*(r-1.)+pb*t+2.*u*ds)
        dv=tl.where(small,db*sr-da*si,pa*t-pb*(r-1.)+2.*v*ds)
        dr+=pa*u-pb*v+(du*r-dv*t)/norm
        dt+=pa*v+pb*u+(du*t+dv*r)/norm
        tl.store(DX+j,dr,mask)
        tl.store(DX+j+1,dt,mask)


@triton.jit
def _pack_axes(x,y,poles,gx,gy,rows,entries:tl.constexpr,pitch:tl.constexpr,
               B:tl.constexpr,BACK:tl.constexpr):
    if tl.program_id(1)==0:
        _pack_axis(x,poles,gx,rows,entries,pitch,0,B,BACK)
    else:
        _pack_axis(y,poles,gy,rows,entries,pitch,1,B,BACK)


@triton_op("alphabet_v14::pack_axes",mutates_args=())
def pack_axes(x:Tensor,y:Tensor,entries:int)->Tensor:
    rows=x.shape[0]*entries
    poles=x.new_empty((rows,4,4,2))
    wrap_triton(_pack_axes)[(triton.cdiv(rows,64),2)](
        x,y,poles,x,y,rows,entries,x.shape[1],64,False,num_warps=2,enable_fp_fusion=False)
    return poles


@triton_op("alphabet_v14::axes_vjp",mutates_args=())
def axes_vjp(x:Tensor,y:Tensor,g:Tensor,entries:int)->tuple[Tensor,Tensor]:
    rows=x.shape[0]*entries
    dx,dy=torch.zeros_like(x),torch.zeros_like(y)
    wrap_triton(_pack_axes)[(triton.cdiv(rows,64),2)](
        x,y,g.contiguous(),dx,dy,rows,entries,x.shape[1],64,True,num_warps=2,enable_fp_fusion=False)
    return dx,dy


def save(ctx,inputs,output):
    x,y,ctx.entries=inputs
    ctx.save_for_backward(x,y)


def backward(ctx,g):
    return *axes_vjp(*ctx.saved_tensors,g,ctx.entries),None


pack_axes.register_autograd(backward,setup_context=save)
