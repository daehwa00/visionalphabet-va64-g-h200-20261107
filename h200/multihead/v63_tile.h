#pragma once
#include "v60_compact_forward.h"

namespace late_tile {
using namespace compact_diagonal;
#ifdef __CUDACC__
#define TILE_FN __device__ __forceinline__
#else
#define TILE_FN inline
#endif

struct Vec { float a, b, c; };
TILE_FN Vec operator+(Vec x, Vec y) { return {x.a+y.a,x.b+y.b,x.c+y.c}; }
TILE_FN Vec operator*(Vec x, float k) { return {x.a*k,x.b*k,x.c*k}; }
TILE_FN float dot(Vec x, Vec y) { return (x.a*y.a+x.b*y.b)+x.c*y.c; }
TILE_FN Vec cross(Vec x, Vec y) {
    return {x.b*y.c-x.c*y.b, x.c*y.a-x.a*y.c, x.a*y.b-x.b*y.a};
}
TILE_FN Matrix scale(Matrix x, float k) {
    for (auto& e : x.e) e = e*k;
    return x;
}
TILE_FN Matrix hadamard(Matrix x, Matrix y) {
    for (int i=0; i<4; ++i) x.e[i] = x.e[i]*y.e[i];
    return x;
}
TILE_FN Matrix conjugate(Matrix x) {
    for (auto& e : x.e) e = conj(e);
    return x;
}
TILE_FN Matrix congruence(Matrix f, Matrix x) { return (f*x)*adjoint(f); }

struct CongruenceGrad { Matrix frame, state; };
TILE_FN CongruenceGrad congruence_grad(Matrix f, Matrix x, Matrix g) {
    return {(g*f)*adjoint(x) + (adjoint(g)*f)*x, congruence(adjoint(f),g)};
}
TILE_FN Complex divide(Complex x, Complex y) {
    return (x*conj(y))*(1.f/dot(y,y));
}

struct Exponential {
    Matrix matrix;
    Complex c_prime, s_prime, s;
};
TILE_FN Exponential exponential(Vec r, Vec i) {
    Complex u{r.a,i.a}, v{r.b,i.b}, w{r.c,i.c};
    Complex z = (u*u + v*v) + w*w;
    Complex c, s, dc, ds;
    if (dot(z,z)<1.e-6f) {
        auto z2=z*z, z3=z2*z;
        c = Complex{1,0} + z*.5f + z2*(1.f/24) + z3*(1.f/720);
        s = Complex{1,0} + z*(1.f/6) + z2*(1.f/120) + z3*(1.f/5040);
        dc = Complex{.5f,0} + z*(1.f/12) + z2*(1.f/240);
        ds = Complex{1.f/6,0} + z*(1.f/60) + z2*(1.f/1680);
    } else {
        float radius=sqrtf(dot(z,z)), x, y;
        if (z.r>=0) { x=sqrtf(.5f*(radius+z.r)); y=.5f*z.i/x; }
        else { y=sqrtf(.5f*(radius-z.r)); x=.5f*z.i/y; }
        float ch=coshf(x), sh=sinhf(x), co=cosf(y), si=sinf(y);
        c = {ch*co, sh*si};
        s = divide({sh*co,ch*si},{x,y});
        dc = s*.5f;
        ds = divide(c+s*(-1.f),z*2.f);
    }
    Complex iv{-v.i,v.r};
    return {{{c+s*w, s*(u+iv*(-1.f)), s*(u+iv), c+s*w*(-1.f)}},dc,ds,s};
}

// Rodrigues form for exp(i v·sigma). The scalar derivatives are with
// respect to z=-|v|², matching the general exponential pullback.
TILE_FN Exponential unitary_exponential(Vec v) {
    float norm2=dot(v,v), c, s, dc, ds;
    if (norm2<1.e-4f) {
        float z=-norm2, z2=z*z;
        c=1.f+z*.5f+z2*(1.f/24);
        s=1.f+z*(1.f/6)+z2*(1.f/120);
        dc=.5f+z*(1.f/12)+z2*(1.f/240);
        ds=1.f/6+z*(1.f/60)+z2*(1.f/1680);
    } else {
        float radius=sqrtf(norm2), sine;
#ifdef __CUDACC__
        sincosf(radius,&sine,&c);
#else
        sine=sinf(radius);
        c=cosf(radius);
#endif
        s=sine/radius;
        dc=.5f*s;
        ds=(s-c)/(2.f*norm2);
    }
    return {{{{c,s*v.c},{s*v.b,s*v.a},{-s*v.b,s*v.a},{c,-s*v.c}}},
            {dc,0},{ds,0},{s,0}};
}

TILE_FN void exponential_grad(Exponential e, Vec r, Vec i, Matrix g, Vec& gr, Vec& gi) {
    Complex u{r.a,i.a}, v{r.b,i.b}, w{r.c,i.c}, iv{-v.i,v.r};
    Complex gc=g.e[0]+g.e[3], gz=g.e[0]+g.e[3]*(-1.f);
    Complex gs=(gz*conj(w)+g.e[1]*conj(u+iv*(-1.f)))+g.e[2]*conj(u+iv);
    Complex dz=gc*conj(e.c_prime)+gs*conj(e.s_prime);
    Complex du=(g.e[1]+g.e[2])*conj(e.s)+dz*conj(u*2.f);
    Complex dv=(g.e[2]+g.e[1]*(-1.f))*conj(e.s*Complex{0,1})+dz*conj(v*2.f);
    Complex dw=gz*conj(e.s)+dz*conj(w*2.f);
    gr={du.r,dv.r,dw.r};
    gi={du.i,dv.i,dw.i};
}

// features = (bounded positive, bounded source direction). Each row stores
// six controller weights, then bias. The cap is the available log contraction.
struct Memory { float weights[3][7]; float cap; };
struct MemorySite {
    Vec h, v, normalized, torque, real, imag;
    float inverse, trace, trace_inverse, input[6], t[3], xi, rotation, spin;
    Exponential frame;
};
template<bool TorqueOnly=false,bool NoTorque=false>
TILE_FN MemorySite memory_site(Matrix source, const float* feature, const Memory& p) {
    MemorySite m{};
    m.h = {feature[1],feature[2],feature[3]};
    m.v = {source.e[1].r+source.e[2].r,source.e[2].i-source.e[1].i,source.e[0].r-source.e[3].r};
    m.inverse = 1.f/sqrtf(1.f+dot(m.v,m.v));
    m.normalized = m.v*m.inverse;
    if constexpr (!NoTorque) m.torque = cross(m.h,m.normalized);
    constexpr float pi=3.14159265358979323846f;
    if constexpr (TorqueOnly) {
        m.t[2]=tanhf(p.weights[2][6]/pi);
        m.spin=pi*m.t[2];
        m.imag=m.torque*(-.5f*m.spin);
        m.frame=unitary_exponential(m.imag);
        return m;
    }
    m.trace = source.e[0].r+source.e[3].r;
    m.trace_inverse = 1.f/sqrtf(1.f+m.trace*m.trace);
    for (int k=0;k<4;++k) m.input[k]=feature[k];
    m.input[4]=dot(m.h,m.normalized);
    m.input[5]=m.trace*m.trace_inverse;
    for (int j=0;j<(NoTorque ? 2 : 3);++j) {
        float raw=0;
        for (int k=0;k<6;++k) raw += p.weights[j][k]*m.input[k];
        raw += p.weights[j][6];
        m.t[j]=tanhf(j ? raw/pi : raw);
    }
    m.xi=p.cap*m.t[0];
    m.rotation=pi*m.t[1];
    m.spin=pi*m.t[2];
    m.real=m.h*(.5f*m.xi);
    if constexpr (NoTorque) m.imag=m.h*(-.5f*m.rotation);
    else m.imag=(m.h*m.rotation+m.torque*m.spin)*(-.5f);
    m.frame=exponential(m.real,m.imag);
    return m;
}
template<bool TorqueOnly=false,bool NoTorque=false>
// Keep the controller pullback's live range out of the recurrence loop.
#ifdef __CUDACC__
__device__ __noinline__
#else
inline
#endif
Matrix memory_grad(const MemorySite& m, const Memory& p, Matrix df,
                           float* feature_grad, Memory& dparams) {
    Vec r, i;
    exponential_grad(m.frame,m.real,m.imag,df,r,i);
    if constexpr (TorqueOnly) {
        dparams.weights[2][6]+=-.5f*dot(i,m.torque)*(1.f-m.t[2]*m.t[2]);
        Vec dt=i*(-.5f*m.spin);
        Vec dh=cross(m.normalized,dt);
        Vec dn=cross(dt,m.h);
        Vec dv=(dn+m.normalized*(-dot(m.normalized,dn)))*m.inverse;
        feature_grad[1]+=dh.a;
        feature_grad[2]+=dh.b;
        feature_grad[3]+=dh.c;
        return {{{dv.c,0},{dv.a,-dv.b},{dv.a,dv.b},{-dv.c,0}}};
    }
    float dxi=.5f*dot(r,m.h);
    float draw[3]={dxi*p.cap*(1.f-m.t[0]*m.t[0]),
                   -.5f*dot(i,m.h)*(1.f-m.t[1]*m.t[1]),
                   -.5f*dot(i,m.torque)*(1.f-m.t[2]*m.t[2])};
    float di[6]={};
    for (int j=0;j<(NoTorque ? 2 : 3);++j) {
        for (int k=0;k<6;++k) {
            dparams.weights[j][k]+=draw[j]*m.input[k];
            di[k]+=draw[j]*p.weights[j][k];
        }
        dparams.weights[j][6]+=draw[j];
    }
    dparams.cap += dxi*m.t[0];
    Vec dh=r*(.5f*m.xi)+i*(-.5f*m.rotation)+m.normalized*di[4];
    Vec dn=m.h*di[4];
    if constexpr (!NoTorque) {
        Vec dt=i*(-.5f*m.spin);
        dh=dh+cross(m.normalized,dt);
        dn=dn+cross(dt,m.h);
    }
    Vec dv=(dn + m.normalized*(-dot(m.normalized,dn)))*m.inverse;
    float de=di[5]*m.trace_inverse*m.trace_inverse*m.trace_inverse;
    feature_grad[0]+=di[0];
    feature_grad[1]+=di[1]+dh.a;
    feature_grad[2]+=di[2]+dh.b;
    feature_grad[3]+=di[3]+dh.c;
    return {{{de+dv.c,0},{dv.a,-dv.b},{dv.a,dv.b},{de-dv.c,0}}};
}

struct Spinor { Complex a,b; };
TILE_FN Matrix query_frame(Spinor q) {
    return {{q.a,conj(q.b)*(-1.f),q.b,conj(q.a)}};
}
TILE_FN Matrix readout(Matrix s, Matrix u, Spinor q, bool unified) {
    Matrix d = scale(s,2.f)+scale(u,-1.f);
    if (unified) {
        Matrix r=query_frame(q);
        Matrix o=congruence(adjoint(r),d);
        return {{(o.e[0]+o.e[3])*.5f,(o.e[1]+o.e[2])*.5f,
                 (o.e[2]+o.e[1]*(-1.f))*Complex{0,-.5f},(o.e[0]+o.e[3]*(-1.f))*.5f}};
    }
    return {{(s.e[0]+s.e[3])*.5f,d.e[0]*q.a+d.e[1]*q.b,
             d.e[2]*q.a+d.e[3]*q.b,(s.e[0]+s.e[3]*(-1.f))*.5f}};
}

struct ReadGrad { Matrix state, write; Spinor query; };
TILE_FN ReadGrad read_grad(Matrix s, Matrix u, Spinor q, Matrix g, bool unified) {
    Matrix d=scale(s,2.f)+scale(u,-1.f);
    if (unified) {
        Matrix o={{(g.e[0]+g.e[3])*.5f, (g.e[1]+g.e[2]*Complex{0,-1})*.5f,
                   (g.e[1]+g.e[2]*Complex{0,1})*.5f, (g.e[0]+g.e[3]*(-1.f))*.5f}};
        auto grad=congruence_grad(adjoint(query_frame(q)),d,o);
        Matrix r=adjoint(grad.frame);
        return {scale(grad.state,2.f),scale(grad.state,-1.f),
                {r.e[0]+conj(r.e[3]),r.e[2]+conj(r.e[1])*(-1.f)}};
    }
    Matrix dd={{g.e[1]*conj(q.a),g.e[1]*conj(q.b),g.e[2]*conj(q.a),g.e[2]*conj(q.b)}};
    Matrix ds=scale(dd,2.f);
    ds.e[0]=ds.e[0]+(g.e[0]+g.e[3])*.5f;
    ds.e[3]=ds.e[3]+(g.e[0]+g.e[3]*(-1.f))*.5f;
    return {ds,scale(dd,-1.f),{conj(d.e[0])*g.e[1]+conj(d.e[2])*g.e[2],
                               conj(d.e[1])*g.e[1]+conj(d.e[3])*g.e[2]}};
}

struct Axis { Matrix pole, weight; };
struct StepGrad { Matrix state, write, frame; Axis axis; };
template<int Mode>
TILE_FN Matrix step(Axis a, Matrix f, Matrix prev, Matrix u) {
    Matrix transported;
    if constexpr (Mode==0) transported=hadamard(hadamard(a.pole,f),prev);
    else transported=congruence(f,hadamard(a.pole,prev));
    return transported+hadamard(a.weight,u);
}
template<int Mode>
TILE_FN StepGrad step_grad(Axis a, Matrix f, Matrix prev, Matrix u, Matrix g) {
    Matrix carried, df, dp;
    if constexpr (Mode==0) {
        Matrix dc=hadamard(g,conjugate(prev));
        carried=hadamard(g,conjugate(hadamard(a.pole,f)));
        df=hadamard(dc,conjugate(a.pole));
        dp=hadamard(dc,conjugate(f));
    } else {
        auto cg=congruence_grad(f,hadamard(a.pole,prev),g);
        df=cg.frame;
        carried=hadamard(cg.state,conjugate(a.pole));
        dp=hadamard(cg.state,conjugate(prev));
    }
    return {carried,hadamard(g,conjugate(a.weight)),df,{dp,hadamard(g,conjugate(u))}};
}
template<int Mode>
TILE_FN Matrix orient(Matrix f, bool reverse) {
    if constexpr (Mode==0) return reverse ? conjugate(f) : f;
    else return reverse ? adjoint(f) : f;
}

#undef TILE_FN
}
