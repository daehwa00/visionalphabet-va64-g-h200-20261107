// Separable nonlinear scans with an observation fused into the vertical pass.
#include "v8_late.cu"

namespace {

struct AxisPoles {
    C x, y, weight_x, weight_y;
};

struct AxialArgs {
    const void* source;
    const AxisPoles* poles;
    const Control<float>* controls;
    C* horizontal;
    C* grad_horizontal;
    void* grad_source;
    AxisPoles* grad_poles;
    Control<float>* grad_controls;
    int batch, lanes;
};

template<bool Late>
__device__ C axial_source(AxialArgs a, int pixel, int lane) {
    if constexpr (Late)
        return entry_value(static_cast<const Query*>(a.source)[pixel * (a.lanes / 8) + lane / 8], lane % 8);
    else
        return static_cast<const C*>(a.source)[pixel * a.lanes + lane];
}

template<bool Late>
__device__ void axial_source_grad(AxialArgs a, int pixel, int lane, C g) {
    if constexpr (Late) {
        const int at = pixel * (a.lanes / 8) + lane / 8;
        const auto q = static_cast<const Query*>(a.source)[at];
        const auto partial = entry_adjoint(q, g, lane % 8);
        auto& grad = static_cast<Query*>(a.grad_source)[at];
        atomic_complex(&grad.a, partial.a);
        atomic_complex(&grad.b, partial.b);
    } else {
        atomic_complex(static_cast<C*>(a.grad_source) + pixel * a.lanes + lane, g);
    }
}

__device__ C unit_query(C u, C phase, float inverse) {
    return (phase * u) * inverse;
}

template<int Mode>
__device__ C axial_write(C p, C u, C v, float b, float d, float tau) {
    if constexpr (Mode == 0) return u;
    const auto m = p * rsqrtf(p.dot(p) + tau * tau);
    const auto c = m.dot(v);
    return u * (1 + b * c) + m * (d * tau * c);
}

template<int Mode>
__device__ C axial_adjoint(C p, C u, C original, C g, C w, C phase, float b, float d, float tau,
                           C& du, C& dq, C& written, Control<float>& gc) {
    const auto jg = w.conj() * g;
    du = jg;
    dq = {};
    written = u;
    if constexpr (Mode == 0) return g;
    const float im = rsqrtf(p.dot(p) + tau * tau);
    const float iu = rsqrtf(1 + original.dot(original));
    const auto m = p * im;
    const auto v = unit_query(original, phase, iu);
    const float c = m.dot(v);
    const float dt = d * tau;
    const float scale = 1 + b * c;
    written = u * scale + m * (dt * c);
    const float dc = jg.dot(u * b + m * dt);
    const auto dm = v * dc + jg * (dt * c);
    const auto rotated = phase.conj() * m;
    const auto normalized = original * iu;
    du = jg * scale;
    dq = (rotated - normalized * normalized.dot(rotated)) * (dc * iu);
    gc.b += c * jg.dot(u);
    gc.d += c * tau * jg.dot(m);
    gc.phi += dc * m.dot({-v.im, v.re});
    gc.tau += c * d * jg.dot(m) - tau * im * im * m.dot(dm);
    return g + (dm - m * m.dot(dm)) * im;
}

__device__ void axial_control_grad(Control<float>* dest, Control<float> g) {
    atomicAdd(&dest->b, g.b);
    atomicAdd(&dest->d, g.d);
    atomicAdd(&dest->phi, g.phi);
    atomicAdd(&dest->tau, g.tau);
}

template<int N>
__device__ int horizontal_index(int image, int direction, int pixel, int lane, int lanes) {
    return ((2 * image + direction) * N * N + pixel) * lanes + lane;
}

template<int N, bool Late, int Mode, bool Backward>
__global__ void axial_x(AxialArgs a, bool compressed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = a.batch * N * a.lanes;
    if (tid >= size) return;
    const int lane = tid % a.lanes, row = tid / a.lanes % N, image = tid / (a.lanes * N);
    const int q = blockIdx.y;
    const auto pole = a.poles[4 * lane + q];
    const auto [b, d, phi, tau] = a.controls[lane];
    const C phase{cosf(phi),sinf(phi)};
    C state{};
    C gp{}, gw{};
    Control<float> gc{};
    for (int step = 0; step < N; ++step) {
        const int col = Backward ? N - 1 - step : step;
        const int x = q ? N - 1 - col : col;
        const int pixel = (image * N + row) * N + x;
        const int at = horizontal_index<N>(image,q,row*N+x,lane,a.lanes);
        const C u = axial_source<Late>(a,pixel,lane);
        if constexpr (Backward) {
            const int stride = q ? -a.lanes : a.lanes;
            const C saved = col > 0 ? quantize(a.horizontal[at - stride], compressed) : C{};
            const C p = pole.x * saved;
            const C g = a.grad_horizontal[at] + pole.x.conj() * state;
            C du, dq, j;
            state = axial_adjoint<Mode>(p,u,u,g,pole.weight_x,phase,b,d,tau,du,dq,j,gc);
            axial_source_grad<Late>(a,pixel,lane,du+dq);
            gp = gp + saved.conj() * state;
            gw = gw + j.conj() * g;
        } else {
            const C p = pole.x * state;
            const C v = unit_query(u,phase,rsqrtf(1+u.dot(u)));
            state = p + pole.weight_x * axial_write<Mode>(p,u,v,b,d,tau);
            a.horizontal[at] = state;
        }
    }
    if constexpr (Backward) {
        atomic_complex(&a.grad_poles[4*lane+q].x,gp);
        atomic_complex(&a.grad_poles[4*lane+q].weight_x,gw);
        if constexpr (Mode != 0) axial_control_grad(a.grad_controls+lane,gc);
    }
}

template<int Width, int N, class Storage>
__device__ C axial_load(const Storage* plane, int row, int col) {
    if constexpr (std::is_same_v<Storage, __nv_bfloat162>) {
        const auto v=__bfloat1622float2(plane[row*Width+col]);
        return {v.x,v.y};
    } else {
        return plane[row*Width+col];
    }
}

template<int Width, int N, class Storage>
__device__ void axial_store(Storage* plane, int row, int col, C v) {
    if constexpr (std::is_same_v<Storage, __nv_bfloat162>)
        plane[row*Width+col]=__floats2bfloat162_rn(v.re,v.im);
    else
        plane[row*Width+col]=v;
}

template<int N, bool Crop, int Mode, class Storage, bool Backward, bool Energy>
__global__ void axial_early_y(AxialArgs a, EarlyArgs e) {
    constexpr int Width = 8, Threads = 4*Width;
    constexpr int M = Crop ? N / 2 : N;
    const int image=blockIdx.x/a.lanes, lane=blockIdx.x%a.lanes;
    const int q=threadIdx.x/Width, col=threadIdx.x%Width;
    const int ox=blockIdx.y*Width+col;
    const int sample=Crop ? 2*ox+1 : ox;
    const int x=q&1 && Crop ? N-1-(2*(M-1-ox)+1) : sample;
    const auto [ax, ay, wx, wy]=a.poles[lane*4+q];
    const auto [b,d,phi,tau]=a.controls[lane];
    const C phase{cosf(phi),sinf(phi)};
    __shared__ Storage states[4*N*Width];
    auto* plane=states+q*N*Width;
    C state{};
    float energy=0;
    if (ox<M) {
        for (int row=0;row<N;++row) {
            const int y=q&2 ? N-1-row : row;
            const int pixel=(image*N+y)*N+x;
            const int at=horizontal_index<N>(image,q&1,y*N+x,lane,a.lanes);
            const C original=axial_source<false>(a,pixel,lane);
            const C prior=ay*state;
            const C v=unit_query(original,phase,rsqrtf(1+original.dot(original)));
            state=prior+wy*axial_write<Mode>(prior,a.horizontal[at],v,b,d,tau);
            if constexpr (Energy && !Backward) {
                const auto v=quantize(state,e.bf16);
                const float inv=e.inverse[((y*N+x)*a.lanes+lane)*4+q];
                energy += v.dot(v)*inv*inv;
            } else {
                axial_store<Width,N>(plane,row,col,state);
            }
        }
    }
    if constexpr (Energy && !Backward) {
        if (ox<M)
            atomicAdd(e.output+(image*a.lanes+lane)*4+q,energy/(N*N));
        return;
    }
    __syncwarp();

    const auto* ep=e.readout ? e.readout+lane : nullptr;
    if constexpr (!Backward) {
        for (int t=threadIdx.x;t<M*Width;t+=Threads) {
            const int oy=t/Width, local=t%Width, out_x=blockIdx.y*Width+local;
            if (out_x>=M) continue;
            C u[4], z[4], linear{}, anti{};
            #pragma unroll
            for (int d=0;d<4;++d) {
                const int r=(d&2) ? M-1-oy : oy;
                const auto v=axial_load<Width,N>(states+d*N*Width,Crop ? 2*r+1 : r,local);
                const float inv=e.inverse[((oy*M+out_x)*a.lanes+lane)*4+d];
                u[d]=quantize(v*inv,e.bf16);
                z[d]=u[d]*ep->scale[d]+ep->squeeze[d]*u[d].conj();
            }
            #pragma unroll
            for (int i=0;i<4;++i) {
                const int d=Crop || i==0 || i==3 ? i : 3-i;
                linear=linear+ep->anchor[d].conj()*u[d];
                anti=anti+ep->anti[d].conj()*u[d].conj();
            }
            const auto value=(linear+anti)+ep->vacuum+quadratic<Crop>(*ep,z)*inverse_rms<Crop>(z);
            const int at=((image*M+oy)*M+out_x)*2*a.lanes+lane;
            e.output[at]=value.re;
            e.output[at+a.lanes]=value.im;
        }
    } else {
        C gp{},gw{};
        Control<float> gc{};
        EarlyPartial ge{};
        state={};
        if (ox<M) {
            for (int row=N-1;row>=0;--row) {
                const int y=q&2 ? N-1-row : row;
                const int pixel=(image*N+y)*N+x;
                const int at=horizontal_index<N>(image,q&1,y*N+x,lane,a.lanes);
                C g{};
                if constexpr (Energy) {
                    const float inv=e.inverse[((y*N+x)*a.lanes+lane)*4+q];
                    const float up=e.upstream[(image*a.lanes+lane)*4+q]/(N*N);
                    const auto value=quantize(axial_load<Width,N>(plane,row,col),e.bf16);
                    g=quantize(value*(2*up*inv*inv),e.bf16);
                } else if (!Crop || row&1) {
                    const int r=Crop ? row/2 : row;
                    const int oy=q&2 ? M-1-r : r;
                    C u[4],z[4];
                    #pragma unroll
                    for (int d=0;d<4;++d) {
                        const int s=d&2 ? M-1-oy : oy;
                        const auto v=axial_load<Width,N>(states+d*N*Width,Crop ? 2*s+1 : s,col);
                        const float inv=e.inverse[((oy*M+ox)*a.lanes+lane)*4+d];
                        u[d]=quantize(v*inv,e.bf16);
                        z[d]=u[d]*ep->scale[d]+ep->squeeze[d]*u[d].conj();
                    }
                    const int i=((image*M+oy)*M+ox)*2*a.lanes+lane;
                    const C up{e.upstream[i],e.upstream[i+a.lanes]};
                    g=quantize(readout_adjoint<Crop>(*ep,u,z,up,q,ge),e.bf16)*
                      e.inverse[((oy*M+ox)*a.lanes+lane)*4+q];
                }
                g=g+ay.conj()*state;
                const auto saved=row>0 ? axial_load<Width,N>(plane,row-1,col) : C{};
                const auto p=ay*saved;
                C du,dq,j;
                state=axial_adjoint<Mode>(p,a.horizontal[at],axial_source<false>(a,pixel,lane),g,
                    wy,phase,b,d,tau,du,dq,j,gc);
                atomic_complex(a.grad_horizontal+at,du);
                if constexpr (Mode != 0) axial_source_grad<false>(a,pixel,lane,dq);
                gp=gp+saved.conj()*state;
                gw=gw+j.conj()*g;
            }
        }
        auto& pg=a.grad_poles[lane*4+q];
        entry_complex<Width>(&pg.y,gp);
        entry_complex<Width>(&pg.weight_y,gw);
        if constexpr (Mode!=0) {
            entry_scalar<Width>(&a.grad_controls[lane].b,gc.b);
            entry_scalar<Width>(&a.grad_controls[lane].d,gc.d);
            entry_scalar<Width>(&a.grad_controls[lane].phi,gc.phi);
            entry_scalar<Width>(&a.grad_controls[lane].tau,gc.tau);
        }
        if constexpr (!Energy) {
            auto& eg=e.grad_readout[lane];
            entry_complex<Width>(&eg.anchor[q],ge.anchor);
            entry_complex<Width>(&eg.anti[q],ge.anti);
            if (q==0) entry_complex<Width>(&eg.vacuum,ge.vacuum);
            entry_complex<Width>(&eg.squeeze[q],ge.squeeze);
            entry_scalar<Width>(&eg.scale[q],ge.scale);
            #pragma unroll
            for (int j=0;j<4;++j) entry_complex<Width>(&eg.matrix[q][j],ge.matrix[j]);
        }
    }
}

template<int N, int Mode, bool Backward>
__global__ void axial_late_y(AxialArgs a, LateArgs l) {
    constexpr int Width=4;
    const int q=blockIdx.x%4, head=blockIdx.x/4%l.heads, image=blockIdx.x/(4*l.heads);
    const int entry=threadIdx.x/Width, col=threadIdx.x%Width;
    const int x=blockIdx.y*Width+col, lane=head*8+entry;
    const int pixels=a.batch*N*N;
    const auto [ax,ay,wx,wy]=a.poles[lane*4+q];
    const auto [b,d,phi,tau]=a.controls[lane];
    const C phase{cosf(phi),sinf(phi)};
    __shared__ C shared[(Backward ? 10 : 8)*N*Width];
    auto* plane=shared+entry*N*Width;
    C state{};
    if (x<N) {
        for (int row=0;row<N;++row) {
            const int y=q&2 ? N-1-row : row;
            const int at=horizontal_index<N>(image,q&1,y*N+x,lane,a.lanes);
            const C original=axial_source<true>(a,(image*N+y)*N+x,lane);
            const C v=unit_query(original,phase,rsqrtf(1+original.dot(original)));
            const auto p=ay*state;
            state=p+wy*axial_write<Mode>(p,a.horizontal[at],v,b,d,tau);
            plane[row*Width+col]=state;
        }
    }
    __syncwarp();
    if constexpr (!Backward) {
        for (int t=threadIdx.x;t<N*Width*4;t+=32) {
            const int row=t/(Width*4), local=t/4%Width, out=t%4;
            const int actual_x=blockIdx.y*Width+local;
            if (actual_x>=N) continue;
            const int y=q&2 ? N-1-row : row;
            const int pixel=(image*N+y)*N+actual_x;
            C value{};
            if (out==3) {
                value=quantize(shared[(4*N+row)*Width+local],l.bf16);
            } else {
                C v[3];
                float norm;
                observe_query(l.input[pixel*l.heads+head],l.bf16,v,norm);
                #pragma unroll
                for (int j=0;j<3;++j) {
                    const int e=out*3+j-1;
                    if (e>=0) {
                        const auto s=quantize(shared[(e*N+row)*Width+local],l.bf16);
                        value=value+observed_product(s,v[j],l.bf16);
                    }
                }
                value=quantize(value,l.bf16 && !l.promote)*2.f-quantize(v[out]*norm,l.bf16);
            }
            write_observed(l,observation_index(out,pixel,q,head,pixels,l.heads),value);
        }
    } else {
        C gp{},gw{};
        Control<float> gc{};
        state={};
        if (x<N) {
            for (int row=N-1;row>=0;--row) {
                const int y=q&2 ? N-1-row : row;
                const int pixel=(image*N+y)*N+x;
                const int at=horizontal_index<N>(image,q&1,y*N+x,lane,a.lanes);
                const auto source=l.input[pixel*l.heads+head];
                const int i=(entry+1)/3,j=(entry+1)%3;
                const auto up=read_observed(l,observation_index(i,pixel,q,head,pixels,l.heads));
                C v[3];
                float norm;
                observe_query(source,l.bf16,v,norm);
                const C scaled=quantize(up*2.f,l.bf16);
                C g=scaled*v[j].conj();
                if (entry==4) g=g+read_observed(l,observation_index(3,pixel,q,head,pixels,l.heads));
                g=quantize(g,l.bf16)+ay.conj()*state;
                const auto saved=row>0 ? plane[(row-1)*Width+col] : C{};
                const auto s=quantize(plane[row*Width+col],l.bf16);
                constexpr float isqrt2=.7071067811865475f;
                const auto dv=quantize(s.conj()*scaled,l.bf16)*isqrt2;
                C du,dq,jwrite;
                state=axial_adjoint<Mode>(ay*saved,a.horizontal[at],entry_value(source,entry),g,
                    wy,phase,b,d,tau,du,dq,jwrite,gc);
                atomic_complex(a.grad_horizontal+at,du);
                auto dz=entry_adjoint(source,dq,entry);
                if (j==1) dz.a=dz.a+dv;
                if (j==2) dz.b=dz.b+dv;
                plane[(row)*Width+col]=first_coordinate(entry) ? dz.a : dz.b;
                if (entry==4 || entry==6) shared[((8+(entry==6))*N+row)*Width+col]=dz.b;
                gp=gp+saved.conj()*state;
                gw=gw+jwrite.conj()*g;
            }
        }
        __syncwarp();
        for (int t=threadIdx.x;t<N*Width;t+=32) {
            const int row=t/Width, local=t%Width, actual_x=blockIdx.y*Width+local;
            if (actual_x>=N) continue;
            const int y=q&2 ? N-1-row : row, pixel=(image*N+y)*N+actual_x;
            Query dq{};
            #pragma unroll
            for (int k=0;k<8;++k) {
                const C g=shared[k*N*Width+t];
                if (first_coordinate(k)) dq.a=dq.a+g;
                else dq.b=dq.b+g;
            }
            dq.b=dq.b+shared[8*N*Width+t]+shared[9*N*Width+t];
            const int at=pixel*l.heads+head;
            const auto extra=norm_adjoint(l,l.input[at],pixel,q,head,pixels);
            atomic_complex(&l.grad_input[at].a,dq.a+extra.a);
            atomic_complex(&l.grad_input[at].b,dq.b+extra.b);
        }
        auto& pg=a.grad_poles[lane*4+q];
        entry_complex<Width>(&pg.y,gp);
        entry_complex<Width>(&pg.weight_y,gw);
        if constexpr (Mode!=0) {
            entry_scalar<Width>(&a.grad_controls[lane].b,gc.b);
            entry_scalar<Width>(&a.grad_controls[lane].d,gc.d);
            entry_scalar<Width>(&a.grad_controls[lane].phi,gc.phi);
            entry_scalar<Width>(&a.grad_controls[lane].tau,gc.tau);
        }
    }
}

template<int N, bool Late, int Mode, bool Backward>
cudaError_t axial_horizontal(AxialArgs a, bool compressed, cudaStream_t stream) {
    const int threads=128;
    const dim3 grid((a.batch * N * a.lanes + threads - 1)/threads,2);
    axial_x<N,Late,Mode,Backward><<<grid,threads,0,stream>>>(a,compressed);
    return cudaGetLastError();
}

template<int N, bool Crop, int Mode, bool Backward, bool Energy>
cudaError_t early_axial(AxialArgs a, EarlyArgs e, bool compressed, cudaStream_t stream) {
    if (const auto code=axial_horizontal<N,false,Mode,false>(a,false,stream);code!=cudaSuccess) return code;
    constexpr int M=Crop ? N/2 : N;
    const dim3 grid(a.batch*a.lanes,(M+7)/8);
    if constexpr (Backward && N>=28 && !Energy) {
        if (compressed)
            axial_early_y<N,Crop,Mode,__nv_bfloat162,Backward,Energy><<<grid,32,0,stream>>>(a,e);
        else
            axial_early_y<N,Crop,Mode,C,Backward,Energy><<<grid,32,0,stream>>>(a,e);
    } else {
        axial_early_y<N,Crop,Mode,C,Backward,Energy><<<grid,32,0,stream>>>(a,e);
    }
    if (const auto status=cudaGetLastError();status!=cudaSuccess) return status;
    if constexpr (Backward) return axial_horizontal<N,false,Mode,true>(a,compressed && N>=28 && !Energy,stream);
    return cudaSuccess;
}

template<int N, bool Crop, bool Energy, int Mode>
cudaError_t early_axial_dispatch(AxialArgs a, EarlyArgs e, bool compressed, cudaStream_t stream) {
    if (e.upstream) return early_axial<N,Crop,Mode,true,Energy>(a,e,compressed,stream);
    return early_axial<N,Crop,Mode,false,Energy>(a,e,compressed,stream);
}

template<int N, int Mode>
cudaError_t early_axial_shape(AxialArgs a, EarlyArgs e, bool crop, bool energy, bool compressed, cudaStream_t stream) {
    if (energy) return early_axial_dispatch<N,false,true,Mode>(a,e,false,stream);
    if (crop) return early_axial_dispatch<N,true,false,Mode>(a,e,compressed,stream);
    return early_axial_dispatch<N,false,false,Mode>(a,e,compressed,stream);
}

template<int N,int Mode>
cudaError_t late_axial(AxialArgs a, LateArgs l, cudaStream_t stream) {
    if (const auto status=axial_horizontal<N,true,Mode,false>(a,false,stream);status!=cudaSuccess) return status;
    const dim3 grid(a.batch*l.heads*4,(N+3)/4);
    if (l.upstream) {
        axial_late_y<N,Mode,true><<<grid,32,0,stream>>>(a,l);
        if (const auto status=cudaGetLastError();status!=cudaSuccess) return status;
        return axial_horizontal<N,true,Mode,true>(a,false,stream);
    }
    axial_late_y<N,Mode,false><<<grid,32,0,stream>>>(a,l);
    return cudaGetLastError();
}
}

extern "C" int alphabet_axial_early(const void* source, const void* poles, const void* controls,
    const void* readout, const void* inverse, void* output, const void* upstream, void* grad_source,
    void* grad_poles, void* grad_controls, void* grad_readout, void* horizontal, void* grad_horizontal,
    int batch,int n,int lanes,int mode,int crop,int bf16,int compressed,int energy,cudaStream_t stream) {
    const AxialArgs a{source,static_cast<const AxisPoles*>(poles),static_cast<const Control<float>*>(controls),
        static_cast<C*>(horizontal),static_cast<C*>(grad_horizontal),grad_source,static_cast<AxisPoles*>(grad_poles),
        static_cast<Control<float>*>(grad_controls),batch,lanes};
    const EarlyArgs e{static_cast<const C*>(source),nullptr,a.controls,static_cast<const EarlyReadout*>(readout),
        static_cast<const float*>(inverse),static_cast<float*>(output),static_cast<const float*>(upstream),
        static_cast<C*>(grad_source),nullptr,a.grad_controls,static_cast<EarlyReadout*>(grad_readout),lanes,bool(bf16)};
    switch (n) {
        case 56: return mode ? early_axial_shape<56,2>(a,e,crop,energy,compressed,stream) : early_axial_shape<56,0>(a,e,crop,energy,compressed,stream);
        case 28: return mode ? early_axial_shape<28,2>(a,e,crop,energy,compressed,stream) : early_axial_shape<28,0>(a,e,crop,energy,compressed,stream);
        case 14: return mode ? early_axial_shape<14,2>(a,e,crop,energy,compressed,stream) : early_axial_shape<14,0>(a,e,crop,energy,compressed,stream);
        case 7: return mode ? early_axial_shape<7,2>(a,e,crop,energy,compressed,stream) : early_axial_shape<7,0>(a,e,crop,energy,compressed,stream);
        default: return cudaErrorInvalidValue;
    }
}

extern "C" int alphabet_axial_late(const void* source,const void* poles,const void* controls,
    void* output,const void* upstream,void* grad_source,void* grad_poles,void* grad_controls,
    void* horizontal,void* grad_horizontal,int batch,int n,int heads,int mode,int bf16,int promote,cudaStream_t stream) {
    const AxialArgs a{source,static_cast<const AxisPoles*>(poles),static_cast<const Control<float>*>(controls),
        static_cast<C*>(horizontal),static_cast<C*>(grad_horizontal),grad_source,static_cast<AxisPoles*>(grad_poles),
        static_cast<Control<float>*>(grad_controls),batch,heads*8};
    const LateArgs l{static_cast<const Query*>(source),nullptr,a.controls,output,upstream,static_cast<Query*>(grad_source),
        nullptr,a.grad_controls,nullptr,heads,bool(bf16),bool(promote)};
    if (n==14) return mode ? late_axial<14,2>(a,l,stream) : late_axial<14,0>(a,l,stream);
    if (n==7) return mode ? late_axial<7,2>(a,l,stream) : late_axial<7,0>(a,l,stream);
    return cudaErrorInvalidValue;
}
