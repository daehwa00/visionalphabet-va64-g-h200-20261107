// One warp solves one complex 4x4 skew-Hermitian Cayley system.
// Lanes 0..15 own row-major entries. The positive definite Hermitian part
// of I+L makes each leading principal submatrix nonsingular.
extern "C" __global__ void channel_cayley_forward(const float* raw, float* out_re, float* out_im, int matrices) {
    const int matrix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (matrix >= matrices || lane >= 16) return;
    const int row = lane / 4, col = lane % 4;
    const int lo = min(row, col), hi = max(row, col);
    const int pair = lo * (7 - lo) / 2 + hi - lo - 1;
    const long long start = static_cast<long long>(matrix) * 16;
    auto get = [](float x, int pos) { return __shfl_sync(0xffff, x, pos); };
    {
        const float real = row == col ? 0.f : (row < col ? 1.f : -1.f) * raw[start + 4 + pair];
        const float imag = raw[start + (row == col ? row : 10 + pair)];
        float ar = float(row == col) + real, ai = imag;
        float rr = -2.f * real, ri = -2.f * imag;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float pr = get(ar, 5*k), pi = get(ai, 5*k);
            float inv = 1.f / (pr*pr + pi*pi);
            float fr = get(ar, 4*row+k), fi = get(ai, 4*row+k);
            if (row == k) {
                float x=(ar*pr+ai*pi)*inv, y=(ai*pr-ar*pi)*inv;
                float u=(rr*pr+ri*pi)*inv, v=(ri*pr-rr*pi)*inv;
                ar=x; ai=y; rr=u; ri=v;
            }
            float x=get(ar,4*k+col), y=get(ai,4*k+col);
            float u=get(rr,4*k+col), v=get(ri,4*k+col);
            if (row != k) {
                ar-=fr*x-fi*y; ai-=fr*y+fi*x;
                rr-=fr*u-fi*v; ri-=fr*v+fi*u;
            }
        }
        out_re[start+lane]=rr; out_im[start+lane]=ri;
    }
}

extern "C" __global__ void channel_cayley_backward(const float* real, const float* imag,
    const float* gre, const float* gim, float* grad, int matrices) {
    const int matrix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (matrix >= matrices || lane >= 16) return;
    const int row=lane/4, col=lane%4;
    const long long start=static_cast<long long>(matrix)*16;
    const float ar=real[start+4*col+row]+(row==col ? 2.f : 0.f);
    const float ai=-imag[start+4*col+row];
    const float gr=gre[start+lane], gi=gim[start+lane];
    auto at=[](float v,int index){return __shfl_sync(0xffff,v,index);};
    float tr=0,ti=0,rr=0,ri=0;
    #pragma unroll
    for(int k=0;k<4;++k) {
        float x=at(ar,4*row+k),y=at(ai,4*row+k);
        float u=at(gr,4*k+col),v=at(gi,4*k+col);
        tr+=x*u-y*v; ti+=x*v+y*u;
    }
    #pragma unroll
    for(int k=0;k<4;++k) {
        float x=at(tr,4*row+k),y=at(ti,4*row+k);
        float u=at(ar,4*k+col),v=at(ai,4*k+col);
        rr+=x*u-y*v; ri+=x*v+y*u;
    }
    float sr=at(rr,4*col+row),si=at(ri,4*col+row);
    if(row==col) grad[start+row]=-0.5f*ri;
    if(row<col) {
        int pair=row*(7-row)/2+col-row-1;
        grad[start+4+pair]=-0.5f*(rr-sr);
        grad[start+10+pair]=-0.5f*(ri+si);
    }
}
