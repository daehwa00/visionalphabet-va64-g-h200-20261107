// Each warp represents one unitary matrix. Its first 16 lanes own the output.
struct Complex {
    float r, i;
};

__device__ Complex add(Complex a, Complex b) { return {a.r + b.r, a.i + b.i}; }
__device__ Complex sub(Complex a, Complex b) { return {a.r - b.r, a.i - b.i}; }
__device__ Complex mul(Complex a, Complex b) {
    return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
__device__ Complex conjugate(Complex a) { return {a.r, -a.i}; }
__device__ Complex at_lane(Complex a, int index) {
    return {__shfl_sync(0xffffffff, a.r, index), __shfl_sync(0xffffffff, a.i, index)};
}

extern "C" __global__ void channel_forward(const float* raw, float* re, float* im) {
    const int lane = threadIdx.x, index = lane % 16;
    const int row = index / 4, col = index % 4;
    const long long base = 16ll * blockIdx.x;
    const int lo = min(row, col), hi = max(row, col);
    const int pair = lo * (7 - lo) / 2 + hi - lo - 1;
    Complex a = row == col ? Complex{1, raw[base + row]}
                           : Complex{(row < col ? 1.f : -1.f) * raw[base + 4 + pair],
                                     raw[base + 10 + pair]};
    Complex inverse = {float(row == col), 0};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const Complex diagonal = at_lane(a, 5 * j);
        const float norm = diagonal.r * diagonal.r + diagonal.i * diagonal.i;
        const Complex reciprocal = {diagonal.r / norm, -diagonal.i / norm};
        const Complex pivot = mul(at_lane(a, 4 * j + col), reciprocal);
        const Complex rhs = mul(at_lane(inverse, 4 * j + col), reciprocal);
        const Complex factor = at_lane(a, row * 4 + j);
        a = row == j ? pivot : sub(a, mul(factor, pivot));
        inverse = row == j ? rhs : sub(inverse, mul(factor, rhs));
    }
    if (lane < 16) {
        // The grouped readout adds the identity, so store U - I.
        re[base + index] = 2 * (inverse.r - float(row == col));
        im[base + index] = 2 * inverse.i;
    }
}

extern "C" __global__ void channel_backward(
    const float* re, const float* im, const float* gr, const float* gi, float* out,
    long long gr0, long long gr1, long long gr2, long long gi0, long long gi1, long long gi2
) {
    const int lane = threadIdx.x, index = lane % 16;
    const int row = index / 4, col = index % 4;
    const long long base = 16ll * blockIdx.x;
    const Complex inverse = {float(row == col) + .5f * re[base + index], .5f * im[base + index]};
    const Complex adjoint = conjugate(at_lane(inverse, col * 4 + row));
    const Complex grad = {gr[blockIdx.x * gr0 + row * gr1 + col * gr2],
                          gi[blockIdx.x * gi0 + row * gi1 + col * gi2]};
    Complex left{}, result{};
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        left = add(left, mul(at_lane(adjoint, row * 4 + j), at_lane(grad, j * 4 + col)));
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        result = add(result, mul(at_lane(left, row * 4 + j), at_lane(adjoint, j * 4 + col)));
    const Complex transposed = at_lane(result, col * 4 + row);
    if (lane < 16 && row == col)
        out[base + row] = -2 * result.i;
    if (lane < 16 && row < col) {
        const int pair = row * (7 - row) / 2 + col - row - 1;
        out[base + 4 + pair] = -2 * (result.r - transposed.r);
        out[base + 10 + pair] = -2 * (result.i + transposed.i);
    }
}
