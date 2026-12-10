#include "v60_compact_forward.h"

#include <vector>

using namespace compact_diagonal;

extern "C" void compact_local_adjoint(
    const float* input, const float* incoming, float* gradients,
    const float* basis, const float* state, const float* projection_incoming, float* projection_gradients) {
    auto c = [input](int i) { return Complex{input[2 * i], input[2 * i + 1]}; };
    auto d = advance_adjoint(c(0), c(1), c(2), c(3), c(4), {incoming[0], incoming[1]});
    const Complex step[] = {d.pole, d.weight, d.factor, d.state, d.source};
    for (int i = 0; i < 5; ++i) {
        gradients[2 * i] = step[i].r;
        gradients[2 * i + 1] = step[i].i;
    }
    auto matrix = [](const float* x) {
        return Matrix{{{x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, {x[6], x[7]}}};
    };
    ProjectGradient dq = project_adjoint(matrix(basis), matrix(state),
        {{projection_incoming[0], projection_incoming[1], projection_incoming[2], projection_incoming[3]}});
    for (int j = 0; j < 2; ++j) {
        Matrix grad = j == 0 ? dq.basis : dq.state;
        for (int i = 0; i < 4; ++i) {
            projection_gradients[8 * j + 2 * i] = grad.e[i].r;
            projection_gradients[8 * j + 2 * i + 1] = grad.e[i].i;
        }
    }
}

extern "C" void compact_observable_adjoint(int modes, float epsilon, const Packed* raw,
    const float* weights, const float* incoming, float* source_gradient, float* weight_gradient) {
    Parameters p{};
    p.observable = weights;
    std::vector<Partial> partial(modes);
    float power = 0.f, coupling = 0.f;
    for (int mode = 0; mode < modes; ++mode) {
        Samples samples[4]{};
        for (int d = 0; d < 4; ++d) {
            const Packed* sample = raw + (d * modes + mode) * 2;
            samples[d].entry[mode % 2] = sample[0];
            samples[d].entry[mode % 2 + 2] = sample[1];
        }
        partial[mode] = observable(p, samples, mode, modes);
        power += partial[mode].power;
        coupling += dot(partial[mode].quadratic, {incoming[2 * mode], incoming[2 * mode + 1]});
    }
    float inv = reciprocal_sqrt(power / (4.f * modes) + epsilon);
    float d_power = -coupling * inv * inv * inv / (4.f * modes);
    for (int mode = 0; mode < modes; ++mode) {
        Complex pre[4], grads[4];
        for (int d = 0; d < 4; ++d) {
            const Packed* sample = raw + (d * modes + mode) * 2;
            pre[d] = {widen(sample[0]), widen(sample[1])};
        }
        float dw[62];
        observable_adjoint(weights + mode, pre, modes, {incoming[2 * mode], incoming[2 * mode + 1]},
                           inv, d_power, grads, dw);
        for (int d = 0; d < 4; ++d) {
            float* dx = source_gradient + (d * modes + mode) * 2;
            dx[0] = grads[d].r;
            dx[1] = grads[d].i;
        }
        for (int i = 0; i < 62; ++i)
            weight_gradient[i * modes + mode] = dw[i];
    }
}

// Host-only indexing and arithmetic oracle for the tiled CUDA forward.
extern "C" void compact_host(
    int length, int heads, bool coarse, const Packed* drive, const float* gain, const float* positive_table,
    const float* controller, const float* bias, const float* cap, const float* basis_values,
    const float* poles, const float* weights, const float* reference_controls, float eps,
    Packed* samples, float* projection,
    float* result) {
    const Parameters params{drive, gain, positive_table, controller, bias, cap, basis_values, poles, weights};
    const int width = coarse ? length / 2 : length;
    const int pixels = width * width;
    const int modes = 2 * heads;
    std::vector<Partial> partials(pixels * modes);
    std::vector<Site> row(length);
    std::vector<Matrix> horizontal(2 * length);
    std::vector<Matrix> vertical(2 * length);
    std::vector<Samples> paths(4 * pixels);
    for (int head = 0; head < heads; ++head) {
        Matrix basis = load_basis(params, head);
        for (int yrev = 0; yrev < 2; ++yrev) {
            for (auto& state : vertical)
                state = {};
            for (int t = 0; t < length; ++t) {
                int y = yrev ? length - 1 - t : t;
                for (int x = 0; x < length; ++x) {
                    row[x] = prepare(params, y * length + x, head, heads, basis);
                    if (reference_controls) {
                        const float* control = reference_controls + ((y * length + x) * heads + head) * 8;
                        for (int axis = 0; axis < 2; ++axis) {
                            const float* c = control + axis * 4;
                            row[x].axis[axis] = {c[0], c[1], c[2], c[3]};
                        }
                    }
                }
                for (int xrev = 0; xrev < 2; ++xrev) {
                    Matrix state{};
                    for (int s = 0; s < length; ++s) {
                        int x = xrev ? length - 1 - s : s;
                        for (int lane = 0; lane < 4; ++lane)
                            state.e[lane] = advance(params, row[x].axis[0], 0, xrev, head, heads,
                                                    lane, state.e[lane], row[x].write.e[lane]);
                        horizontal[xrev * length + x] = state;
                    }
                }
                for (int x = 0; x < length; ++x) {
                    for (int xrev = 0; xrev < 2; ++xrev) {
                        int position = xrev * length + x;
                        auto& state = vertical[position];
                        for (int lane = 0; lane < 4; ++lane)
                            state.e[lane] = advance(params, row[x].axis[1], 1, yrev, head, heads,
                                lane, state.e[lane], horizontal[position].e[lane]);
                        if (coarse && (x % 2 != 1 - xrev || y % 2 != 1 - yrev))
                            continue;
                        int pixel = coarse ? (y / 2) * width + x / 2 : y * width + x;
                        int direction = 2 * yrev + xrev;
                        Projected projected = project_float(basis, state);
                        paths[4 * pixel + direction] = pack(projected);
                        float* dest = projection + (4 * pixel + direction) * 2 * modes + 2 * head;
                        dest[0] = projected.entry[0];
                        dest[1] = projected.entry[1];
                        dest[modes] = projected.entry[2];
                        dest[modes + 1] = projected.entry[3];
                    }
                }
            }
        }
        for (int pixel = 0; pixel < pixels; ++pixel) {
            const Samples* fields = paths.data() + 4 * pixel;
            for (int d = 0; d < 4; ++d) {
                Packed* dest = samples + (4 * pixel + d) * 2 * modes + 2 * head;
                dest[0] = fields[d].entry[0];
                dest[1] = fields[d].entry[1];
                dest[modes] = fields[d].entry[2];
                dest[modes + 1] = fields[d].entry[3];
            }
            for (int lane = 0; lane < 2; ++lane) {
                int mode = 2 * head + lane;
                partials[pixel * modes + mode] = observable(params, fields, mode, modes);
            }
        }
    }
    for (int pixel = 0; pixel < pixels; ++pixel) {
        const Partial* row = partials.data() + pixel * modes;
        float sum = 0.f;
        for (int mode = 0; mode < modes; ++mode)
            sum += row[mode].power;
        for (int mode = 0; mode < modes; ++mode) {
            Complex value = finish(row[mode], sum / (4.f * modes), eps);
            result[pixel * 2 * modes + mode] = value.r;
            result[pixel * 2 * modes + modes + mode] = value.i;
        }
    }
}
