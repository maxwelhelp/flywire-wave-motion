#include <cuda_runtime.h>

template<bool Wave, bool Backward>
__global__ void gather(const float* history, const int* low_index, const int* targets,
                       const float* fraction, const float* lateral, const float* inhibition,
                       float* incoming, float* inhibitory, float* grad_history,
                       float* grad_fraction, float* grad_lateral, float* grad_inhibition,
                       int batch, int nodes, int edges) {
    constexpr int channels = Wave ? 2 : 1;
    const int edge = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = Backward ? 0 : blockIdx.y;
    const int last = Backward ? batch : first + 1;
    if (edge >= edges) return;
    const float z = fraction[edge], a = lateral[edge * channels];
    const float b = Wave ? lateral[edge * channels + 1] : 0;
    const float h = inhibition[edge];
    float dz = 0, da = 0, db = 0, dh = 0;
    for (int sample = first; sample < last; ++sample) {
        const int low = (sample * nodes * 4 + low_index[edge]) * channels;
        const int high = low + nodes * channels;
        const int target = sample * nodes + targets[edge];
        const float lx = history[low], hx = history[high];
        const float ly = Wave ? history[low + 1] : 0, hy = Wave ? history[high + 1] : 0;
        const float x = lx + z * (hx - lx), y = ly + z * (hy - ly);
        const float low_power = lx * lx + ly * ly, high_power = hx * hx + hy * hy;
        const float power = low_power + z * (high_power - low_power);
        if (Backward) {
            const float gx = incoming[target * channels];
            const float gy = Wave ? incoming[target * channels + 1] : 0;
            const float gh = inhibitory[target];
            const float dx = a * gx + b * gy, dy = a * gy - b * gx;
            const float power_grad = 2 * h * gh;
            atomicAdd(grad_history + low, (1 - z) * (dx + power_grad * lx));
            atomicAdd(grad_history + high, z * (dx + power_grad * hx));
            if (Wave) {
                atomicAdd(grad_history + low + 1, (1 - z) * (dy + power_grad * ly));
                atomicAdd(grad_history + high + 1, z * (dy + power_grad * hy));
            }
            dz += dx * (hx - lx) + dy * (hy - ly) + h * gh * (high_power - low_power);
            da += gx * x + gy * y;
            db += gy * x - gx * y;
            dh += gh * power;
        } else {
            atomicAdd(incoming + target * channels, a * x - b * y);
            if (Wave) atomicAdd(incoming + target * channels + 1, a * y + b * x);
            atomicAdd(inhibitory + target, h * power);
        }
    }
    if (Backward) {
        grad_fraction[edge] = dz;
        grad_lateral[edge * channels] = da;
        if (Wave) grad_lateral[edge * channels + 1] = db;
        grad_inhibition[edge] = dh;
    }
}

extern "C" int flywire_gather(const float* history, const int* low_index, const int* targets,
                              const float* fraction, const float* lateral, const float* inhibition,
                              float* incoming, float* inhibitory, float* grad_history,
                              float* grad_fraction, float* grad_lateral, float* grad_inhibition,
                              int batch, int nodes, int edges, int wave, int backward, cudaStream_t stream) {
    const int threads = 128;
    const dim3 grid((edges + threads - 1) / threads, backward ? 1 : batch);
    #define GATHER(w, b) gather<w, b><<<grid, threads, 0, stream>>>(history, low_index, targets,         fraction, lateral, inhibition, incoming, inhibitory, grad_history, grad_fraction,         grad_lateral, grad_inhibition, batch, nodes, edges)
    if (wave) {
        if (backward) GATHER(true, true);
        else GATHER(true, false);
    } else {
        if (backward) GATHER(false, true);
        else GATHER(false, false);
    }
    #undef GATHER
    return cudaGetLastError();
}

// Echo for the conservative local Hamiltonian split. Each shear leaves its
// three source quadratures intact, so the output determines the input exactly
// in real arithmetic. The dissipative parts remain in PyTorch's backward pass.
__global__ void triad_echo(const float* input, const float* weight, const int* order,
                            const float* seed, float* output, float* grad_weight,
                            int count, int operations) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= count) return;
    float x[6], adj[6];
    for (int j = 0; j < 6; ++j) {
        x[j] = input[6 * item + j];
        adj[j] = seed ? seed[6 * item + j] : 0;
    }
    float dg = 0;
    const float g = weight[item];
    for (int step = 0; step < operations; ++step) {
        const int cursor = seed ? operations - step - 1 : step;
        const int* entry = order + 4 * cursor;
        const int i = entry[0], j = entry[1], k = entry[2];
        const int ii = (i + 3) % 6, jj = (j + 3) % 6, kk = (k + 3) % 6;
        const float dt = entry[3] * 0.5f;
        const float ci = i >= 3 ? dt : -dt;
        const float cj = j >= 3 ? dt : -dt;
        const float ck = k >= 3 ? dt : -dt;
        const float a = x[i], b = x[j], c = x[k];
        if (seed) {
            const float di = adj[ii] * ci, dj = adj[jj] * cj, dk = adj[kk] * ck;
            adj[i] += g * (dj * c + dk * b);
            adj[j] += g * (di * c + dk * a);
            adj[k] += g * (di * b + dj * a);
            dg += di * b * c + dj * a * c + dk * a * b;
            x[ii] -= g * ci * b * c;
            x[jj] -= g * cj * a * c;
            x[kk] -= g * ck * a * b;
        } else {
            x[ii] += g * ci * b * c;
            x[jj] += g * cj * a * c;
            x[kk] += g * ck * a * b;
        }
    }
    for (int j = 0; j < 6; ++j) output[6 * item + j] = seed ? adj[j] : x[j];
    if (seed) grad_weight[item] = dg;
}

extern "C" int flywire_triad_echo(const float* input, const float* weight, const int* order,
                                 const float* seed, float* output, float* grad_weight,
                                 int count, int operations, cudaStream_t stream) {
    triad_echo<<<(count + 127) / 128, 128, 0, stream>>>(
        input, weight, order, seed, output, grad_weight, count, operations);
    return cudaGetLastError();
}

template<bool Wave>
__global__ void spatial_tick(const int* offsets, const int* targets, const int* order, const int* port,
                             const float* excit, const float* reference, const float* shunt,
                             const float* local, const float* drive, float* state,
                             float* current, float* next, int* counts, int cells, int batch,
                             int ticks, int time, bool mixing, bool bistable, bool plastic,
                             bool measure, bool skip_silent, bool write_boost, int nports,
                             float signed_drive, bool direct_write) {
    constexpr int c = Wave ? 2 : 1;
    constexpr int width = 2 * c + 2;
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= cells * batch) return;
    const int node = item % cells;
    const int sample = item / cells;
    const int slot = 5 * item;
    const int input = port[node];
    const int head = ((sample * ticks + time) * nports + input) * c;
    const float inv = 1.0f / (1 + current[slot + 4]);
    const float ref_x = current[slot + 2];
    const float ref_y = Wave ? current[slot + 3] : 0;
    const float a_re = (current[slot] + (input >= 0 ? drive[head] : 0) - signed_drive * ref_x) * inv;
    const float a_im = Wave ? (current[slot + 1] + (input >= 0 ? drive[head + 1] : 0)
                              - signed_drive * ref_y) * inv : 0;
    if (skip_silent && a_re == 0 && a_im == 0 && ref_x == 0 && ref_y == 0 &&
        current[slot + 4] == 0 && state[item * width] == 0 && state[item * width + c] == 0 &&
        (!Wave || (state[item * width + 1] == 0 && state[item * width + c + 1] == 0)) &&
        state[item * width + 2*c] == 0 && state[item * width + 2*c + 1] == 0.38f) return;
    for (int i = 0; i < 5; ++i) current[slot + i] = 0;
    const float* material = local + node * 8;
    const float pump = material[0], strength = material[1] * state[item * width + 2*c + 1];
    const float bx = state[item * width + c];
    const float by = Wave ? state[item * width + c + 1] : 0;
    const float power = bx * bx + by * by;
    const float factor = bistable ? 1 + 0.2f * (power - 0.32f * 0.32f) * (1 - power) : 0.95f;
    const float base_x = factor * (bx * cosf(material[2]) - by * sinf(material[2]));
    const float base_y = Wave ? factor * (bx * sinf(material[2]) + by * cosf(material[2])) : 0;
    float z[6] = {a_re, Wave ? ref_x + material[6] : 0, base_x,
                  a_im, Wave ? ref_y + material[7] : ref_x + pump, base_y};
    if (mixing) {
        for (int step = 0; step < 8; ++step) {
            const int* row = order + 4 * step;
            const int i = row[0], j = row[1], k = row[2];
            const float dt = 0.5f * row[3] * strength;
            const float a = z[i], p = z[j], b = z[k];
            z[(i + 3) % 6] += (i >= 3 ? dt : -dt) * p * b;
            z[(j + 3) % 6] += (j >= 3 ? dt : -dt) * a * b;
            z[(k + 3) % 6] += (k >= 3 ? dt : -dt) * a * p;
        }
    } else if (direct_write) {
        z[2] += strength * a_re;
        z[5] += strength * a_im;
    }
    if (write_boost) {
        const float amplitude = sqrtf(a_re * a_re + a_im * a_im);
        const float gain = 1 + 15 / (1 + expf(-(amplitude - 0.22f) / 0.035f));
        z[2] = base_x + gain * (z[2] - base_x);
        z[5] = base_y + gain * (z[5] - base_y);
    }
    if (plastic) {
        const float dbx = z[2] - base_x, dby = z[5] - base_y;
        float& trace = state[item * width + 2*c];
        float& weight = state[item * width + 2*c + 1];
        trace += 0.08f * (dbx * dbx + dby * dby - trace);
        const float useful = fmaxf(0, trace - 0.00001f);
        weight += 0.014f * (useful / (0.002f + useful) * (1.15f - weight) - 0.12f * (weight - 0.38f));
    }
    const float norm = fmaxf(1, sqrtf(z[2] * z[2] + z[5] * z[5]) / material[3]);
    state[item * width + c] = z[2] / norm;
    if (Wave) state[item * width + c + 1] = z[5] / norm;
    const float read = 0.06f * tanhf(3 * (ref_x * ref_x + ref_y * ref_y));
    float x = z[0] + material[4] * state[item * width] + read * z[2] / norm;
    float y = Wave ? z[3] + material[4] * state[item * width + 1] + read * z[5] / norm : 0;
    const float scale = rsqrtf(1 + x * x + y * y);
    x *= scale;
    y *= scale;
    state[item * width] = x;
    if (Wave) state[item * width + 1] = y;
    const float energy = x * x + y * y;
    const bool active = energy >= material[5];
    if (measure && active) atomicAdd(counts + ticks + time, 1);
    if (measure && (z[2] * z[2] + z[5] * z[5]) / (norm * norm) >= 0.32f * 0.32f)
        atomicAdd(counts + 2*ticks + time, 1);
    if (!active && skip_silent) return;
    if (!active) x = y = 0;
    if (measure) atomicAdd(counts + time, offsets[node + 1] - offsets[node]);
    for (int edge = offsets[node]; edge < offsets[node + 1]; ++edge) {
        const int dst = 5 * (sample * cells + targets[edge]);
        if (shunt[edge] != 0) {
            if (Wave) {
                const float a = reference[2*edge], b = reference[2*edge+1];
                atomicAdd(next + dst + 2, x*a - y*b);
                atomicAdd(next + dst + 3, y*a + x*b);
            } else atomicAdd(next + dst + 2, x * reference[edge]);
            atomicAdd(next + dst + 4, (active ? energy : 0) * shunt[edge]);
        } else if (Wave) {
            const float a = excit[2*edge], b = excit[2*edge+1];
            atomicAdd(next + dst, x*a - y*b);
            atomicAdd(next + dst + 1, y*a + x*b);
        } else atomicAdd(next + dst, x * excit[edge]);
    }
}

extern "C" int flywire_cell_step_material(const int* offsets, const int* targets, const int* order, const int* port,
                                 const float* excit, const float* ref, const float* shunt,
                                 const float* local, const float* drive, float* state,
                                 float* current, float* next, int* counts, int cells, int batch,
                                 int ticks, int time, int wave, int mixing, int bistable, int plastic,
                                 int measure, int skip_silent, int write_boost, int nports,
                                 float signed_drive, int direct_write, cudaStream_t stream) {
    const int blocks = (cells * batch + 127) / 128;
    #define CELL_STEP(w) spatial_tick<w><<<blocks,128,0,stream>>>(offsets, targets, order, port, excit, ref, shunt, \
        local, drive, state, current, next, counts, cells, batch, ticks, time, mixing, bistable, plastic, \
        measure, skip_silent, write_boost, nports, signed_drive, direct_write)
    if (wave) CELL_STEP(true);
    else CELL_STEP(false);
    #undef CELL_STEP
    return cudaGetLastError();
}
