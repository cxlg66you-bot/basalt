#include "mistral5_exl3_fixture.hpp"
#include "basalt/kernels/exl3_kernels.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdlib>

namespace k = basalt::kernels;
using namespace gateless;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
static T* device(size_t count, const T* source = nullptr) {
    T* p = nullptr;
    check(cudaMalloc(&p, count * sizeof(T)));
    if (source) check(cudaMemcpy(p, source, count * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    std::mt19937 rng(579);
    std::vector<Expert> experts;
    unsigned long long ptr[n];
    int32_t start[n + 1] = {}, ids[n], groups = n;
    uint32_t vec[n], down[n];
    k::Exl3RateBucket up[n], dn[n];
    std::vector<float> x(n * d), out(n * d);
    for (int i = 0; i < n; ++i) {
        const auto& e = experts.emplace_back(i, rng);
        ptr[i] = (unsigned long long) device(e.blob.size(), e.blob.data());
        vec[i] = e.vec;
        down[i] = e.down;
        start[i + 1] = i + 1;
        ids[i] = i;
        up[i] = {e.u, i, 1, 0};
        dn[i] = {e.v, i, 1, 0};
        std::copy(e.x.begin(), e.x.end(), x.begin() + i * d);
    }
    auto* y = device<float>(out.size());
    auto* index = device(n, ids);
    auto* scratch = device<uint8_t>(k::exl3_expert_gateless_scratch_bytes(n, d, f));
    k::exl3_expert_grouped_gateless_v8(d, f, device(n, ptr), device(n + 1, start), device(1, &groups),
        index, index, device(n, vec), device(n, down), index, up, n, index, dn, n, n,
        device(x.size(), x.data()), scratch, y, nullptr, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    auto* weights = device<uint16_t>(d * f);
    std::vector<uint16_t> host(d * f);
    for (int i = 0; i < n; ++i) {
        const auto& e = experts[i];
        if (!e.check(out.data() + i * d, 0.0001f)) return 1;
        for (bool second : {false, true}) {
            const int in = second ? f : d, rows = second ? d : f;
            const size_t suh = e.vec + (second ? 2 * (d + f) : 0);
            const void* blob = (const void*) ptr[i];
            k::exl3_dequant_mat_f16_multi(second ? e.v : e.u, in, rows, second ? e.down : 0, suh, suh + 2 * in,
                                         &blob, &weights, 1, nullptr);
            check(cudaMemcpy(host.data(), weights, host.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> basis(in), reference(rows);
            basis[in / 2 + i] = 1;
            e.apply(second, basis.data(), reference.data());
            for (int j = 0; j < rows; ++j) {
                const float got = k::f32_from_f16(host[j * in + in / 2 + i]);
                if (!std::isfinite(got) || std::abs(got - reference[j]) > 1e-6 + 0.0006 * std::abs(reference[j])) return 2;
            }
        }
    }
    // A replay with a missing home, an empty group and a repeated expert. Keep every group's original index.
    namespace m = basalt::models::mistral5;
    ptr[1] = 0;
    int32_t route[n] = {4, 1, 0, 4, 2};
    auto* tab = device(n, ptr);
    auto* local = device<int32_t>(n);
    auto* bounds = device<int32_t>(n + 1);
    auto* tok = device<int32_t>(n);
    auto* dst = device<int32_t>(n);
    m::local_expert_ids(device(n, route), tab, local, n, nullptr);
    k::moe_sort(local, n, 1, n, device<uint8_t>(k::moe_sort_scratch(n, n)), bounds, tok, dst, device<int32_t>(n), nullptr);
    for (int i = 0; i < n; ++i) std::copy(experts[route[i]].x.begin(), experts[route[i]].x.end(), x.begin() + i * d);
    check(cudaMemset(y, 0, out.size() * sizeof(float)));
    k::exl3_expert_grouped_gateless_v8(d, f, tab, bounds, device(1, &groups), dst, tok, device(n, vec),
        device(n, down), index, up, n, index, dn, n, n, device(x.size(), x.data()), scratch, y, nullptr, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (route[i] == 1) {
            for (int j = 0; j < d; ++j) if (out[i * d + j] != 0) return 3;
        } else if (!experts[route[i]].check(out.data() + i * d, 0.0001f)) return 4;
    }
    auto* half = device<uint16_t>(x.size());
    auto* input = device(x.size(), x.data());
    std::vector<uint16_t> converted(x.size());
    for (bool gather : {true, false}) {
        m::expert_half(input, gather ? device(n, route) : nullptr, half, n, d, cap, nullptr);
        check(cudaMemcpy(converted.data(), half, converted.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n * d; ++i) {
            const float a = std::max(0.f, cap * std::tanh(x[i] / cap));
            const float ref = gather ? x[route[i / d] * d + i % d] : a * a;
            if (std::abs(k::f32_from_f16(converted[i]) - ref) > 0.0005f) return 5;
        }
    }
    m::expert_scatter(input, device(n, ids), y, n, d, nullptr);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (out != x) return 6;
    return 0;
}
