#include "mistral5_exl3_fixture.hpp"

int main() {
    using namespace gateless;
    std::mt19937 rng(579);
    for (int i = 0; i < n; ++i) {
        Expert e(i, rng);
        std::vector<float> got(d);
        const float* x = e.x.data();
        float* y = got.data();
        cpu::exl3_gateless_up_down(cpu::exl3_isa(), e.u, e.v, e.blob.data(), &x, 1, d, f, cap, &y);
        if (!e.check(y, 0.001f)) return 1;
    }
    return 0;
}
