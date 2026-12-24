// include/basalt/models/qwen4exp/decode/dspine2_capture.hpp - the device buffers the verifier fills for the DSpine2
// drafter while it runs a window (one row per window row).
#pragma once

#include <cstdint>

namespace basalt::core {

struct Dspine2Capture {
    int32_t* qsa_sel = nullptr;   ///< [5][rows][2048] int32: cells selected by the target QSA layers 23, 27, 31, 35, 39
    uint16_t* gdn_x = nullptr;    ///< [2][rows][2048] bf16: hidden inputs of the target GDN layers 34 and 38
    int rows = 0;                 ///< rows the buffers hold (the verifier's window width)
};

}  // namespace basalt::core
