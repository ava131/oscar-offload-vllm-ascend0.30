// SPDX-License-Identifier: Apache-2.0
// Archive #91/#145/#175: independent BF16-output merge launch ABI.
#pragma once
#include <cstdint>
namespace oscar_ascend {
void merge_lse_bf16_launch(void* stream, void* partial, void* partial_lse,
    void* output, void* lse, void* status, int64_t rows, int64_t splits,
    int64_t dim, uint32_t cores);
}
