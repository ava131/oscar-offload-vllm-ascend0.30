// D256 private candidate writer; flags control early skip, history DMA and optional counters.
#pragma once
#include <cstdint>
namespace oscar_ascend {
void store_aligned_int2_runs_launch(void* stream,void* rotated_key,void* rotated_value,
    void* original_key,void* original_value,void* slots,void* positions,
    void* packed,void* raw_key,void* raw_value,void* tags,void* status,
    int64_t tokens,int64_t heads,int64_t dim,int64_t block_tokens,int64_t blocks,
    int64_t offset,int64_t page_stride,int64_t key_stride,int64_t value_stride,
    int64_t tag_stride,int64_t sink,int64_t recent,float k_clip,float v_clip,
    int32_t flags,void* counters,uint32_t cores);
}
