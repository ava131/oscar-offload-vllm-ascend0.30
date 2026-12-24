// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#ifndef OSCAR_MIXED_FN
#define OSCAR_MIXED_FN inline
#endif

namespace oscar_mixed {
// The unified reader receives *virtual 128-token* block numbers. A replicated
// KV head can leave a hole after every slab. Reject these holes as well as
// indices outside the allocation. Return a BF16 element offset, not bytes.
OSCAR_MIXED_FN int64_t NativeOffset(int64_t virtualBlock, int64_t token,
    int64_t head, int64_t heads, int64_t blocks, int64_t slabBytes,
    int64_t paddingBytes, int64_t ssmOffset, bool value, bool bnsd) {
  const int64_t blockBytes = 128 * heads * 256 * 2;
  const int64_t stride = paddingBytes / blockBytes;
  if (virtualBlock < 0 || stride <= 0 || virtualBlock / stride >= blocks ||
      virtualBlock % stride >= slabBytes / blockBytes) return -1;
  const int64_t base = ssmOffset + (slabBytes == paddingBytes
      ? (value ? blocks * slabBytes : 0)
      : blocks * slabBytes + (value ? slabBytes : 0));
  const int64_t row = bnsd ? head * 128 + token : token * heads + head;
  return base / 2 + virtualBlock * (blockBytes / 2) + row * 256;
}

// BF16 reads all causal tokens from the native cache after reshape_and_cache.
// Use the existing 3*S partials and merge arena. Align partition starts to
// avoid fragmenting a physical block across two vector work items.
OSCAR_MIXED_FN int64_t Boundary(int64_t length, int64_t parts, int64_t index) {
  const int64_t width = ((length + parts * 128 - 1) / (parts * 128)) * 128;
  return width * index < length ? width * index : length;
}
}
