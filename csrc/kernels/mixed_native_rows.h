// SPDX-License-Identifier: Apache-2.0
// Included in the mixed CV reader. Reuse naturalBuf only after the previous
// MTE3 has finished. A 64-row lane may straddle two non-contiguous pages.
  __aicore__ void PublishNative(int64_t start, bool value, int32_t subtile) {
    auto batch = naturalBuf.Get<bfloat16_t>();
    const int64_t begin = start + lane * kHalfKv;
    const int64_t count = Min64(kHalfKv, kvend - begin);
    Duplicate(batch.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), kElements);
    Fence<HardEvent::V_MTE2>();
    for (int64_t j = 0; j < count;) {
      const int64_t position = begin + j;
      const int64_t rows = Min64(count - j, 128 - position % 128);
      int64_t block = 0, inpage = 0;
      if (Physical(position, block, inpage)) {
        const int64_t offset = oscar_mixed::NativeOffset(block, position % 128,
            kvhead, g.hk, g.blocks, g.pageStride, g.paddingBytes, g.ssmOffset,
            value, g.bnsd);
        if (offset < 0) {
          error = 1;
        } else {
          DataCopyExtParams copy{static_cast<uint16_t>(rows), D*2,
              static_cast<uint32_t>(g.bnsd ? 0 : (g.hk-1)*D*2), 0, 0};
          DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
          DataCopyPad(batch[j*D], nativeCache[offset], copy, pad);
        }
      }
      j += rows;
    }
    Fence<HardEvent::MTE2_MTE3>();
    Fence<HardEvent::V_MTE3>();
    const int64_t slot = subtile * (2*kHalfKv) + lane * kHalfKv;
    DataCopy(operands[2*(value ? vOffset : kOffset) + slot*D], batch, kElements);
    Fence<HardEvent::MTE3_V>();
  }
