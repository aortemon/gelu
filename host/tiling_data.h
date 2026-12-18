/*
 * tiling_data.h — POD structure shared between Host and Device (Ascend C).
 *
 * Passed to the kernel via its `tiling` GM_ADDR argument. Kept trivially
 * copyable and alignment-friendly (only uint32_t fields) so the same layout
 * is valid for the NPU tiling buffer and for the CPU-debug simulator.
 */
#ifndef LAB3_GELU_TILING_DATA_H
#define LAB3_GELU_TILING_DATA_H

#include <cstdint>

#ifdef __CCE_AICORE__
#define LAB3_TILING_ALIGN __attribute__((aligned(32)))
#else
#define LAB3_TILING_ALIGN alignas(32)
#endif

struct LAB3_TILING_ALIGN GeluTilingData {
    uint32_t totalElems;   // M * N (logical element count)
    uint32_t paddedElems;  // totalElems rounded up to 8 (32B vector block)
    uint32_t tileElems;    // UB tile length in elements (multiple of 8)
    uint32_t blockDim;     // number of vector blocks launched
    uint32_t elemsPerCore; // paddedElems / blockDim rounded up to 8
    uint32_t reserved;     // future use (keeps 32B alignment)
};

// 32B alignment for DataCopy on Ascend; one 32B block holds 8 float32.
constexpr uint32_t GELU_ELEM_ALIGN = 8;

static inline uint32_t GeluAlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1u) / a * a;
}

#endif  // LAB3_GELU_TILING_DATA_H
