#ifndef LAB3_GELU_TILING_DATA_H
#define LAB3_GELU_TILING_DATA_H

#include <cstdint>

#ifdef __CCE_AICORE__
#define LAB3_TILING_ALIGN __attribute__((aligned(32)))
#else
#define LAB3_TILING_ALIGN alignas(32)
#endif

struct LAB3_TILING_ALIGN GeluTilingData {
    uint32_t totalElems;
    uint32_t paddedElems;
    uint32_t tileElems;
    uint32_t blockDim;
    uint32_t elemsPerCore;
    uint32_t reserved;
};

constexpr uint32_t GELU_ELEM_ALIGN = 8;

static inline uint32_t GeluAlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1u) / a * a;
}

#endif
