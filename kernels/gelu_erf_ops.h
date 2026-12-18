#ifndef LAB3_GELU_ERF_OPS_H
#define LAB3_GELU_ERF_OPS_H

#include "kernel_operator.h"

namespace GeluErf {

constexpr float INV_SQRT2 = 0.70710678118654752440f;
constexpr float ERF_P     = 0.3275911f;
constexpr float ERF_A1    =  0.254829592f;
constexpr float ERF_A2    = -0.284496736f;
constexpr float ERF_A3    =  1.421413741f;
constexpr float ERF_A4    = -1.453152027f;
constexpr float ERF_A5    =  1.061405429f;

__aicore__ inline void GeluErfChunk(const AscendC::LocalTensor<float>& dst,
                                    const AscendC::LocalTensor<float>& src,
                                    const AscendC::LocalTensor<float>& bufA,
                                    const AscendC::LocalTensor<float>& bufB,
                                    const AscendC::LocalTensor<uint8_t>& cmpMask,
                                    uint32_t n)
{
    using namespace AscendC;

    Muls(dst, src, INV_SQRT2, n);
    PipeBarrier<PIPE_V>();

    Abs(bufA, dst, n);
    PipeBarrier<PIPE_V>();

    Muls(bufB, bufA, ERF_P, n);
    PipeBarrier<PIPE_V>();
    Adds(bufB, bufB, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Duplicate(bufA, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Div(bufB, bufA, bufB, n);
    PipeBarrier<PIPE_V>();

    Muls(bufA, bufB, ERF_A5, n);
    PipeBarrier<PIPE_V>();
    Adds(bufA, bufA, ERF_A4, n);
    PipeBarrier<PIPE_V>();
    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();
    Adds(bufA, bufA, ERF_A3, n);
    PipeBarrier<PIPE_V>();
    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();
    Adds(bufA, bufA, ERF_A2, n);
    PipeBarrier<PIPE_V>();
    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();
    Adds(bufA, bufA, ERF_A1, n);
    PipeBarrier<PIPE_V>();
    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();

    Mul(bufB, dst, dst, n);
    PipeBarrier<PIPE_V>();
    Muls(bufB, bufB, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Exp(bufB, bufB, n);
    PipeBarrier<PIPE_V>();

    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();

    Mul(bufA, bufA, src, n);
    PipeBarrier<PIPE_V>();
    Muls(bufB, bufA, 0.5f, n);
    PipeBarrier<PIPE_V>();

    Sub(bufA, src, bufB, n);
    PipeBarrier<PIPE_V>();

    CompareScalar(cmpMask, src, 0.0f, CMPMODE::LT, n);
    PipeBarrier<PIPE_V>();

    Select(dst, cmpMask, bufB, bufA, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void GeluErfVector(const AscendC::LocalTensor<float>& dst,
                                     const AscendC::LocalTensor<float>& src,
                                     const AscendC::LocalTensor<float>& bufA,
                                     const AscendC::LocalTensor<float>& bufB,
                                     const AscendC::LocalTensor<uint8_t>& cmpMask,
                                     uint32_t n)
{
    if (n == 0) {
        return;
    }
    const uint32_t full = (n / 64u) * 64u;
    const uint32_t rem = n - full;
    if (full > 0) {
        GeluErfChunk(dst, src, bufA, bufB, cmpMask, full);
    }
    if (rem > 0) {
        const uint32_t off = full;
        GeluErfChunk(dst[off], src[off], bufA[off], bufB[off], cmpMask, 64u);
    }
}

__aicore__ inline uint32_t GeluScratchBytes(uint32_t tileElems)
{
    const uint32_t floatScratch = 2u * tileElems * static_cast<uint32_t>(sizeof(float));
    const uint32_t maskBytes = ((tileElems / 8u) + 31u) / 32u * 32u;
    return floatScratch + maskBytes;
}

}

#endif
