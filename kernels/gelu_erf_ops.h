/*
 * gelu_erf_ops.h — Device-side GELU (exact erf definition) built ONLY from
 * basic Ascend C vector primitives (no AscendC::Gelu and no AscendC::Erf).
 *
 * Mathematical definition
 * -----------------------
 *      GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
 *
 * CANN does not expose an ERF vector hardware instruction on the Ascend 910B
 * (dav_c220) vector pipeline, so erf(z) is evaluated with the Abramowitz &
 * Stegun 7.1.26 polynomial approximation:
 *
 *      erf(z)  = sign(z) * ( 1 - R(|z|) )
 *      erfc(a) = 1 - erf(a) = R(a) = P(t) * exp(-a^2),  t = 1 / (1 + p*a)
 *      P(t)    = t * (a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
 *
 * with p = 0.3275911, a1 = 0.254829592, a2 = -0.284496736,
 *      a3 = 1.421413741, a4 = -1.453152027, a5 = 1.061405429.
 * Maximum absolute error of the erf approximation: <= 1.5e-7.
 *
 * Numerically stable GELU formulation (avoids the 1 - erf cancellation in the
 * negative tail, where GELU(x) is tiny):
 *
 *      z = x / sqrt(2),  a = |z|,  R = erfc(a) = P(t) * exp(-z^2)
 *      GELU(x) =  x - 0.5*x*R      for x >= 0
 *      GELU(x) =      0.5*x*R      for x <  0
 *
 * The two branches are merged with a single compare + select on (x < 0).
 * This is algebraically identical to 0.5*x*(1 + erf(z)) but keeps relative
 * accuracy in the negative tail (max rel error ~1.6e-3 with eps=1e-7).
 *
 * Operation count per element (FLOP_PER_ELEMENT = 21, see host/metrics.hpp):
 *   z  = x * INV_SQRT2 .........................................  1 mul
 *   az = |z| ...................................................  1 abs
 *   den = 1 + p * az ...........................................  1 mul + 1 add
 *   t  = 1 / den  (Duplicate(1.0) + exact Div) .................  1 div
 *   P(t) via Horner: (a5*t + a4)*t + a3 ... then * t ...........  5 mul + 4 add = 9
 *   z2 = z * z .................................................  1 mul
 *   -z2 = z2 * (-1) ............................................  1 mul
 *   e  = exp(-z2) ..............................................  1 exp
 *   R  = P * e .................................................  1 mul
 *   xR = x * R .................................................  1 mul
 *   S  = 0.5 * xR ..............................................  1 mul
 *   pos = x - S ................................................  1 sub
 *   GELU = select(x < 0, S, pos) ......... compare + select are predicate ops
 *   ------------------------------------------------------------------
 *   TOTAL ......................................................  21 FLOPs
 *
 * NOTE: Ascend's Reciprocal() is the raw ~12-bit hardware estimate (VREC)
 *       and is NOT accurate enough for float32 GELU; exact Div() is used.
 */
#ifndef LAB3_GELU_ERF_OPS_H
#define LAB3_GELU_ERF_OPS_H

#include "kernel_operator.h"

namespace GeluErf {

// Abramowitz & Stegun 7.1.26 constants (float32)
constexpr float INV_SQRT2 = 0.70710678118654752440f;  // 1 / sqrt(2)
constexpr float ERF_P     = 0.3275911f;
constexpr float ERF_A1    =  0.254829592f;
constexpr float ERF_A2    = -0.284496736f;
constexpr float ERF_A3    =  1.421413741f;
constexpr float ERF_A4    = -1.453152027f;
constexpr float ERF_A5    =  1.061405429f;

/*
 * Evaluate GELU on one chunk with count a multiple of 64 (the vector unit's
 * 256-byte CompareScalar granularity).  All vector primitives below are
 * validated for count % 64 == 0.
 */
__aicore__ inline void GeluErfChunk(const AscendC::LocalTensor<float>& dst,
                                    const AscendC::LocalTensor<float>& src,
                                    const AscendC::LocalTensor<float>& bufA,
                                    const AscendC::LocalTensor<float>& bufB,
                                    const AscendC::LocalTensor<uint8_t>& cmpMask,
                                    uint32_t n)
{
    using namespace AscendC;

    // 1. z = x / sqrt(2)                                    (1 mul)
    Muls(dst, src, INV_SQRT2, n);
    PipeBarrier<PIPE_V>();

    // 2. az = |z|                                           (1 abs)
    Abs(bufA, dst, n);
    PipeBarrier<PIPE_V>();

    // 3. t = 1 / (1 + p*|z|)                                (1 mul + 1 add + 1 div)
    //    Reciprocal() is only a 12-bit estimate -> use exact Div with 1.0f.
    Muls(bufB, bufA, ERF_P, n);
    PipeBarrier<PIPE_V>();
    Adds(bufB, bufB, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Duplicate(bufA, 1.0f, n);  // constant fill, not a FLOP
    PipeBarrier<PIPE_V>();
    Div(bufB, bufA, bufB, n);
    PipeBarrier<PIPE_V>();  // bufB = t

    // 4. P(t) = t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))    (5 mul + 4 add = 9)
    Muls(bufA, bufB, ERF_A5, n);  // a5 * t
    PipeBarrier<PIPE_V>();
    Adds(bufA, bufA, ERF_A4, n);  // a5*t + a4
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
    PipeBarrier<PIPE_V>();  // bufA = P(t)

    // 5. e = exp(-z^2)                                      (1 mul + 1 mul + 1 exp)
    Mul(bufB, dst, dst, n);
    PipeBarrier<PIPE_V>();
    Muls(bufB, bufB, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Exp(bufB, bufB, n);
    PipeBarrier<PIPE_V>();  // bufB = exp(-z^2)

    // 6. R = P(t) * exp(-z^2) ~= erfc(|z|)                   (1 mul)
    Mul(bufA, bufA, bufB, n);
    PipeBarrier<PIPE_V>();

    // 7. S = 0.5 * x * R   (negative branch)                 (1 mul + 1 mul)
    Mul(bufA, bufA, src, n);  // x * R
    PipeBarrier<PIPE_V>();
    Muls(bufB, bufA, 0.5f, n);  // bufB = S = 0.5*x*R
    PipeBarrier<PIPE_V>();

    // 8. pos = x - S   (x >= 0 branch)                       (1 sub)
    Sub(bufA, src, bufB, n);
    PipeBarrier<PIPE_V>();

    // 9. GELU = (x < 0) ? S : pos   (compare + select, no FLOP)
    CompareScalar(cmpMask, src, 0.0f, CMPMODE::LT, n);
    PipeBarrier<PIPE_V>();
    // mask bit == 1 -> src0 (S), else src1 (pos)
    Select(dst, cmpMask, bufB, bufA, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
    PipeBarrier<PIPE_V>();
}

/*
 * Compute GELU(src[0..n)) -> dst[0..n) using basic Ascend C vector ops.
 *   src, dst   : LocalTensor<float>, capacity >= tile (tile % 64 == 0)
 *   bufA, bufB : scratch LocalTensor<float>, capacity >= tile
 *   cmpMask    : scratch LocalTensor<uint8_t>, >= ceil(tile/8) bytes
 *
 * n may be ANY positive count (the last 8..63 elements of a tile are
 * handled): full 64-element chunks run directly; a remaining tail of
 * r = n % 64 elements is computed by re-running the last full 64-element
 * chunk at offset n - r (over-computing r' = 64 - r lanes that lie past n
 * but still inside the 64-aligned UB tile allocation).  Only the first n
 * elements are copied back to GM by the caller, so the extra lanes are
 * discarded.
 *
 * Calling the count-mode API with count % 64 != 0 directly is NOT legal for
 * CompareScalar (count * sizeof(T) must be divisible by 256 bytes) and would
 * abort on device, hence this explicit tail path.
 */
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
        const uint32_t off = full;  // multiple of 64 -> 256B aligned in UB
        GeluErfChunk(dst[off], src[off], bufA[off], bufB[off], cmpMask, 64u);
    }
}

/*
 * Bytes of UB scratch needed by GeluErfVector for a tile of `tileElems`:
 *   2 float buffers (bufA, bufB) + compare mask (1 bit per element, 32B
 *   aligned).  The input/output tensors are allocated separately by the
 *   caller (naive: TBuf; ub_tiling: TQue depth 2).
 */
__aicore__ inline uint32_t GeluScratchBytes(uint32_t tileElems)
{
    const uint32_t floatScratch = 2u * tileElems * static_cast<uint32_t>(sizeof(float));
    const uint32_t maskBytes = ((tileElems / 8u) + 31u) / 32u * 32u;
    return floatScratch + maskBytes;
}

}  // namespace GeluErf

#endif  // LAB3_GELU_ERF_OPS_H
