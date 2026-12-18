/*
 * gelu_naive.cpp — Kernel 1: naive Ascend C GELU implementation.
 *
 * Characteristics (intentionally unoptimized, baseline for speedup S):
 *   - Single monolithic TPipe buffer per tensor (no UB tiling budget planning).
 *   - NO queue / NO double buffering: every tile executes sequentially
 *     CopyIn (MTE2) -> Compute (V) -> CopyOut (MTE3) with full pipe barriers,
 *     so GM latency is fully exposed on every iteration.
 *   - Small fixed tile (NAIVE_TILE elements) => many round trips to GM.
 *   - Uses only basic vector primitives; AscendC::Gelu is NOT used.
 *
 * Launch: gelu_naive_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
 * Tiling: global (whole-tensor) tiling; work is split evenly across blocks.
 */
#include "kernel_operator.h"
#include "gelu_erf_ops.h"
#include "host/tiling_data.h"

using namespace AscendC;

// Small fixed tile to expose GM latency (naive: no UB budget exploitation).
constexpr uint32_t NAIVE_TILE_ELEMS = 1024;  // 4 KB per float32 buffer

extern "C" __global__ __aicore__ void gelu_naive_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const __gm__ GeluTilingData* td = reinterpret_cast<const __gm__ GeluTilingData*>(tiling);

    const uint32_t bid = GetBlockIdx();
    const uint32_t start = bid * td->elemsPerCore;
    if (start >= td->paddedElems) {
        return;
    }
    const uint32_t remain = td->paddedElems - start;
    const uint32_t count = (remain < td->elemsPerCore) ? remain : td->elemsPerCore;

    GlobalTensor<float> xGlobal;
    GlobalTensor<float> yGlobal;
    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x) + start, count);
    yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + start, count);

    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf;
    TBuf<TPosition::VECCALC> outBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> maskBuf;

    const uint32_t tile = NAIVE_TILE_ELEMS;
    pipe.InitBuffer(inBuf, tile * sizeof(float));
    pipe.InitBuffer(outBuf, tile * sizeof(float));
    pipe.InitBuffer(workBuf, 2u * tile * sizeof(float));  // bufA + bufB
    pipe.InitBuffer(maskBuf, 256u);                       // ceil(1024/8)=128B -> 256B aligned

    LocalTensor<float> xLocal = inBuf.Get<float>();
    LocalTensor<float> yLocal = outBuf.Get<float>();
    LocalTensor<float> workAll = workBuf.Get<float>();
    LocalTensor<float> bufA = workAll[0];
    LocalTensor<float> bufB = workAll[tile];
    LocalTensor<uint8_t> cmpMask = maskBuf.Get<uint8_t>();

    for (uint32_t off = 0; off < count; off += tile) {
        uint32_t n = (count - off < tile) ? (count - off) : tile;

        // --- CopyIn (blocking, no pipeline) ---
        DataCopy(xLocal, xGlobal[off], n);
        PipeBarrier<PIPE_ALL>();

        // --- Compute ---
        GeluErf::GeluErfVector(yLocal, xLocal, bufA, bufB, cmpMask, n);
        PipeBarrier<PIPE_ALL>();

        // --- CopyOut (blocking, no pipeline) ---
        DataCopy(yGlobal[off], yLocal, n);
        PipeBarrier<PIPE_ALL>();
    }
}
