/*
 * gelu_ub_tiling.cpp — Kernel 2: optimized GELU (erf-exact) for Ascend C.
 *
 * Optimizations vs. naive_kernel:
 *   1. UB tiling sized from the Unified Buffer budget (192 KB on Ascend910B):
 *      tileElems is computed by the host so that
 *          inQueue (2 x tile) + outQueue (2 x tile) + scratch (2 x tile + mask)
 *      fits into the configured UB budget.
 *   2. Vectorization: whole-tile basic vector ops (count-mode) instead of many
 *      small round trips; vector masks handle tail counts automatically.
 *   3. Double buffering: TQue<VECIN, 2> / TQue<VECOUT, 2> with depth 2 forms a
 *      CopyIn (MTE2) -> Compute (V) -> CopyOut (MTE3) pipeline that overlaps
 *      global-memory latency of the next/previous tile with computation.
 *   4. AscendC::Gelu is NOT used: GELU is evaluated via erf (A&S 7.1.26,
 *      21 FLOPs/element, see gelu_erf_ops.h).
 *
 * Launch: gelu_ub_tiling_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
 */
#include "kernel_operator.h"
#include "gelu_erf_ops.h"
#include "host/tiling_data.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void gelu_ub_tiling_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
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
    const uint32_t tile = td->tileElems;

    GlobalTensor<float> xGlobal;
    GlobalTensor<float> yGlobal;
    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x) + start, count);
    yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + start, count);

    TPipe pipe;

    // Double-buffered input/output queues (TQue depth = 2).
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;

    // Scratch for erf computation + compare mask.
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> maskBuf;

    pipe.InitBuffer(inQueue, 2, tile * sizeof(float));
    pipe.InitBuffer(outQueue, 2, tile * sizeof(float));
    pipe.InitBuffer(workBuf, 2u * tile * sizeof(float));
    pipe.InitBuffer(maskBuf, ((tile / 8u) + 31u) / 32u * 32u);

    LocalTensor<float> workAll = workBuf.Get<float>();
    LocalTensor<float> bufA = workAll[0];
    LocalTensor<float> bufB = workAll[tile];
    LocalTensor<uint8_t> cmpMask = maskBuf.Get<uint8_t>();

    for (uint32_t off = 0; off < count; off += tile) {
        const uint32_t n = (count - off < tile) ? (count - off) : tile;

        // ---- Stage 1: CopyIn (MTE2) --------------------------------------
        LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        DataCopy(xLocal, xGlobal[off], n);
        inQueue.EnQue(xLocal);

        // ---- Stage 2: Compute (V) ----------------------------------------
        xLocal = inQueue.DeQue<float>();
        LocalTensor<float> yLocal = outQueue.AllocTensor<float>();
        GeluErf::GeluErfVector(yLocal, xLocal, bufA, bufB, cmpMask, n);
        inQueue.FreeTensor(xLocal);
        outQueue.EnQue(yLocal);

        // ---- Stage 3: CopyOut (MTE3) -------------------------------------
        yLocal = outQueue.DeQue<float>();
        DataCopy(yGlobal[off], yLocal, n);
        outQueue.FreeTensor(yLocal);
    }
}
