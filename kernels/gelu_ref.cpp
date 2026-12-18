/*
 * gelu_ref.cpp — Reference kernel using the built-in AscendC::Gelu API.
 *
 * IMPORTANT: This kernel is ONLY used as a reference/orientation point for
 * correctness cross-checks and is NEVER called from gelu_naive.cpp or
 * gelu_ub_tiling.cpp.  CANN's built-in AscendC::Gelu implements the tanh
 * approximation
 *      Gelu(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
 * (CANN implements it in the algebraically equivalent rational-exp form
 *  x / (exp(-|y|) + 1) * exp(min(y, 0)), y = 1.5957691*(x + 0.044715*x^3)),
 * which differs from the exact erf definition by up to ~3e-4.  Therefore the
 * validation reference is a double-precision erf GELU computed on the host
 * and rounded to float32; the deviation of this kernel from that reference is
 * reported explicitly in metrics.csv as `ref_vs_exact`.
 *
 * The kernel uses the same double-buffered UB tiling pipeline as ub_tiling so
 * that the timing comparison isolates the math-formula cost.
 *
 * Launch: gelu_ref_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
 */
#include "kernel_operator.h"
#include "host/tiling_data.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void gelu_ref_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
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

    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> tmpBuf;

    pipe.InitBuffer(inQueue, 2, tile * sizeof(float));
    pipe.InitBuffer(outQueue, 2, tile * sizeof(float));
    // AscendC::Gelu simplified algorithm needs 2 temp float tensors of chunk
    // size; stackSize = tmpBufferSize / 2 rounded down to 64 elements.
    pipe.InitBuffer(tmpBuf, 2u * tile * sizeof(float));
    LocalTensor<uint8_t> sharedTmp = tmpBuf.Get<uint8_t>();

    for (uint32_t off = 0; off < count; off += tile) {
        const uint32_t n = (count - off < tile) ? (count - off) : tile;

        LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        DataCopy(xLocal, xGlobal[off], n);
        inQueue.EnQue(xLocal);

        xLocal = inQueue.DeQue<float>();
        LocalTensor<float> yLocal = outQueue.AllocTensor<float>();
        AscendC::Gelu(yLocal, xLocal, sharedTmp, n);  // built-in reference only
        inQueue.FreeTensor(xLocal);
        outQueue.EnQue(yLocal);

        yLocal = outQueue.DeQue<float>();
        DataCopy(yGlobal[off], yLocal, n);
        outQueue.FreeTensor(yLocal);
    }
}
