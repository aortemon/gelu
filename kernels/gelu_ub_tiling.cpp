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

    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;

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

        LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        DataCopy(xLocal, xGlobal[off], n);
        inQueue.EnQue(xLocal);

        xLocal = inQueue.DeQue<float>();
        LocalTensor<float> yLocal = outQueue.AllocTensor<float>();
        GeluErf::GeluErfVector(yLocal, xLocal, bufA, bufB, cmpMask, n);
        inQueue.FreeTensor(xLocal);
        outQueue.EnQue(yLocal);

        yLocal = outQueue.DeQue<float>();
        DataCopy(yGlobal[off], yLocal, n);
        outQueue.FreeTensor(yLocal);
    }
}
