#include "kernel_operator.h"
#include "gelu_erf_ops.h"
#include "host/tiling_data.h"

using namespace AscendC;

constexpr uint32_t NAIVE_TILE_ELEMS = 1024;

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
    pipe.InitBuffer(workBuf, 2u * tile * sizeof(float));
    pipe.InitBuffer(maskBuf, 256u);

    LocalTensor<float> xLocal = inBuf.Get<float>();
    LocalTensor<float> yLocal = outBuf.Get<float>();
    LocalTensor<float> workAll = workBuf.Get<float>();
    LocalTensor<float> bufA = workAll[0];
    LocalTensor<float> bufB = workAll[tile];
    LocalTensor<uint8_t> cmpMask = maskBuf.Get<uint8_t>();

    for (uint32_t off = 0; off < count; off += tile) {
        uint32_t n = (count - off < tile) ? (count - off) : tile;

        DataCopy(xLocal, xGlobal[off], n);
        PipeBarrier<PIPE_ALL>();

        GeluErf::GeluErfVector(yLocal, xLocal, bufA, bufB, cmpMask, n);
        PipeBarrier<PIPE_ALL>();

        DataCopy(yGlobal[off], yLocal, n);
        PipeBarrier<PIPE_ALL>();
    }
}
