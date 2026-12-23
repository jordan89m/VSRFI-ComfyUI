# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# softmax-splatting: https://github.com/sniklaus/softmax-splatting
# --------------------------------------------------------
#
# ROCm port: the original implementation compiled a CUDA kernel at runtime
# through CuPy (cupy.RawModule), which does not work on AMD GPUs. This
# version implements the same forward-splatting math with plain PyTorch
# ops (index_add), so it runs on ROCm, CUDA, and CPU alike with no CuPy
# dependency. Gradients flow through autograd instead of hand-written
# backward kernels, and match the original kernel's gradients (bilinear
# weights, out-of-bounds and non-finite flow contributions dropped).

import torch


def _splat(tenIn, tenFlow):
    """Forward-splat tenIn (N, C, H, W) by tenFlow (N, 2, H, W).

    Each input pixel is distributed over the four output pixels surrounding
    its flow-displaced position with bilinear weights, exactly as the
    original CUDA kernel did.
    """
    intN, intC, intH, intW = tenIn.shape
    assert tenFlow.shape == (intN, 2, intH, intW)

    # The original kernel ran in float32 under autocast; keep that
    # precision for half/bfloat16 inputs. float64 is preserved so
    # gradcheck and CPU double-precision use still work.
    objDtype = (
        torch.float32
        if tenIn.dtype in (torch.float16, torch.bfloat16)
        else tenIn.dtype
    )
    tenIn = tenIn.to(objDtype)
    tenFlow = tenFlow.to(objDtype)

    tenGridY, tenGridX = torch.meshgrid(
        torch.arange(intH, device=tenIn.device, dtype=objDtype),
        torch.arange(intW, device=tenIn.device, dtype=objDtype),
        indexing="ij",
    )
    tenX = tenGridX.unsqueeze(0) + tenFlow[:, 0]
    tenY = tenGridY.unsqueeze(0) + tenFlow[:, 1]

    # Non-finite flow contributes nothing (the CUDA kernel returned early).
    tenFinite = torch.isfinite(tenX) & torch.isfinite(tenY)
    tenX = torch.where(tenFinite, tenX, torch.zeros_like(tenX))
    tenY = torch.where(tenFinite, tenY, torch.zeros_like(tenY))

    tenX0 = torch.floor(tenX)
    tenY0 = torch.floor(tenY)
    tenDx = tenX - tenX0
    tenDy = tenY - tenY0

    # index_add uses one index list per call, so splat per batch item
    # (N is 1 in ComfyUI inference).
    lstOut = []
    for intBatch in range(intN):
        tenOut = tenIn.new_zeros(intC, intH * intW)

        # (x offset, y offset, bilinear weight) for NW, NE, SW, SE corners.
        for intOffX, intOffY, tenWeight in (
            (0, 0, (1.0 - tenDx) * (1.0 - tenDy)),
            (1, 0, tenDx * (1.0 - tenDy)),
            (0, 1, (1.0 - tenDx) * tenDy),
            (1, 1, tenDx * tenDy),
        ):
            tenCornerX = tenX0[intBatch] + intOffX
            tenCornerY = tenY0[intBatch] + intOffY
            tenValid = (
                tenFinite[intBatch]
                & (tenCornerX >= 0)
                & (tenCornerX < intW)
                & (tenCornerY >= 0)
                & (tenCornerY < intH)
            )
            # Zero the weight of dropped corners so they contribute
            # neither value nor gradient; clamp their index to a
            # valid slot.
            tenWeight = tenWeight[intBatch] * tenValid.to(objDtype)
            tenIndex = (
                tenCornerY.clamp(0, intH - 1).to(torch.int64) * intW
                + tenCornerX.clamp(0, intW - 1).to(torch.int64)
            )
            tenOut = tenOut.index_add(
                1,
                tenIndex.reshape(-1),
                (tenIn[intBatch] * tenWeight.unsqueeze(0)).reshape(intC, -1),
            )

        lstOut.append(tenOut.view(intC, intH, intW))

    return torch.stack(lstOut, 0)


@torch.compiler.disable()
def softsplat(tenIn, tenFlow, tenMetric, strMode, return_norm=False):
    assert strMode.split("-")[0] in ["sum", "avg", "linear", "softmax"]

    if strMode == "sum":
        assert tenMetric is None
    if strMode == "avg":
        assert tenMetric is None
    if strMode.split("-")[0] == "linear":
        assert tenMetric is not None
    if strMode.split("-")[0] == "softmax":
        assert tenMetric is not None

    if strMode == "avg":
        tenIn = torch.cat(
            [
                tenIn,
                tenIn.new_ones([tenIn.shape[0], 1, tenIn.shape[2], tenIn.shape[3]]),
            ],
            1,
        )

    elif strMode.split("-")[0] == "linear":
        tenIn = torch.cat([tenIn * tenMetric, tenMetric], 1)

    elif strMode.split("-")[0] == "softmax":
        tenIn = torch.cat([tenIn * tenMetric.exp(), tenMetric.exp()], 1)

    # end
    if torch.isnan(tenIn).any():
        print("NaN values detected during training in tenIn. Exiting.")
        assert False

    tenOut = _splat(tenIn, tenFlow)

    if torch.isnan(tenOut).any():
        print("NaN values detected during training in tenOut_1. Exiting.")
        assert False

    if strMode.split("-")[0] in ["avg", "linear", "softmax"]:
        tenNormalize = tenOut[:, -1:, :, :]

        if len(strMode.split("-")) == 1:
            tenNormalize = tenNormalize + 0.0000001

        elif strMode.split("-")[1] == "addeps":
            tenNormalize = tenNormalize + 0.0000001

        elif strMode.split("-")[1] == "zeroeps":
            tenNormalize[tenNormalize == 0.0] = 1.0

        elif strMode.split("-")[1] == "clipeps":
            tenNormalize = tenNormalize.clip(0.0000001, None)

        # end

        if return_norm:
            return tenOut[:, :-1, :, :], tenNormalize

        tenOut = tenOut[:, :-1, :, :] / tenNormalize

    if torch.isnan(tenOut).any():
        print("NaN values detected during training in tenOut_2. Exiting.")
        assert False

    # end

    return tenOut
