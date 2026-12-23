# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense GDP prefill state I/O for strided cache pages."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@triton.jit
def _copy_prefill_state_kernel(
    cache,
    state,
    slots,
    has_initial_state,
    cache_stride,
    state_stride,
    slot_stride,
    initial_stride,
    num_slots,
    NULL_SLOT: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    GATHER: tl.constexpr,
    PDL: tl.constexpr,
):
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    valid = (slot > NULL_SLOT) & (slot < num_slots)
    cache_ptr = cache + slot * cache_stride + col
    state_ptr = state + row * state_stride + col
    if GATHER:
        has_state = tl.load(has_initial_state + row * initial_stride)
        values = tl.load(cache_ptr, mask=(col < ROW) & valid & has_state, other=0)
        tl.store(state_ptr, values, mask=col < ROW)
    else:
        mask = (col < ROW) & valid
        values = tl.load(state_ptr, mask=mask)
        tl.store(cache_ptr, values, mask=mask)


def copy_prefill_state(
    cache: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    *,
    has_initial_state: torch.Tensor | None = None,
    pdl: bool,
) -> None:
    """Gather and cast input rows, or cast and scatter the final states."""
    gather = has_initial_state is not None
    row_size = state.shape[1:].numel()
    # Small copies need more CTAs to fill the GPU. Larger copies get more
    # bandwidth from fewer, larger CTAs.
    elements = state.numel()
    num_warps = 4
    if elements < 768 * 1024:
        block_size = 512
    elif elements < 2 * 1024**2:
        block_size = 1024
    else:
        block_size = 2048
        if elements < 8 * 1024**2:
            num_warps = 8
    block_size = min(block_size, triton.next_power_of_2(row_size))
    _copy_prefill_state_kernel[(triton.cdiv(row_size, block_size), slots.numel())](
        cache,
        state,
        slots,
        has_initial_state,
        cache.stride(0),
        state.stride(0),
        slots.stride(0),
        has_initial_state.stride(0) if has_initial_state is not None else 0,
        cache.size(0),
        NULL_SLOT=NULL_BLOCK_ID,
        ROW=row_size,
        BLOCK=block_size,
        GATHER=gather,
        PDL=pdl,
        num_warps=num_warps,
        launch_pdl=pdl,
    )
