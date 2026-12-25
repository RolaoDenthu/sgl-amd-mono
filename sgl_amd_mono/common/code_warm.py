# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.: atom/mono/device/code_warm.py
"""Read a kernel's own code into its XCD's L2 at entry.

A launch's code meets its I-cache misses in an L2 that a layer of weights has streamed
through since the kernel last ran, so they go to HBM one after another as the stages are
reached. One wave of a CTA an XCD with nothing to do at entry reads the text ahead instead."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import rsrc, uniform
from sgl_amd_mono.common.plan import BLOCKS, WAVES

L2_LINE = 128  # ``warm_code`` reads a dword of each
# the pc and ``_etext - pc`` (lld's end of the code object's text) in one asm; ``_etext``
# hidden so it binds at the link
_CODE_TAIL_ASM = ".hidden _etext\ns_getpc_b64 $0\ns_mov_b32 $1, _etext@rel32@lo+4"
SPAN = 320 * 1024  # the bytes read at most, clamped at the text's end
CTA0 = BLOCKS - 8  # the last 8 CTAs: one an XCD
WAVE = WAVES - 1


def code_tail():
    """(pc, the bytes from the pc to the end of the code object's text)."""
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64, T.i32]),
        [],
        _CODE_TAIL_ASM,
        "=s,=s",
        has_side_effects=True,
    )
    return (
        fx.Int64(llvm.extractvalue(T.i64, pair, [0])),
        fx.Int32(llvm.extractvalue(T.i32, pair, [1])),
    )


def warm_code(lane, span=SPAN):
    """The kernel's code from here on, ``span`` bytes at most, into this XCD's L2: a dword of
    each L2 line, through a buffer whose records end at the text, so a lane past it loads
    nothing. The wave waits for the loads."""
    pc, tail = code_tail()
    base = pc & fx.Int64(-L2_LINE)
    low = fx.Vector.from_elements([pc], fx.Int64).bitcast(fx.Int32)[0]
    r = rsrc(base, fx.Int64(tail + (low & (L2_LINE - 1))))
    words = L2_LINE // 4
    acc = None
    for k in range_constexpr(-(-span // (64 * L2_LINE))):
        v = fx.Int32(
            bo.buffer_load(r, lane * words + k * 64 * words, vec_width=1, dtype=T.i32)
        )
        acc = v if acc is None else acc | v
    llvm.inline_asm(
        None, [acc.ir_value()], "; code warm $0", "v", has_side_effects=True
    )


@flyc.jit
def warm_launch_code(tid, bid):
    """``warm_code`` on wave ``WAVE`` of each of the last 8 CTAs."""
    if (bid >= CTA0) & (uniform(tid // 64) == WAVE):
        warm_code(tid % 64)
