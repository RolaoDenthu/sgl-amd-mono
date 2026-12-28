# SPDX-License-Identifier: Apache-2.0
"""The static verify graph's accept without the accept-site TP broadcast, a site SGLang's
``init`` and ``rng`` presets leave off too. An explicit ``SGLANG_SPEC_TP_SYNC`` or
``SGLANG_AMD_MONO_DSV41_ACCEPT=0`` keeps SGLang's.

Inside a captured graph the accept's argmax over the whole vocabulary runs as SGLang's
split-row Triton argmax at any row count (``SGLANG_AMD_MONO_DSV41_ARGMAX=0``: SGLang's
choice), and the block accept's lengths, tokens and their copies into the static buffers are
one launch (``SGLANG_AMD_MONO_DSV41_BLOCK_ACCEPT=0``: SGLang's)."""

from __future__ import annotations

import os
import sys

import torch
import triton
import triton.language as tl

from sgl_amd_mono.deepseek_v41.glue import chose, flag, route

ENV = "SGLANG_AMD_MONO_DSV41_ACCEPT"
ENV_ARGMAX = "SGLANG_AMD_MONO_DSV41_ARGMAX"
ENV_BLOCK = "SGLANG_AMD_MONO_DSV41_BLOCK_ACCEPT"
VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
SPEC_UTILS = "sglang.srt.speculative.spec_utils"
ACCEPT_OPS = "sglang.kernels.ops.speculative.dspark.dspark_accept"
ROW_ARGMAX = "sglang.kernels.ops.speculative.row_argmax"
# the split-row argmax from this vocabulary width: below it SGLang's choice stands
ARGMAX_MIN_VOCAB = 1 << 16
# the block accept's one program: a step's (request, slot) cells at most
BLOCK_CELLS = 512

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/speculative/dspark_components/dspark_verify.py": (
        "DsparkVerifyEpilogue",
        "__init__(tp_sync)",
        "TargetVerifyExecutor",
        "begin_simulated_step",
        "_simulate_acc_len",
        "_simulated_num_correct_drafts",
        "gamma",
        "target_worker",
        "SIMULATE_ACC_METHOD",
        "sample_simulated_acc_len",
        "build_block_accept",
        "build_block_accept(correct_len)",
        "build_block_accept(bonus)",
        "build_block_accept(cap_trim_lens)",
        "build_block_accept(prefix_lens)",
        "build_block_accept(draft_tokens)",
        "build_block_accept(gamma)",
        "build_block_accept(verify_num_draft_tokens)",
        "build_block_accept(tp_sync)",
        "build_block_accept(sync_site)",
        "build_block_accept(simulated_num_correct_drafts)",
        "build_block_accept(target_logits)",
        "build_block_accept(simulate_bonus_sampling_info)",
        "build_block_accept(out)",
        "build_block_accept(block_accept_lens_out)",
    ),
    "kernels/ops/speculative/dspark/dspark_accept.py": ("sampling_argmax",),
    "kernels/ops/speculative/row_argmax.py": (
        "_medium_row_argmax",
        "_medium_row_argmax(ignore_nan)",
    ),
    "srt/sampling/verify_accept.py": (
        "BlockAccept",
        "num_correct_drafts",
        "bonus_tokens",
        "cap_trim_lens",
        "accept_lens",
        "new_seq_lens",
        "tokens",
    ),
    "srt/speculative/spec_tp_sync.py": (
        "SpecTpSyncSite",
        "DSPARK_ACCEPT_GRAPH",
        "enabled",
    ),
    "srt/managers/tp_worker.py": ("random_seed",),
    "srt/environ.py": ("SGLANG_SPEC_TP_SYNC",),
}

_GEN: list = []


class _WithoutAcceptSite:
    """A SpecTpSync without the accept-site broadcast."""

    def __init__(self, sync, site):
        self._sync, self._site = sync, site

    def enabled(self, site) -> bool:
        return site != self._site and self._sync.enabled(site)

    def sync(self, site, values):
        return values if site == self._site else self._sync.sync(site, values)

    def __getattr__(self, name):
        return getattr(self._sync, name)


def _epilogue_init(orig, self, *args, **kwargs):
    sync = kwargs.get("tp_sync")
    if not args and sync is not None:
        site = sys.modules[VERIFY].SpecTpSyncSite.DSPARK_ACCEPT_GRAPH
        kwargs["tp_sync"] = _WithoutAcceptSite(sync, site)
    return orig(self, *args, **kwargs)


def _begin_simulated_step(orig, self):
    """The simulated length from one seeded stream, alike on every rank: with the
    broadcast off, nothing else makes the ranks agree."""
    # sglang#54528 renamed _simulated_correct_len; this route runs only on the older
    # SGLang without simulated_acc_len_generator, which has the old name
    correct = getattr(self, "_simulated_num_correct_drafts", None)
    if correct is None:
        correct = getattr(self, "_simulated_correct_len", None)
    if correct is None:
        return orig(self)
    if not _GEN:
        seed = int(self.target_worker.random_seed)
        _GEN.append(torch.Generator(device="cpu").manual_seed(seed))
    verify = sys.modules[VERIFY]
    n = verify.sample_simulated_acc_len(
        self._simulate_acc_len,
        verify.SIMULATE_ACC_METHOD,
        self.gamma + 1,
        generator=_GEN[0],
    )
    correct.fill_(n - 1)


def _argmax_why(logits) -> str | None:
    """Why a row argmax stays SGLang's (None: the split-row launch)."""
    if not (
        logits.is_cuda
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
    ):
        return "not [rows, vocab] f32 rows"
    if logits.shape[1] < ARGMAX_MIN_VOCAB:
        return f"a {logits.shape[1]}-wide vocabulary"
    if not torch.cuda.is_current_stream_capturing():
        return "outside a captured graph"
    return None


def _argmax(orig, logits):
    """``sampling.argmax`` in SGLang's split-row launches, which give ``torch.argmax``'s index
    (the first of a tie, the first NaN): the argmax SGLang takes on ROCm."""
    why = _argmax_why(logits)
    if chose("argmax", why is None, why):
        import importlib

        row_argmax = importlib.import_module(ROW_ARGMAX)
        return row_argmax._medium_row_argmax(logits, ignore_nan=False)
    return orig(logits)


@triton.jit
def _block_accept_kernel(
    CL, BONUS, TRIM, PREFIX, DRAFT, SIM, PRED,
    O_CL, O_BONUS, O_TRIM, O_ACC, O_SEQ, O_TOK, O_BLK,
    bs, gamma, T,
    HAS_SIM: tl.constexpr,
    HAS_PRED: tl.constexpr,
    HAS_BLK: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """SGLang's FinalizeAcceptLens and BuildOutTokens and the copies into the static
    buffers: every load before any store, so a buffer that is also an input reads as
    SGLang's sequence does. ``HAS_SIM``: every request's length is ``SIM``'s one value;
    ``HAS_PRED``: with it, a request's bonus is its row ``length``'s argmax of the step's
    ``PRED`` [bs, T]."""
    offs = tl.arange(0, BLOCK)
    m = offs < bs
    mt = offs < bs * T
    b = offs // T
    k = offs % T
    if HAS_SIM:
        zero = offs * 0
        cl = tl.load(SIM + zero).to(CL.dtype.element_ty)
        clb = cl.to(tl.int32)
    else:
        cl = tl.load(CL + offs, mask=m, other=0)
        clb = tl.load(CL + b, mask=mt, other=0).to(tl.int32)
    if HAS_PRED:
        bonus = tl.load(PRED + offs * T + cl.to(tl.int32), mask=m, other=0)
        bonus_b = tl.load(PRED + b * T + clb, mask=mt, other=0).to(tl.int64)
    else:
        bonus = tl.load(BONUS + offs, mask=m, other=0)
        bonus_b = tl.load(BONUS + b, mask=mt, other=0).to(tl.int64)
    trim = tl.load(TRIM + offs, mask=m, other=0).to(tl.int32)
    prefix = tl.load(PREFIX + offs, mask=m, other=0)
    commit = cl.to(tl.int32) + 1
    draft = tl.load(DRAFT + b * gamma + k, mask=mt & (k < gamma), other=0).to(tl.int64)
    # a rejected draft never reaches a token gather
    tok = tl.where(k == clb, bonus_b, tl.where(k < clb, draft, 0))
    tl.store(O_CL + offs, cl.to(O_CL.dtype.element_ty), mask=m)
    tl.store(O_BONUS + offs, bonus.to(O_BONUS.dtype.element_ty), mask=m)
    tl.store(O_TRIM + offs, trim.to(O_TRIM.dtype.element_ty), mask=m)
    tl.store(O_ACC + offs, commit.to(O_ACC.dtype.element_ty), mask=m)
    tl.store(
        O_SEQ + offs,
        (prefix + commit.to(PREFIX.dtype.element_ty)).to(O_SEQ.dtype.element_ty),
        mask=m,
    )
    if HAS_BLK:
        tl.store(O_BLK + offs, (commit + trim).to(O_BLK.dtype.element_ty), mask=m)
    tl.store(O_TOK + offs, tok, mask=mt)


def _rows_ok(t, bs: int) -> bool:
    return t.is_cuda and tuple(t.shape) == (bs,) and t.is_contiguous()


def _block_why(args, kw) -> str | None:
    """Why a block accept stays SGLang's (None: the one launch)."""
    if args:
        return "positional arguments"
    out = kw.get("out")
    if out is None:
        return "no static buffers"
    if kw.get("simulate_bonus_sampling_info") is not None:
        return "a sampled simulated bonus"
    if kw["tp_sync"].enabled(kw["sync_site"]):
        return "the accept-site broadcast"
    bs, t = kw["correct_len"].shape[0], kw["verify_num_draft_tokens"]
    blk = kw.get("block_accept_lens_out")
    rows = [kw[n] for n in ("correct_len", "bonus", "cap_trim_lens", "prefix_lens")]
    rows += [out.num_correct_drafts, out.bonus_tokens, out.cap_trim_lens]
    rows += [out.accept_lens, out.new_seq_lens] + ([] if blk is None else [blk])
    draft, tokens = kw["draft_tokens"], out.tokens
    if not (
        all(_rows_ok(r, bs) for r in rows)
        and draft.is_cuda
        and tuple(draft.shape) == (bs, kw["gamma"])
        and draft.is_contiguous()
        and tuple(tokens.shape) == (bs, t)
        and tokens.dtype == torch.int64
        and tokens.is_contiguous()
    ):
        return "the accept's rows are not [bs] / [bs, width] contiguous"
    if bs * t > BLOCK_CELLS:
        return f"{bs * t} cells"
    simulated, logits = kw.get("simulated_num_correct_drafts"), kw.get("target_logits")
    if simulated is not None and not (simulated.is_cuda and simulated.numel() == 1):
        return "the simulated length is not one value"
    if simulated is not None and logits is not None and logits.shape[0] != bs * t:
        return "the step's logits are not a row a (request, slot)"
    return None


def _block_accept(orig, *args, **kw):
    """``build_block_accept`` into its static buffers in one launch, a simulated length and
    its bonus (the simulated row's argmax, by ``_argmax``) inside it."""
    why = _block_why(args, kw)
    if not chose("block_accept", why is None, why):
        return orig(*args, **kw)
    correct_len, bonus, out = kw["correct_len"], kw["bonus"], kw["out"]
    bs, t = correct_len.shape[0], kw["verify_num_draft_tokens"]
    # a simulated length: the accept runs as served, only its length is replaced, and the
    # bonus is the simulated row's argmax. The launch reads both: the one length, and the
    # step's row argmaxes (every row's, without a copy of the simulated rows)
    simulated, logits = kw.get("simulated_num_correct_drafts"), kw.get("target_logits")
    predict = None
    if simulated is not None and logits is not None:
        predict = _argmax(lambda x: x.argmax(dim=-1), logits)
    blk = kw.get("block_accept_lens_out")
    _block_accept_kernel[(1,)](
        correct_len, bonus, kw["cap_trim_lens"], kw["prefix_lens"], kw["draft_tokens"],
        correct_len if simulated is None else simulated,
        bonus if predict is None else predict,
        out.num_correct_drafts, out.bonus_tokens, out.cap_trim_lens, out.accept_lens,
        out.new_seq_lens, out.tokens, out.accept_lens if blk is None else blk,
        bs, kw["gamma"], t,
        HAS_SIM=simulated is not None,
        HAS_PRED=predict is not None,
        HAS_BLK=blk is not None,
        BLOCK=BLOCK_CELLS,
    )  # fmt: skip
    return out


def install() -> None:
    import importlib

    if flag(ENV_ARGMAX):
        route(importlib.import_module(ACCEPT_OPS), "sampling_argmax", _argmax)
    if flag(ENV_BLOCK):
        route(importlib.import_module(VERIFY), "build_block_accept", _block_accept)
    if not flag(ENV) or "SGLANG_SPEC_TP_SYNC" in os.environ:
        return

    verify = importlib.import_module(VERIFY)
    route(verify.DsparkVerifyEpilogue, "__init__", _epilogue_init)
    # SGLang with this generator draws the length and DSpark's bonus seed alike on every
    # rank; replacing its step would leave the bonus seed unset
    spec_utils = importlib.import_module(SPEC_UTILS)
    if not hasattr(spec_utils, "simulated_acc_len_generator"):
        route(
            verify.TargetVerifyExecutor, "begin_simulated_step", _begin_simulated_step
        )
