"""Flat-pool, layer-adaptive, on-demand native-GQA paged attention backend (v21)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module

import torch
import triton
import triton.language as tl

PAGE = 16
PAGES_PER_SPLIT = 4
SPLIT = PAGE * PAGES_PER_SPLIT


class PoolExhaustedError(RuntimeError):
    """Raised cleanly when on-demand page allocation cannot satisfy a decode step."""


@triton.jit
def _paged_gqa_splitk_stage1(
    Q, K, V, K_NEW, V_NEW, TABLE, LENS, SLOTS, M, Z, A,
    H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
    STRIDE: tl.constexpr, G: tl.constexpr, SCALE: tl.constexpr,
    FP32: tl.constexpr, PAGE_SIZE: tl.constexpr, SPLIT_PAGES: tl.constexpr, APPEND: tl.constexpr,
):
    b, hk, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(SLOTS + b)
    length = tl.load(LENS + row)
    first = split * SPLIT_PAGES
    if first * PAGE_SIZE < length:
        head = tl.arange(0, 16)
        p = tl.arange(0, PAGE_SIZE)
        d = tl.arange(0, D)
        q = tl.load(Q + ((b * H + hk * G + head[:, None]) * D + d[None, :]),
                    head[:, None] < G, other=0)
        m = tl.full((16,), -float("inf"), tl.float32)
        z = tl.full((16,), 0., tl.float32)
        a = tl.full((16, D), 0., tl.float32)
        for pi in range(SPLIT_PAGES):
            page = first + pi
            if page * PAGE_SIZE < length:
                block = tl.load(TABLE + row * T + page)
                index = ((block * HK + hk) * PAGE_SIZE + p[:, None]) * D + d[None, :]
                pos = page * PAGE_SIZE + p
                valid = pos < length
                if APPEND:
                    previously_written = pos < length - 1
                else:
                    previously_written = valid
                k = tl.load(K + index, previously_written[:, None], other=0)
                v = tl.load(V + index, previously_written[:, None], other=0)
                if APPEND:
                    if page == (length - 1) // PAGE_SIZE:
                        offset = (length - 1) % PAGE_SIZE
                        k_new = tl.load(K_NEW + (b * HK + hk) * D + d)
                        v_new = tl.load(V_NEW + (b * HK + hk) * D + d)
                        dst = ((block * HK + hk) * PAGE_SIZE + offset) * D + d
                        tl.store(K + dst, k_new)
                        tl.store(V + dst, v_new)
                        k = tl.where((p == offset)[:, None], k_new[None, :], k)
                        v = tl.where((p == offset)[:, None], v_new[None, :], v)
                if FP32:
                    score = tl.dot(q, tl.trans(k), input_precision="tf32x3") * SCALE
                else:
                    score = tl.dot(q, tl.trans(k)) * SCALE
                score = tl.where(valid[None, :], score, -float("inf"))
                new = tl.maximum(m, tl.max(score, 1))
                prev = tl.exp(m - new)
                w = tl.exp(score - new[:, None])
                z = z * prev + tl.sum(w, 1)
                if FP32:
                    a = tl.dot(w, v, a * prev[:, None], input_precision="tf32x3")
                else:
                    w_hi = w.to(v.dtype)
                    w_lo = (w - w_hi.to(tl.float32)).to(v.dtype)
                    a = tl.dot(w_hi, v, a * prev[:, None])
                    a = tl.dot(w_lo, v, a)
                m = new
        ix = (b * H + hk * G + head) * STRIDE + split
        tl.store(M + ix, m, head < G)
        tl.store(Z + ix, z, head < G)
        tl.store(A + ix[:, None] * D + d[None, :], a, head[:, None] < G)


@triton.jit
def _paged_gqa_splitk_stage2(
    M, Z, A, OUT, LENS, SLOTS,
    H: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr, SPLIT_SIZE: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    row = tl.load(SLOTS + b)
    n = tl.cdiv(tl.load(LENS + row), SPLIT_SIZE)
    d = tl.arange(0, D)
    m = -float("inf")
    z = 0.
    a = tl.full((D,), 0., tl.float32)
    for start in range(tl.cdiv(n, TILE)):
        s = start * TILE + tl.arange(0, TILE)
        ix = (b * H + h) * STRIDE + s
        ms = tl.load(M + ix, s < n, other=-float("inf"))
        zs = tl.load(Z + ix, s < n, other=0.)
        vs = tl.load(A + ix[:, None] * D + d[None, :], s[:, None] < n, other=0.)
        new = tl.maximum(m, tl.max(ms, 0))
        w = tl.exp(ms - new)
        prev = tl.exp(m - new)
        z = z * prev + tl.sum(zs * w, 0)
        a = a * prev + tl.sum(vs * w[:, None], 0)
        m = new
    tl.store(OUT + (b * H + h) * D + d, a / z)


@triton.jit
def _advance_step_meta(SLOTS, POS, NEXT_POS, B: tl.constexpr, R: tl.constexpr):
    b = tl.arange(0, R)
    r = tl.load(SLOTS + b, b < B, other=0)
    pos = tl.load(NEXT_POS + r, b < B, other=0)
    tl.store(POS + b, pos, b < B)
    tl.store(NEXT_POS + r, pos + 1, b < B)


@triton.jit
def _advance_layer_lens(SLOTS, LENS, B: tl.constexpr, R: tl.constexpr):
    b = tl.arange(0, R)
    r = tl.load(SLOTS + b, b < B, other=0)
    length = tl.load(LENS + r, b < B, other=0)
    tl.store(LENS + r, length + 1, b < B)


class DecodeWorkspace:
    def __init__(self, batch, heads, dim, splits, *, device, dtype):
        self.m = torch.empty((batch, heads, splits), device=device, dtype=torch.float32)
        self.z = torch.empty_like(self.m)
        self.a = torch.empty((batch, heads, splits, dim), device=device, dtype=torch.float32)
        self.out = torch.empty((batch, heads, dim), device=device, dtype=dtype)


def paged_gqa_decode_attn(q, k, v, table, lengths, scale, *, max_length,
                          slots=None, workspace=None, append=None):
    b, h, d = q.shape
    hk, page, kd = k.shape[1:]
    if (d not in (64, 128) or kd != d or h % hk or h // hk > 16 or page != PAGE
            or q.dtype not in (torch.bfloat16, torch.float32)
            or q.dtype != k.dtype or k.dtype != v.dtype):
        raise ValueError("unsupported paged GQA geometry")
    if not 0 < max_length <= min(k.shape[0], table.shape[1]) * PAGE:
        raise ValueError("invalid maximum context length")
    n = triton.cdiv(max_length, SPLIT)
    if slots is None:
        slots = torch.arange(b, device=q.device, dtype=torch.int32)
    if workspace is None:
        workspace = DecodeWorkspace(b, h, d, n, device=q.device, dtype=q.dtype)
    m, z, a, out = workspace.m, workspace.z, workspace.a, workspace.out[:b]
    stride = m.shape[-1]
    if n > stride or b > m.shape[0]:
        raise ValueError("decode workspace too small")
    kn, vn = (x.contiguous() for x in append) if append is not None else (k, v)
    _paged_gqa_splitk_stage1[(b, hk, n)](
        q.contiguous(), k, v, kn, vn, table, lengths, slots, m, z, a,
        h, hk, d, table.stride(0), stride, h // hk, scale, q.dtype == torch.float32, PAGE, PAGES_PER_SPLIT,
        append is not None, num_warps=4)
    _paged_gqa_splitk_stage2[(b, h)](
        m, z, a, out, lengths, slots, h, d, stride, 16, SPLIT, num_warps=4)
    return out


@dataclass
class Resident:
    layer_blocks: list[list[int]]
    layer_lengths: list[int]
    layer_capacities: list[int]
    next_position: int
    row: int
    on_demand: bool


class PhysicalPagedKVPoolV21:
    """Flat-pool paged KV backend supporting uniform and layer-adaptive widths + on-demand paging."""

    def __init__(self, model, total_blocks: int, *, max_batch: int = 32, max_pages_per_layer: int = 2112):
        c, p = model.config, next(model.parameters())
        self.device = p.device
        self.num_layers = c.num_hidden_layers
        self.num_blocks = int(total_blocks)
        self.max_batch = int(max_batch)
        self.max_pages_per_layer = int(max_pages_per_layer)
        hk = c.num_key_value_heads
        d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        # Single flat pool across all layers: identical total bytes to (L, B_per_layer, hk, PAGE, d).
        shape = (self.num_blocks, hk, PAGE, d)
        self.k_pool = torch.empty(shape, dtype=p.dtype, device=p.device)
        self.v_pool = torch.empty_like(self.k_pool)
        self.free = list(reversed(range(self.num_blocks)))
        self.free_rows = list(reversed(range(max_batch)))
        self.residents: dict[int, Resident] = {}
        self.block_tables_gpu = torch.empty(
            (self.num_layers, max_batch, self.max_pages_per_layer), device=p.device, dtype=torch.int32,
        )
        self.seq_lens_gpu = torch.empty((self.num_layers, max_batch), device=p.device, dtype=torch.int32)
        self.next_pos_gpu = torch.empty(max_batch, device=p.device, dtype=torch.long)
        self.pos_ids_gpu = torch.empty((max_batch, 1), device=p.device, dtype=torch.long)
        self.input_ids_gpu = torch.empty_like(self.pos_ids_gpu)
        self._host_inputs = torch.empty(max_batch, dtype=torch.long, pin_memory=True)
        self._host_upload = torch.cuda.Event()
        self._uploaded = False
        self.slots = torch.empty(max_batch, device=p.device, dtype=torch.int32)
        self.workspace = DecodeWorkspace(
            max_batch, c.num_attention_heads, d,
            triton.cdiv(self.max_pages_per_layer, PAGES_PER_SPLIT),
            device=p.device, dtype=p.dtype,
        )
        self._selected = ()
        self._model = None
        self._active = False
        self._max_lengths: list[int] = [0] * self.num_layers
        self.audit_writes = False
        self._audit = None

    @property
    def payload_bytes(self) -> int:
        return 2 * self.k_pool.numel() * self.k_pool.element_size()

    @property
    def unit_block_bytes(self) -> int:
        return self.payload_bytes // self.num_blocks

    @staticmethod
    def blocks_needed(length: int) -> int:
        return (length + PAGE - 1) // PAGE

    def active_blocks(self) -> int:
        return sum(self.blocks_needed(l) for s in self.residents.values() for l in s.layer_lengths)

    def reserved_blocks(self) -> int:
        return self.num_blocks - len(self.free)

    def commit(self, rid: int, cache, next_position: int, layer_capacities: list[int] | int, *, on_demand: bool = False):
        if len(cache.layers) != self.num_layers:
            raise ValueError("incomplete cache")
        if isinstance(layer_capacities, int):
            caps = [layer_capacities] * self.num_layers
        else:
            caps = list(layer_capacities)
            if len(caps) != self.num_layers:
                raise ValueError("layer_capacities length mismatch")
        lengths = [int(layer.keys.shape[2]) for layer in cache.layers]
        if rid in self.residents or not self.free_rows:
            raise ValueError("invalid paged admission")
        for l, (length, cap) in enumerate(zip(lengths, caps)):
            if not 0 < length <= cap or next_position < length:
                raise ValueError(f"invalid length/capacity at layer {l}: {length}/{cap}")
        alloc_pages = [
            self.blocks_needed(length + 1 if on_demand and length < cap else cap)
            for length, cap in zip(lengths, caps)
        ]
        total_need = sum(alloc_pages)
        if total_need > len(self.free):
            raise PoolExhaustedError(f"need {total_need} blocks, only {len(self.free)} free")
        if max(alloc_pages) > self.max_pages_per_layer:
            raise ValueError("layer pages exceed max_pages_per_layer")

        row = self.free_rows.pop()
        layer_blocks: list[list[int]] = []
        allocated_all: list[int] = []
        try:
            for i, (layer, length, n_blk) in enumerate(zip(cache.layers, lengths, alloc_pages)):
                ids = self.free[-n_blk:]
                del self.free[-n_blk:]
                allocated_all.extend(ids)
                layer_blocks.append(list(ids))
                full, tail = divmod(length, PAGE)
                gpu_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
                for pool, tensor in ((self.k_pool, layer.keys), (self.v_pool, layer.values)):
                    if tensor.shape != (1, pool.shape[1], length, pool.shape[3]):
                        raise ValueError("cursor shape disagrees with page geometry")
                    if full:
                        chunk = tensor[0, :, :full * PAGE].unflatten(1, (full, PAGE))
                        pool.index_copy_(0, gpu_ids[:full], chunk.transpose(0, 1))
                    if tail:
                        pool[ids[full], :, :tail].copy_(tensor[0, :, full * PAGE:length])
                self.block_tables_gpu[i, row, :n_blk].copy_(gpu_ids)
                self.seq_lens_gpu[i, row].fill_(length)
            self.next_pos_gpu[row].fill_(next_position)
        except BaseException:
            self.free.extend(allocated_all)
            self.free_rows.append(row)
            raise

        self.residents[rid] = Resident(layer_blocks, lengths, caps, next_position, row, on_demand)
        self._selected = ()

    def release(self, rid: int):
        state = self.residents.pop(rid)
        for blks in state.layer_blocks:
            self.free.extend(blks)
        self.free_rows.append(state.row)
        self._selected = ()

    def _grow_on_demand(self, states: list[Resident]):
        """Allocate new pages for any (resident, layer) about to cross a page boundary."""
        to_alloc: list[tuple[Resident, int]] = []
        for s in states:
            for l in range(self.num_layers):
                if s.layer_lengths[l] >= len(s.layer_blocks[l]) * PAGE:
                    if not s.on_demand:
                        raise ValueError("static allocation exceeded")
                    if len(s.layer_blocks[l]) >= self.max_pages_per_layer:
                        raise ValueError("exceeded max_pages_per_layer")
                    to_alloc.append((s, l))
        if not to_alloc:
            return
        if len(to_alloc) > len(self.free):
            raise PoolExhaustedError(f"on-demand decode needs {len(to_alloc)} blocks, free={len(self.free)}")
        for s, l in to_alloc:
            blk = self.free.pop()
            page_idx = len(s.layer_blocks[l])
            s.layer_blocks[l].append(blk)
            self.block_tables_gpu[l, s.row, page_idx].fill_(blk)

    def decode(self, model, rids: list[int], tokens):
        if self._model is not model or self._active:
            raise RuntimeError("decode requires a single active attention installation")
        b = len(rids)
        if not b or len(tokens) != b or len(set(rids)) != b:
            raise ValueError("invalid batch")
        states = [self.residents[rid] for rid in rids]
        for s in states:
            for l in range(self.num_layers):
                if s.layer_lengths[l] >= s.layer_capacities[l]:
                    raise ValueError("decode exceeds capacity reserved at admission")
        self._grow_on_demand(states)

        ordered = tuple(rids)
        if ordered != self._selected:
            self.slots[:b].copy_(torch.tensor([s.row for s in states], dtype=torch.int32))
            self._selected = ordered

        if isinstance(tokens, torch.Tensor):
            if tokens.device != self.device or tokens.dtype != torch.long:
                raise ValueError("tensor tokens must be int64 on the pool device")
            self.input_ids_gpu[:b, 0].copy_(tokens.reshape(b))
        else:
            if self._uploaded and not self._host_upload.query():
                raise RuntimeError("host token buffer still in use; pass device tokens")
            for i, token in enumerate(tokens):
                self._host_inputs[i] = token
            self.input_ids_gpu[:b, 0].copy_(self._host_inputs[:b], non_blocking=True)
            self._host_upload.record()
            self._uploaded = True

        _advance_step_meta[(1,)](
            self.slots, self.pos_ids_gpu, self.next_pos_gpu, b, triton.next_power_of_2(b),
        )
        self._max_lengths = [max(s.layer_lengths[l] for s in states) + 1 for l in range(self.num_layers)]
        if self.audit_writes:
            self._audit = tuple(
                tuple((s.layer_blocks[l][s.layer_lengths[l] // PAGE], s.layer_lengths[l] % PAGE) for l in range(self.num_layers))
                for s in states
            )
        self._active = True
        try:
            logits = model(
                input_ids=self.input_ids_gpu[:b],
                position_ids=self.pos_ids_gpu[:b],
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1]
        except BaseException:
            for rid in rids:
                if rid in self.residents:
                    self.release(rid)
            raise
        finally:
            self._active = False
            self._audit = None

        for s in states:
            for l in range(self.num_layers):
                s.layer_lengths[l] += 1
            s.next_position += 1
        return logits

    @contextmanager
    def install(self, model):
        if self._model is not None:
            raise RuntimeError("attention already installed")
        kind = model.config.model_type
        if kind not in {"qwen2", "llama"}:
            raise ValueError(f"unsupported attention type: {kind}")
        rope = import_module(f"transformers.models.{kind}.modeling_{kind}").apply_rotary_pos_emb
        originals = []
        pool = self

        def bind(attn, original):
            def forward(hidden_states, position_embeddings, attention_mask=None,
                        past_key_values=None, **kwargs):
                if not pool._active or past_key_values is not None:
                    return original(hidden_states=hidden_states, position_embeddings=position_embeddings,
                                    attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)
                b, qlen, _ = hidden_states.shape
                if qlen != 1:
                    raise ValueError("paged decode requires one query token")
                l = attn.layer_idx
                _advance_layer_lens[(1,)](pool.slots, pool.seq_lens_gpu[l], b, triton.next_power_of_2(b))
                shape = (b, 1, -1, attn.head_dim)
                q = attn.q_proj(hidden_states).view(shape).transpose(1, 2)
                k = attn.k_proj(hidden_states).view(shape).transpose(1, 2)
                v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                q, k = rope(q, k, *position_embeddings)
                out = paged_gqa_decode_attn(
                    q[:, :, 0], pool.k_pool, pool.v_pool,
                    pool.block_tables_gpu[l], pool.seq_lens_gpu[l], attn.scaling,
                    max_length=pool._max_lengths[l], slots=pool.slots, workspace=pool.workspace, append=(k, v),
                )
                if pool._audit is not None:
                    for j, per_layer in enumerate(pool._audit):
                        block, offset = per_layer[l]
                        if (not torch.equal(pool.k_pool[block, :, offset], k[j, :, 0])
                                or not torch.equal(pool.v_pool[block, :, offset], v[j, :, 0])):
                            raise RuntimeError("appended KV bytes disagree with the reserved slot")
                return attn.o_proj(out.reshape(b, 1, -1)), None

            return forward

        try:
            for layer in model.model.layers:
                attn = layer.self_attn
                if getattr(attn, "sliding_window", None):
                    raise ValueError("paged backend does not implement sliding attention")
                originals.append((attn, attn.forward))
                attn.forward = bind(attn, attn.forward)
            self._model = model
            yield self
        finally:
            self._model = None
            for attn, original in originals:
                attn.forward = original
