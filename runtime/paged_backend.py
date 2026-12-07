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
POOL_BLOCKS = 3640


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
                        # This split owns the final slot for this native head.
                        # Use the projected vectors directly in its dot products;
                        # the next step sees the same bytes in the physical pool.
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
    # The reduction order depends only on this request's own length.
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
def _advance_rows(SLOTS, TABLE, LENS, POS, NEXT_POS, BLOCK, OFFSET,
                  B: tl.constexpr, T: tl.constexpr, R: tl.constexpr, PAGE_SIZE: tl.constexpr):
    b = tl.arange(0, R)
    r = tl.load(SLOTS + b, b < B, other=0)
    length = tl.load(LENS + r, b < B, other=0)
    pos = tl.load(NEXT_POS + r, b < B, other=0)
    block = tl.load(TABLE + r * T + length // PAGE_SIZE, b < B, other=0)
    tl.store(BLOCK + b, block, b < B)
    tl.store(OFFSET + b, length % PAGE_SIZE, b < B)
    tl.store(POS + b, pos, b < B)
    tl.store(LENS + r, length + 1, b < B)
    tl.store(NEXT_POS + r, pos + 1, b < B)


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
    blocks: tuple[int, ...]
    length: int
    next_position: int
    capacity: int
    row: int


class PhysicalPagedKVPool:
    def __init__(self, model, num_blocks=POOL_BLOCKS, *, max_batch=32):
        c, p = model.config, next(model.parameters())
        self.device, self.num_blocks, self.max_batch = p.device, num_blocks, max_batch
        hk = c.num_key_value_heads
        d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        shape = (c.num_hidden_layers, num_blocks, hk, PAGE, d)
        self.k_pool = torch.empty(shape, dtype=p.dtype, device=p.device)
        self.v_pool = torch.empty_like(self.k_pool)
        self.free = list(reversed(range(num_blocks)))
        self.free_rows = list(reversed(range(max_batch)))
        self.residents = {}
        self.block_tables_gpu = torch.empty((max_batch, num_blocks), device=p.device, dtype=torch.int32)
        self.seq_lens_gpu = torch.empty(max_batch, device=p.device, dtype=torch.int32)
        self.next_pos_gpu = torch.empty(max_batch, device=p.device, dtype=torch.long)
        self.pos_ids_gpu = torch.empty((max_batch, 1), device=p.device, dtype=torch.long)
        self.input_ids_gpu = torch.empty_like(self.pos_ids_gpu)
        self._host_inputs = torch.empty(max_batch, dtype=torch.long, pin_memory=True)
        self._host_upload = torch.cuda.Event()
        self._uploaded = False
        self.write_blk_gpu = torch.empty(max_batch, device=p.device, dtype=torch.int32)
        self.write_off_gpu = torch.empty_like(self.write_blk_gpu)
        self.slots = torch.empty_like(self.seq_lens_gpu)
        self.workspace = DecodeWorkspace(max_batch, c.num_attention_heads, d,
                                         triton.cdiv(num_blocks, PAGES_PER_SPLIT),
                                         device=p.device, dtype=p.dtype)
        self._selected = ()
        self._model = None
        self._active = False
        self._max_length = 0
        self.audit_writes = False
        self._audit = None

    @property
    def payload_bytes(self):
        return 2 * self.k_pool.numel() * self.k_pool.element_size()

    @staticmethod
    def blocks_needed(length):
        return (length + PAGE - 1) // PAGE

    def commit(self, rid, cache, next_position, capacity):
        length = cache.get_seq_length()
        n = self.blocks_needed(capacity)
        if (rid in self.residents or not 0 < length <= capacity or n > len(self.free)
                or not self.free_rows or next_position < length):
            raise ValueError("invalid paged admission")
        ids, row = tuple(self.free[-n:]), self.free_rows.pop()
        del self.free[-n:]
        try:
            full, tail = divmod(length, PAGE)
            gpu_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
            if len(cache.layers) != self.k_pool.shape[0]:
                raise ValueError("incomplete cache")
            for i, layer in enumerate(cache.layers):
                for pool, tensor in ((self.k_pool, layer.keys), (self.v_pool, layer.values)):
                    if tensor[:, :, :length].shape != (1, pool.shape[2], length, pool.shape[4]):
                        raise ValueError("cursor shape disagrees with page geometry")
                    if full:
                        chunk = tensor[0, :, :full * PAGE].unflatten(1, (full, PAGE))
                        pool[i].index_copy_(0, gpu_ids[:full], chunk.transpose(0, 1))
                    if tail:
                        pool[i, ids[full], :, :tail].copy_(tensor[0, :, full * PAGE:length])
            self.block_tables_gpu[row, :n].copy_(gpu_ids)
            self.seq_lens_gpu[row].fill_(length)
            self.next_pos_gpu[row].fill_(next_position)
        except BaseException:
            self.free.extend(ids)
            self.free_rows.append(row)
            raise
        self.residents[rid] = Resident(ids, length, next_position, capacity, row)
        self._selected = ()

    def release(self, rid):
        state = self.residents.pop(rid)
        self.free.extend(state.blocks)
        self.free_rows.append(state.row)
        self._selected = ()

    def decode(self, model, rids, tokens):
        if self._model is not model or self._active:
            raise RuntimeError("decode requires a single active attention installation")
        b = len(rids)
        if not b or len(tokens) != b or len(set(rids)) != b:
            raise ValueError("invalid batch")
        states = [self.residents[rid] for rid in rids]
        if any(s.length >= s.capacity for s in states):
            raise ValueError("decode exceeds capacity reserved at admission")
        ordered = tuple(rids)
        if ordered != self._selected:
            self.slots[:b].copy_(torch.tensor([s.row for s in states], dtype=torch.int32))
            self._selected = ordered
        # In a decode burst this tensor is the previous GPU argmax. Online
        # callers can send a fresh batch after admissions or EOS handling.
        if isinstance(tokens, torch.Tensor):
            if tokens.device != self.device or tokens.dtype != torch.long:
                raise ValueError("tensor tokens must be int64 on the pool device")
            self.input_ids_gpu[:b, 0].copy_(tokens.reshape(b))
        else:
            # Host-driven callers have already synchronized to inspect the
            # previous argmax. GPU-only bursts never visit this branch.
            if self._uploaded and not self._host_upload.query():
                raise RuntimeError("host token buffer still in use; pass device tokens")
            for i, token in enumerate(tokens):
                self._host_inputs[i] = token
            self.input_ids_gpu[:b, 0].copy_(self._host_inputs[:b], non_blocking=True)
            self._host_upload.record()
            self._uploaded = True
        _advance_rows[(1,)](
            self.slots, self.block_tables_gpu, self.seq_lens_gpu, self.pos_ids_gpu,
            self.next_pos_gpu, self.write_blk_gpu, self.write_off_gpu,
            b, self.num_blocks, triton.next_power_of_2(b), PAGE,
        )
        self._max_length = max(s.length for s in states) + 1
        if self.audit_writes:
            self._audit = tuple((s.blocks[s.length // PAGE], s.length % PAGE) for s in states)
        self._active = True
        try:
            logits = model(input_ids=self.input_ids_gpu[:b], position_ids=self.pos_ids_gpu[:b],
                           use_cache=False, logits_to_keep=1).logits[:, -1]
        except BaseException:
            # A failing model forward may already have written several layers.
            # Retire the affected rows; their KV is no longer a valid cursor.
            for rid in rids:
                self.release(rid)
            raise
        finally:
            self._active = False
            self._audit = None
        for s in states:
            s.length += 1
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
                shape = (b, 1, -1, attn.head_dim)
                q = attn.q_proj(hidden_states).view(shape).transpose(1, 2)
                k = attn.k_proj(hidden_states).view(shape).transpose(1, 2)
                v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                q, k = rope(q, k, *position_embeddings)
                kp, vp = pool.k_pool[attn.layer_idx], pool.v_pool[attn.layer_idx]
                out = paged_gqa_decode_attn(
                    q[:, :, 0], kp, vp, pool.block_tables_gpu, pool.seq_lens_gpu, attn.scaling,
                    max_length=pool._max_length, slots=pool.slots, workspace=pool.workspace, append=(k, v),
                )
                if pool._audit is not None:
                    for j, (block, offset) in enumerate(pool._audit):
                        if not torch.equal(kp[block, :, offset], k[j, :, 0]) or not torch.equal(
                                vp[block, :, offset], v[j, :, 0]):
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
