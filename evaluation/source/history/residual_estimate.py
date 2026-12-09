"""Residual-path behavior estimate on QCC's identical span-proposal pool.

Mechanism control derived from Hwang et al., EMNLP2026,
doi:10.18653/2026.emnlp-main.2010. This control uses four observed reference
queries and QCC's fixed-width proposals; it is not the paper's global greedy
eviction algorithm. Original query/key/value statistics are held fixed.
"""
from contextlib import contextmanager
import torch
import torch.nn.functional as F


class ForwardStatistics:
    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        self.phase = "prefill"
        self.query = [[] for _ in self.layers]
        self.residual = []
        self.handles = []

    def start(self):
        for i, layer in enumerate(self.layers):
            def capture(module, args, output, i=i):
                if self.phase is not None:
                    value = output.detach()[0, -1].clone()
                    if self.phase == "prefill":
                        self.query[i] = [value]
                    else:
                        self.query[i].append(value)
            self.handles.append(layer.self_attn.q_proj.register_forward_hook(capture))

        def capture_norm(module, args):
            if self.phase is not None:
                value = args[0].detach()[0, -1].clone()
                if self.phase == "prefill":
                    self.residual = [value]
                else:
                    self.residual.append(value)
        self.handles.append(self.model.model.norm.register_forward_pre_hook(capture_norm))
        return self

    def stop(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class Estimate:
    def __init__(self, g, model, dense, stats, reference_logits, length, top_k=128):
        self.g, self.model, self.dense, self.length = g, model, dense, length
        self.steps = len(reference_logits)
        self.attention, self.full_heads = [], []
        heads = model.config.num_attention_heads
        native = model.config.num_key_value_heads
        self.group = heads // native
        dim = model.config.hidden_size // heads
        self.norm_input = torch.stack(stats.residual[:self.steps]).float()
        assert self.norm_input.shape[0] == self.steps
        positions = torch.arange(length - 1, length - 1 + self.steps, device=model.device)
        for i, layer in enumerate(model.model.layers):
            raw = torch.stack(stats.query[i][:self.steps]).view(self.steps, heads, dim)
            query = raw.permute(1, 0, 2)
            cos, sin = g.snapkv_ref._cos_sin(model, layer.self_attn,
                self.norm_input[None].to(raw.dtype), positions)
            query = g.snapkv_ref._apply_rope(query, cos, sin)
            keys = dense.layers[i].keys[0, :, :length + self.steps - 1]
            values = dense.layers[i].values[0, :, :length + self.steps - 1]
            logits = torch.einsum("hgod,hld->hgol",
                query.reshape(native, self.group, self.steps, dim).float(),
                keys.float()) * float(layer.self_attn.scaling)
            valid = torch.arange(keys.shape[1], device=model.device)[None] <= positions[:, None]
            weights = logits.masked_fill(~valid[None, None], float("-inf")).softmax(-1)
            self.attention.append(weights)
            self.full_heads.append(torch.einsum("hgmt,htd->hgmd", weights, values.float()))
        full_logits = torch.stack(reference_logits).float()
        self.support_logits, support = full_logits.topk(min(top_k, full_logits.shape[-1]), dim=-1)
        self.support_weights = model.lm_head.weight[support].float()
        self.log_p = self.support_logits.log_softmax(-1)
        self.p = self.log_p.exp()

    def score(self, selections):
        count = selections[0].shape[0]
        delta = torch.zeros(count, self.steps, self.norm_input.shape[-1],
                            device=self.model.device, dtype=torch.float32)
        for i, index in enumerate(selections):
            # One selected token set per native head, shared by its query heads.
            index = index.permute(1, 0, 2)
            native, _, width = index.shape
            weights = self.attention[i]
            values = self.dense.layers[i].values[0, :, :self.length + self.steps - 1].float()
            selected_weights = weights[:, None].expand(-1, count, -1, -1, -1).gather(
                -1, index[:, :, None, None].expand(-1, -1, self.group, self.steps, -1))
            selected_values = values[:, None].expand(-1, count, -1, -1).gather(
                2, index[..., None].expand(-1, -1, -1, values.shape[-1]))
            numerator = torch.einsum("hcgmw,hcwd->hcgmd", selected_weights, selected_values)
            mass = selected_weights.sum(-1)
            if self.steps > 1:
                generated = weights[..., self.length:]
                numerator += torch.einsum("hgmt,htd->hgmd", generated,
                    values[:, self.length:])[:, None]
                mass += generated.sum(-1)[:, None]
            changed = numerator / mass.clamp_min(1e-20)[..., None] - self.full_heads[i][:, None]
            changed = changed.permute(1, 3, 0, 2, 4).reshape(count, self.steps, -1)
            delta += F.linear(changed, self.model.model.layers[i].self_attn.o_proj.weight.float())
        norm = self.model.model.norm
        eps = float(getattr(norm, "variance_epsilon", self.model.config.rms_norm_eps))
        sigma = (self.norm_input.square().mean(-1, keepdim=True) + eps).sqrt()
        jvp = norm.weight.float() * (delta / sigma - self.norm_input *
            (delta * self.norm_input).mean(-1, keepdim=True) / sigma.pow(3))
        perturbation = torch.einsum("cmd,mkd->cmk", jvp, self.support_weights)
        log_q = (self.support_logits[None] + perturbation).log_softmax(-1)
        return (self.p * (self.log_p - log_q)).sum(-1).mean(-1).clamp_min(0).tolist()


@contextmanager
def rank_with_estimate(g, estimator):
    original = g.c1lib.douts_for_extras

    def rank(model, dense, transformed, tops, extras, length, target, r,
             suffix_ids, ref_tokens, ref_probs, chunk, device, width_log):
        selections, lo, hi, checks, dropped = g.c1lib.fast_reselect_batch(
            transformed, tops, target, length, g.c1lib._SELECTION_CONTEXT["anchors"],
            extras, device, forced=g.c1lib._SELECTION_CONTEXT["forced"])
        if any(dropped):
            raise RuntimeError("Residual-estimate proposal overflows protected capacity")
        width_log.add(lo, hi, checks)
        return [{"d_out": x, "d_mean": x} for x in estimator.score(selections)]

    g.c1lib.douts_for_extras = rank
    try:
        yield
    finally:
        g.c1lib.douts_for_extras = original


@contextmanager
def rank_with_true_kl(g, reference_logits, top_k=128):
    """Actual cross-layer replay scored by the estimate's identical KL support."""
    original = g.c1lib.dists_from_logits
    full = torch.stack(reference_logits).float()
    top, support = full.topk(min(top_k, full.shape[-1]), dim=-1)
    log_p = top.log_softmax(-1)
    p = log_p.exp()

    def divergence(logits, ref_probs):
        if logits.shape[1] != support.shape[0]:
            raise ValueError("KL control requires the same reference positions")
        selected = logits.float().gather(-1, support[None].expand(logits.shape[0], -1, -1))
        kl = (p * (log_p - selected.log_softmax(-1))).sum(-1).mean(-1).clamp_min(0)
        return kl, kl

    g.c1lib.dists_from_logits = divergence
    try:
        yield
    finally:
        g.c1lib.dists_from_logits = original
