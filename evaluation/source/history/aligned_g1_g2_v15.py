"""Aligned residual ranking over reference steps."""
import torch
import torch.nn.functional as F

def score_residual_steps(estimator, selections, skip_step0: bool = True) -> list[float]:
    """Evaluate Residual perturbation KL over either steps 1..h-1 (skip_step0=True,
    exact step-domain match with Replay) or steps 0..h-1 (skip_step0=False)."""
    count = selections[0].shape[0]
    steps = estimator.steps
    s0 = 1 if (skip_step0 and steps > 1) else 0
    n_eval = steps - s0
    delta = torch.zeros(count, n_eval, estimator.norm_input.shape[-1],
                        device=estimator.model.device, dtype=torch.float32)
    for i, index in enumerate(selections):
        index = index.permute(1, 0, 2)
        weights = estimator.attention[i][:, :, s0:, :]  # [native, group, n_eval, L+steps-1]
        values = estimator.dense.layers[i].values[0, :, :estimator.length + steps - 1].float()
        selected_weights = weights[:, None].expand(-1, count, -1, -1, -1).gather(
            -1, index[:, :, None, None].expand(-1, -1, estimator.group, n_eval, -1))
        selected_values = values[:, None].expand(-1, count, -1, -1).gather(
            2, index[..., None].expand(-1, -1, -1, values.shape[-1]))
        numerator = torch.einsum("hcgmw,hcwd->hcgmd", selected_weights, selected_values)
        mass = selected_weights.sum(-1)
        if steps > 1:
            generated = weights[..., estimator.length:]
            numerator += torch.einsum("hgmt,htd->hgmd", generated,
                                      values[:, estimator.length:])[:, None]
            mass += generated.sum(-1)[:, None]
        changed = numerator / mass.clamp_min(1e-20)[..., None] - estimator.full_heads[i][:, :, s0:, :][:, None]
        changed = changed.permute(1, 3, 0, 2, 4).reshape(count, n_eval, -1)
        delta += F.linear(changed, estimator.model.model.layers[i].self_attn.o_proj.weight.float())
    norm = estimator.model.model.norm
    eps = float(getattr(norm, "variance_epsilon", estimator.model.config.rms_norm_eps))
    ni = estimator.norm_input[s0:]  # [n_eval, D]
    sigma = (ni.square().mean(-1, keepdim=True) + eps).sqrt()
    jvp = norm.weight.float() * (delta / sigma - ni * (delta * ni).mean(-1, keepdim=True) / sigma.pow(3))
    perturbation = torch.einsum("cmd,mkd->cmk", jvp, estimator.support_weights[s0:])
    log_q = (estimator.support_logits[s0:][None] + perturbation).log_softmax(-1)
    p = estimator.p[s0:]
    log_p = estimator.log_p[s0:]
    return (p * (log_p - log_q)).sum(-1).mean(-1).clamp_min(0).tolist()
