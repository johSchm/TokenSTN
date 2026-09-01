import math
import torch
import torch.nn.functional as F


def supervised_orbit_loss(output, target, temperature=0.1, eps=1e-8):
    """
    target: raw orbit NLL, shape [B, O]. Lower = better angle.
    Returns the weighted-mean loss and the per-sample weights.
    """
    B, O = target.shape
    device = target.device

    # soft target: low NLL -> high probability
    p = F.softmax(-target / temperature, dim=-1)                 # [B, O]

    # informativeness in nats: 0 for uniform p, log(O) for one-hot
    H_p = -(p * p.clamp_min(eps).log()).sum(-1)                  # [B]
    w = (math.log(O) - H_p).clamp_min(0)                         # [B]

    mu = torch.atan2(output.rotation.value[..., 1],
                     output.rotation.value[..., 0])              # [B]
    kappa = output.rotation.a.reshape(B).exp() + eps             # [B]

    grid = torch.arange(O, device=device) * (2 * math.pi / O)    # [O]
    log_q = kappa[:, None] * torch.cos(grid[None, :] - mu[:, None])
    log_q = F.log_softmax(log_q, dim=-1)                         # [B, O]

    per_sample = (p * (p.clamp_min(eps).log() - log_q)).sum(-1)  # [B]

    loss = (w * per_sample).sum() / w.sum().clamp_min(eps)
    return loss#, w