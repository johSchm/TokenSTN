import torch
import torch.nn.functional as F
from src.transform import TComposition
from typing import Optional, Callable
from src.transform import TIdentity
from dataclasses import dataclass


@dataclass
class TParam:
    value: Optional[torch.Tensor] = None
    mean: Optional[torch.Tensor] = None
    a: Optional[torch.Tensor] = None
    b: Optional[torch.Tensor] = None


@dataclass
class STNOutput:
    T: torch.Tensor = TIdentity().forward()  # (B, S, 3, 3) or (B, 1, 3, 3)
    kl: Optional[torch.Tensor] = None
    rotation: Optional[TParam] = None
    shearing: Optional[TParam] = None
    scaling: Optional[TParam] = None
    translation: Optional[TParam] = None
    reflection: Optional[TParam] = None


def soft_bound(x: torch.Tensor, bound: float) -> torch.Tensor:
    """Smooth clamp of x to (-bound, +bound) via softplus.

    f(x) = -b + softplus(x + b) - softplus(x - b)

    Properties:
      f(0) = 0, f(±∞) = ±b, f'(x) = sigmoid(x + b) - sigmoid(x - b) ≥ 0.

    Replaces KL pressure on the variational mean: the network can place μ anywhere
    inside the bound at no divergence cost. Under augmentation the target inverse
    transform need not sit at identity, but it stays inside a known range — this
    encodes that prior without biasing toward zero.
    """
    return -bound + F.softplus(x + bound) - F.softplus(x - bound)


def mean_pool_stn_samples(out: STNOutput) -> STNOutput:
    """Mean-pool the canonical coordinates of an STNOutput over the sample dim S.

    Assumes each TParam.value has shape (B, S, D); produces (B, D) per factor and
    recomposes T as (B, 1, 3, 3). Factors with no TParam are passed through as None.

    rotation:    mean of unit vectors, renormalized (circular mean on S^1)
    scaling:     arithmetic mean
    shearing:    arithmetic mean
    translation: arithmetic mean
    reflection:  sign of arithmetic mean (straight-through)
    """
    def pool(p: Optional[TParam], post: Optional[Callable] = None) -> Optional[TParam]:
        if p is None or p.value is None:
            return None
        v = p.value.mean(dim=1)  # (B, S, D) -> (B, D)
        if post is not None:
            v = post(v)
        return TParam(value=v)

    rot = pool(out.rotation, post=lambda v: F.normalize(v, dim=-1, p=2))
    sca = pool(out.scaling)
    she = pool(out.shearing)
    tra = pool(out.translation)
    ref = pool(out.reflection, post=sign_ste)

    def angle(r: Optional[TParam]) -> Optional[torch.Tensor]:
        return torch.atan2(r.value[..., 1], r.value[..., 0]) if r is not None else None

    T = TComposition()(
        translation=tra.value if tra is not None else None,
        scaling=sca.value if sca is not None else None,
        shearing=she.value if she is not None else None,
        rotation=angle(rot),
        reflection=ref.value if ref is not None else None,
    )[:, None]  # (B, 1, 3, 3)

    return STNOutput(
        T=T,
        kl=out.kl,
        rotation=rot,
        shearing=she,
        scaling=sca,
        translation=tra,
        reflection=ref,
    )


def angle(ro: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return torch.atan2(ro[..., 1], ro[..., 0]) if ro is not None else None
    
def angle_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a - b), torch.cos(a - b))


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    """Clipped straight-through sign estimator for binary ±1 outputs.
 
    Forward:  hard sign in {-1, +1} (x=0 -> +1 by convention).
    Backward: identity for |x| ≤ 1, zero outside (the BNN-style clip prevents
              gradient flow when the prediction is already maximally confident).
    """
    hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    soft = x.clamp(-1.0, 1.0)
    return (hard - soft).detach() + soft
