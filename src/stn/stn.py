import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal, Optional, Callable
from einops import rearrange
from dataclasses import dataclass, field

from src.spaces import CoordinateSpace, Spaces
from src.transform import TComposition, ensure_homogeneous
from src.stn.prior import (split_mean_alpha_beta, gamma_kl, sample_student_t,
                           sample_von_mises, von_mises_kl,
                           init_identity_matrix, init_identity_head)
from src.stn.utils import sign_ste, TParam, STNOutput, angle, soft_bound


@dataclass
class HeadOutput:
    param: TParam = field(default_factory=TParam)
    samples: Optional[torch.Tensor] = None  # (B, S, D)
    kl: Optional[torch.Tensor] = None


class IdentityHead(nn.Module):
    def forward(self, x: torch.Tensor, num_samples: int = 1) -> HeadOutput:
        return HeadOutput()


class Head(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, factor: str,
                 post: Optional[Callable] = None,
                 bound: Optional[float] = None):
        super().__init__()
        self.post = post
        self.bound = bound
        self.linear = nn.Linear(in_dim, out_dim)
        init_identity_head(self.linear, factor, prob=False)

    def forward(self, x: torch.Tensor, num_samples=0) -> HeadOutput:
        v = self.linear(x)
        if self.bound is not None:
            v = soft_bound(v, self.bound)
        if self.post is not None:
            v = self.post(v)
        return HeadOutput(param=TParam(value=v))


class GammaHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, factor: str,
                 temperature: float, post: Optional[Callable] = None,
                 bound: Optional[float] = None):
        super().__init__()
        self.temperature = temperature
        self.post = post
        self.bound = bound
        self.linear = nn.Linear(in_dim, out_dim * 3)
        init_identity_head(self.linear, factor, prob=True)

    def forward(self, x: torch.Tensor, num_samples: int = 1) -> HeadOutput:
        raw = self.linear(x)
        m, a, b = split_mean_alpha_beta(raw)
        if self.bound is not None:
            m = soft_bound(m, self.bound)            # bound μ, leave α, β to softplus + KL
        kl = gamma_kl(a, b).sum(dim=-1).mean() if self.training else None
        s = sample_student_t(m, a, b, num_samples, self.temperature)
        v = s.mean(dim=1)
        if self.post is not None:
            v = self.post(v)
        return HeadOutput(param=TParam(value=v, mean=m, a=a, b=b), samples=s, kl=kl)


class VonMisesHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 3)
        init_identity_head(self.linear, 'rotation', prob=True)

    def forward(self, x: torch.Tensor, num_samples: int = 1) -> HeadOutput:
        raw = self.linear(x)
        m, logk = raw[..., :2], raw[..., 2:3]

        kl = von_mises_kl(m, logk).mean() if self.training else None

        # use sample as value to induce exploration during training
        s = sample_von_mises(m, logk, max(num_samples, 1))  # always sample in training
        v = s[:, 0] if self.training else F.normalize(m, dim=-1, p=2)

        return HeadOutput(param=TParam(value=v, mean=m, a=logk), samples=s, kl=kl)


class SpatialTransformer(nn.Module):

    HEADS = {
        'rotation': 'vonmises',
        'shearing': 'gamma',
        'scaling': 'gamma',
        'translation': 'gamma',
        'reflection': 'gamma',
    }

    HEADS_BOUNDS = {
        'rotation': None,
        'shearing': 0.25,
        'scaling': 0.25,
        'translation': 0.25,
        'reflection': None,
    }

    HEAD_OUT_DIMS = {
        'rotation': 2,
        'shearing': 1,
        'scaling': 1,
        'translation': 2,
        'reflection': 1,
    }

    def __init__(
        self,
        localizer: nn.Module,
        input_channels: int = 1,
        mode: Literal['vanilla', 'diffeo', 'prob', 'polar', 'logpolar'] = 'vanilla',
        head_dropout: float = 0.,
        head_embedding: int = 128,
        temperature: float = 1.0,
        en_heads: Optional[list] = None,
        polar_size: int = 64,
        en_bound: bool = False
    ):
        super().__init__()
        self.en_bound = en_bound
        self.mode = mode
        self.localizer = localizer
        self.temperature = temperature
        self.head_embedding = head_embedding
        self.head_dropout = head_dropout
        self.polar_size = polar_size
        self.input_channels = input_channels
        self.en_heads = en_heads if isinstance(en_heads, list) else []

        matrix_out = 6 * 3 if mode == 'prob' else 6
        self.shared_head_encoder = nn.Sequential(
            nn.Linear(self.localizer.encoder.embed_dim, self.head_embedding),
            nn.GELU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(self.head_embedding, matrix_out) if not self.en_heads else nn.Identity(),
        )

        self.heads: Optional[nn.ModuleDict] = None
        if self.en_heads:
            self._build_heads()
        else:
            self._initialize_matrix_head()

    def _build_heads(self) -> None:
        in_dim, prob, T = self.head_embedding, self.mode == 'prob', self.temperature

        def factory(h: str) -> nn.Module:
            out_dim = self.HEAD_OUT_DIMS[h]
            bound = self.HEADS_BOUNDS[h] if self.en_bound else None
            if not prob:
                post = F.normalize if h == 'rotation' else (sign_ste if h == 'reflection' else None)
                return Head(in_dim, out_dim, h, post=post, bound=bound)
            if h == 'rotation':
                return VonMisesHead(in_dim)
            post = sign_ste if h == 'reflection' else None
            return GammaHead(in_dim, out_dim, h, temperature=T, post=post, bound=bound)

        self.heads = nn.ModuleDict({
            h: (factory(h) if h in self.en_heads else IdentityHead())
            for h in self.HEADS
        })

    def _initialize_matrix_head(self) -> None:
        final = None
        for layer in self.shared_head_encoder:
            if isinstance(layer, nn.Linear):
                final = layer
        if final is not None:
            init_identity_matrix(final, prob=(self.mode == 'prob'))

    def forward(self, x: torch.Tensor, num_samples: int = 1) -> STNOutput:
        if self.mode in ('polar', 'logpolar'):
            space = Spaces.POLAR if self.mode == 'polar' else Spaces.LOG_POLAR
            x = CoordinateSpace(self.polar_size, space=space, device=x.device,
                                dtype=torch.float32).inverse().sample(x)

        x = self.localizer(x).view(x.shape[0], -1)
        x = self.shared_head_encoder(x)

        if self.en_heads:
            out = self._heads_forward(x, num_samples)
        else:
            out = self._matrix_forward(x, num_samples)

        if self.mode == 'diffeo':
            out.T = self.diffeomorphism(out.T)
        return out

    def _matrix_forward(self, x: torch.Tensor, num_samples: int) -> STNOutput:
        T, kl = None, None
        if self.mode == 'prob':
            x, alpha_raw, beta_raw = split_mean_alpha_beta(x, 6)
            if self.training:
                kl = gamma_kl(alpha_raw, beta_raw).sum(dim=-1).mean()

            if self.training and num_samples > 1:
                samples = sample_student_t(x, alpha_raw, beta_raw, num_samples, self.temperature)
                T = torch.stack(
                    [ensure_homogeneous(rearrange(samples[:, s], 'b (r c) -> b r c', r=2, c=3))
                     for s in range(num_samples)],
                    dim=1,
                )  # (B, S, 3, 3)
        if T is None:
            T = ensure_homogeneous(rearrange(x, 'b (r c) -> b r c', r=2, c=3))[:, None]  # (B, 1, 3, 3)

        return STNOutput(T=T, kl=kl)

    def _heads_forward(self, x: torch.Tensor, num_samples: int) -> STNOutput:
        outs = {h: head(x, num_samples) for h, head in self.heads.items()}

        kls = [o.kl for o in outs.values() if o.kl is not None]
        kl = sum(kls) if kls else None

        def compose(pick: Callable[[str], Optional[torch.Tensor]]) -> torch.Tensor:
            return TComposition()(
                translation=pick('translation'),
                scaling=pick('scaling'),
                shearing=pick('shearing'),
                rotation=angle(pick('rotation')),
                reflection=pick('reflection'),
            )

        multi = (self.mode == 'prob' and self.training and num_samples > 1
                 and any(o.samples is not None for o in outs.values()))

        if multi:
            def pick_sample(h: str, s: int) -> Optional[torch.Tensor]:
                o = outs[h]
                return o.samples[:, s] if o.samples is not None else o.param.value
            T = torch.stack(
                [compose(lambda h, s=s: pick_sample(h, s)) for s in range(num_samples)],
                dim=1,
            )  # (B, S, 3, 3)
        else:
            T = compose(lambda h: outs[h].param.value)[:, None]  # (B, 1, 3, 3)

        return STNOutput(
            T=T,
            kl=kl,
            **{h: outs[h].param for h in self.HEADS},
        )

    @staticmethod
    def diffeomorphism(T: torch.Tensor) -> torch.Tensor:
        T = T.squeeze(1)
        A = T[:, :2, :2]
        t = T[:, :2, 2]
        gen = torch.zeros(T.shape[0], 3, 3, device=T.device, dtype=T.dtype)
        gen[:, :2, :2] = 0.5 * (A - A.transpose(-2, -1))
        gen[:, :2, 2] = t
        return torch.linalg.matrix_exp(gen)


class STNIdentity(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return STNOutput()