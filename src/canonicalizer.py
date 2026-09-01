import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple
from einops import rearrange
from tqdm import tqdm

from src.config import config
from src.transform import Resampling, TComposition
from src.data import CircularMask, norm, denorm
from src.stn.utils import STNOutput
from src.stn.stn import STNIdentity, SpatialTransformer
from src.stn.loss import supervised_orbit_loss
from src.stn.target import compute_orbit_prior
from src.stn.utils import mean_pool_stn_samples, angle
from src.utils import prepare_batch


@dataclass
class WrapperOutput:
    prediction: torch.Tensor              # (B, C)
    image: torch.Tensor                   # (B, C_img, H, W)
    stn: Optional[STNOutput] = None


def kl_weight(epoch: int, start: int = 0, warmup: int = 10, max_beta: float = 0.1) -> float:
    if epoch < start:
        return 0.0
    if epoch >= start + warmup:
        return max_beta
    return max_beta * (epoch - start) / warmup


def _build_criterion(multilabel: bool) -> nn.Module:
    if multilabel:
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss(
        label_smoothing=config.training.cross_entropy_label_smoothing
    )


class BaseWrapper(nn.Module):
    """Plain classifier wrapper. CE (multiclass) or BCE-with-logits (multilabel)."""

    def __init__(self, base: nn.Module, multilabel: bool = False):
        super().__init__()
        self.base = base
        self.module = None
        self.criterion = _build_criterion(multilabel)

    def forward(self, x: torch.Tensor) -> WrapperOutput:
        return WrapperOutput(prediction=self.base(x), image=x)

    def loss(self, out: WrapperOutput, target, **_) -> dict:
        cls_target = target['label'] if isinstance(target, dict) else target
        l = self.criterion(out.prediction, cls_target)
        return {'cls': l, 'total': l}


class STNWrapper(nn.Module):
    """STN + classifier. Predicts a transform, resamples the input, classifies the
    corrected image. Loss is supervised orbit loss when an orbit target has been
    built, otherwise the classification criterion; KL is added when enabled."""

    def __init__(self, base: nn.Module, stn: nn.Module, multilabel: bool = False):
        super().__init__()
        self.base = base
        self.module = stn
        self.circular_mask = CircularMask() if config.data.circular_mask else nn.Identity()
        self.criterion = _build_criterion(multilabel)
        self.orbit_target: Optional[dict] = None
        self.inv_weight: Optional[torch.Tensor] = None  # (N,) per-sample rotation sensitivity

    def train(self, mode: bool = True):
        super().train(mode)
        # espacially for frozen base STN training, the base model needs to be in eval mode
	    # as otherwise batch statistics are updated, causing a moving target for the STN during training
        if config.frozen_base >= 1.:
            self.base.eval()
        return self

    def build_orbit_target(self, train_loader, base_ckpt_path=None,
                        ckpt_path=None, device='cuda'):
        self.base.eval()
        if config.target.order <= 0:
            return
        cache_dir = base_ckpt_path or ckpt_path
        if base_ckpt_path is None:
            warnings.warn('Creating orbit target without a trained base model.')
        target = compute_orbit_prior(self.base, train_loader,
                                    device=device, cache_dir=cache_dir)
        self.orbit_target = {k: v.detach() for k, v in target.items()}

    @torch.no_grad()
    def build_inv_weight(self, train_loader, device='cuda'):
        """Compute per-sample rotation sensitivity via a discrete Lie-derivative approximation.

        For each training sample i:
            w_i = KL( p(x_i) || p(R_eps(x_i)) )

        where R_eps is a small rotation (config.training.dist_reweight_eps degrees) and p is the
        frozen base model's softmax output.  Samples with w_i ≈ 0 are locally rotation-invariant;
        the STN dist loss is downweighted for them so training focuses on samples that genuinely
        benefit from canonicalization.

        Cost: ≈ 2 × one inference epoch (base model is frozen, torch.no_grad).
        Result is cached as self.inv_weight of shape (N,), values in [0, 1].
        """
        self.base.eval()
        eps = config.training.dist_reweight_eps * math.pi / 180.0
        n = len(train_loader.dataset)
        sensitivity = torch.zeros(n)

        for batch in tqdm(train_loader, desc='rotation sensitivity (Lie approx)'):
            data, _, idx = prepare_batch(batch, device)
            B = data.shape[0]

            T_id  = TComposition()(rotation=torch.zeros(B, device=device))
            T_eps = TComposition()(rotation=torch.full((B,), eps, device=device))

            logits_orig, _ = self.forward_base(data, T_id)
            logits_rot,  _ = self.forward_base(data, T_eps)

            p = F.softmax(logits_orig, dim=-1)   # (B, C)
            q = F.softmax(logits_rot,  dim=-1)   # (B, C)
            # KL(p || q): how much does a small rotation shift the output distribution?
            kl = F.kl_div(q.log(), p, reduction='none').sum(-1).clamp_min(0)  # (B,)
            sensitivity[idx.cpu()] = kl.cpu()

        # Normalize to [0, 1] by the max value so weights stay bounded
        self.inv_weight = (sensitivity / sensitivity.max().clamp_min(1e-8)).detach()

    def get_T(self, stn_out: STNOutput):
        if self.training or stn_out.T.shape[1] == 1:
            return stn_out.T[:, 0]
        elif config.evals[0].pooling == 'transformations':
            return stn_out.T.mean(1)
        elif config.evals[0].pooling == 'canonical':
            stn_out = mean_pool_stn_samples(stn_out)
            return stn_out.T
    
    def forward_base(self, x: torch.Tensor, T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        img = denorm(x)
        img = Resampling()(img, T=T)
        img = self.circular_mask(img)
        img = norm(img)
        return self.base(img), img
    
    def forward_module(self, x: torch.Tensor, num_samples: int = 1) -> STNOutput:
        x = denorm(x)
        x = self.circular_mask(x)
        x = norm(x)
        return self.module(x, num_samples=num_samples)
    
    def forward(self, x: torch.Tensor) -> WrapperOutput:
        # TODO hotfix, assuming that pooling and num_samples is consistent over the evals
        num_samples = config.training.num_samples if self.training else config.evals[0].num_samples
        stn_out = self.forward_module(x, num_samples=num_samples)

        # mean or max pooling over logits of transformed inputs
        if not self.training and num_samples > 0 and 'logits' in config.evals[0].pooling:
            predictions, Txs = [], []
            for i in range(num_samples):
                prediction, Tx = self.forward_base(x, stn_out.T[:, i])
                predictions.append(prediction)
                Txs.append(Tx)
            Txs = torch.stack(Txs, dim=1) # B x S x C x H x W
            prediction = torch.stack(predictions, dim=0).mean(0)
            return WrapperOutput(prediction=prediction, image=Txs, stn=stn_out)

        # mean pool over transformations or over canonical coordinates or single-sample case
        T = self.get_T(stn_out)
        prediction, Tx = self.forward_base(x, T)
        return WrapperOutput(prediction=prediction, image=Tx, stn=stn_out)

    def loss(self, out: WrapperOutput,
             target,
             idx: Optional[torch.Tensor] = None,
             epoch: int = 0, **_) -> dict:
        losses: dict = {}
        active = set(config.training.losses)
        weights = config.training.loss_weights

        cls_target = target['label'] if isinstance(target, dict) else target

        if 'cls' in active and cls_target is not None:
            losses['cls'] = self.criterion(out.prediction, cls_target)

        if 'orbit' in active and self.orbit_target is not None and idx is not None:
            tgt = self.orbit_target['rotation'][idx.to('cpu')]
            losses['orbit'] = supervised_orbit_loss(
                out.stn, tgt.to(out.prediction.device)
            )

        # Per-sample dist-loss weights derived from base-model rotation sensitivity
        sample_weight = None
        if self.inv_weight is not None and idx is not None:
            w = self.inv_weight[idx.cpu()].to(out.prediction.device)  # (B,)
            # Batch-normalize so the mean weight ≈ 1, preserving the effective learning rate
            sample_weight = w / w.mean().clamp_min(1e-8)

        if 'dist' in active and isinstance(target, dict):
            losses.update(self._dist_losses(out.stn, target, sample_weight=sample_weight))

        if 'kl' in active and out.stn is not None and out.stn.kl is not None:
            losses['kl'] = kl_weight(epoch) * (out.stn.kl - 0.1).clamp(min=0.0)

        total = out.prediction.new_zeros(())
        for name, value in losses.items():
            key = name.split('_', 1)[0]
            total = total + weights.get(key, 1.0) * value

        losses['total'] = total
        return losses

    def _dist_losses(self, stn: STNOutput, target: dict,
                     sample_weight: Optional[torch.Tensor] = None) -> dict:
        """Compute dist losses, optionally with per-sample weights.

        sample_weight: (B,) tensor with batch-normalized weights (mean ≈ 1).
            When None, falls back to unweighted mean (original behaviour).
            Weights are derived from base-model rotation sensitivity via build_inv_weight().
        """
        out: dict = {}

        def wmean(x: torch.Tensor) -> torch.Tensor:
            """Weighted mean over the batch dim; falls back to plain mean when no weights."""
            if sample_weight is None:
                return x.mean()
            w = sample_weight
            if x.dim() > 1:   # e.g. (B, 2) for translation
                w = w.unsqueeze(-1).expand_as(x)
            return (w * x).sum() / w.sum().clamp_min(1e-8)

        if 'rotation' in target and stn.rotation.mean is not None:
            # Normalize before atan2: raw m can drift near [0,0] producing NaN gradients
            # via ∂atan2/∂(x,y) = [-y, x]/(x²+y²) → ∞ at the origin.
            # F.normalize clamps the denominator to eps, keeping gradients finite.
            pred = F.normalize(stn.rotation.mean.squeeze(-1), dim=-1, eps=1e-6)
            delta = angle(pred) + target['rotation']
            out['dist_rotation'] = wmean(1.0 - torch.cos(delta))

        for h in ('scaling', 'shearing'):
            param = getattr(stn, h)
            if h in target and param.value is not None:
                pred = param.value.squeeze(-1)
                gt_inv = (1.0 / target[h]) if h == 'scaling' else -target[h]
                out[f'dist_{h}'] = wmean(
                    F.mse_loss(pred, gt_inv, reduction='none').squeeze(-1)
                )

        if 'translation' in target and stn.translation.value is not None:
            out['dist_translation'] = wmean(
                F.mse_loss(stn.translation.value, -target['translation'],
                           reduction='none').mean(-1)
            )

        if 'reflection' in target and stn.reflection is not None and stn.reflection.value is not None:
            pred = stn.reflection.value.squeeze(-1)          # (B,) ±1 via sign_ste
            # In Z/2Z reflection is its own inverse (r² = 1), so gt_inv = gt.
            # (1 - pred * gt) / 2 gives 0 when correct, 1 when wrong — analogous
            # to the cosine distance used for rotation.
            out['dist_reflection'] = wmean((1.0 - pred * target['reflection']) / 2.0)

        return out


class Wrapper: # Factory

    def __new__(cls, base: nn.Module, module: Optional[nn.Module] = None,
                multilabel: bool = False) -> nn.Module:
        if module is None or isinstance(module, STNIdentity):
            return BaseWrapper(base, multilabel=multilabel)
        if isinstance(module, SpatialTransformer):
            return STNWrapper(base, module, multilabel=multilabel)
        raise TypeError(f"unsupported module: {type(module).__name__}")
