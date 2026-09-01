import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.transform import AffineTransformation, orbit_sampling
from src.data import CircularMask, norm, denorm
from src.config.values import selected as config


TRANSFORMS = {
    'rotation': AffineTransformation.ROTATION,
    'scaling': AffineTransformation.SCALING,
    'shearing': AffineTransformation.SHEARING,
    'translation': AffineTransformation.TRANSLATION_HOR, # TODO hotfix for now (limited applicability)
}

# transforms with a periodic orbit (circular padding for smoothing)
PERIODIC = {'rotation'}


def compute_orbit_prior(
    base,
    train_loader,
    device='cuda',
    sigma=1.0,
    cache_dir=None,
):
    base = base.eval().to(device)
    error_fn = _make_error_fn(base, config)
    order = config.target.order

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)

    priors = {}
    for name, transform in TRANSFORMS.items():
        domain = getattr(config.target, name)
        if domain is None or domain <= 0:
            continue
        cache_path = (
            os.path.join(cache_dir, f'orbit_prior_{name}.pt')
            if cache_dir is not None else None
        )
        priors[name] = _compute_transform_prior(
            error_fn, train_loader, name, transform, domain,
            order, sigma, device, cache_path,
        )
    return priors


def _compute_transform_prior(
    error_fn, train_loader, name, transform, domain,
    order, sigma, device, cache_path,
):
    n = len(train_loader.dataset)
    kernel, pad = _gaussian_kernel(sigma, device)
    pad_mode = 'circular' if name in PERIODIC else 'replicate'

    metrics = torch.zeros(n, order)             # (N, O)
    done = torch.zeros(n, dtype=torch.bool)     # (N,)
    if cache_path is not None and os.path.exists(cache_path):
        state = torch.load(cache_path, map_location='cpu')
        metrics, done = state['metrics'], state['done']

    todo = sorted(i for i in range(n) if not done[i].item())
    if not todo:
        return metrics

    loader = DataLoader(
        Subset(train_loader.dataset, todo),
        batch_size=train_loader.batch_size,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
        shuffle=False,
        drop_last=False,
    )

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f'orbit prior ({name})'):
            data = batch[0].to(device)
            target = batch[1].to(device).squeeze()
            index = batch[2]

            data = orbit_sampling(
                data, transform.value,
                n_samples=order, domain=[[domain]], extend=0,
            )[0].squeeze(1)                                  # (B, O, C, H, W)

            errs = torch.stack(
                [error_fn(data[:, o], target) for o in range(order)],
                dim=1,
            )                                                # (B, O)

            smoothed = F.pad(errs.unsqueeze(1), (pad, pad), mode=pad_mode)
            smoothed = F.conv1d(smoothed, kernel).squeeze(1).cpu()  # (B, O)

            metrics[index] = smoothed
            done[index] = True

            if cache_path is not None:
                _atomic_save({'metrics': metrics, 'done': done}, cache_path)

    return metrics


def _make_error_fn(base, config):

    def fn(data, target):
        if config.data.circular_mask:
            data = norm(
                CircularMask(fill=config.data.fill)(denorm(data))
            )
        out = base(data)
        if isinstance(out, dict):          # unwrap torchvision dict outputs
            out = out['out']
        log_probs = F.log_softmax(out, dim=-1)
        return F.nll_loss(log_probs, target, reduction='none')   # (B,)

    return fn


def _gaussian_kernel(sigma, device):
    k = int(math.ceil(6 * sigma))
    if k % 2 == 0:
        k += 1
    x = torch.arange(k, dtype=torch.float32, device=device) - k // 2
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.sum()).view(1, 1, k), k // 2   # (1, 1, K), K//2


def _atomic_save(state, path):
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)