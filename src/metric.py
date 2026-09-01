import torch
from torch import Tensor
from torchmetrics.aggregation import MeanMetric
from torchmetrics import Metric
from typing import List, Union, Any, Dict
from torchmetrics import Accuracy
from torch.autograd.functional import jvp
from src.transform import Resampling
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class _GridSampleForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, grid):
        output = F.grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        ctx.save_for_backward(input, grid)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, grid = ctx.saved_tensors
        return _GridSampleBackward.apply(grad_output, input, grid)


class _GridSampleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, input, grid):
        grad_input, grad_grid = torch.ops.aten.grid_sampler_2d_backward(
            grad_output, input, grid, 0, 0, False, [True, True]
        )
        ctx.save_for_backward(grid)
        return grad_input, grad_grid

    @staticmethod
    def backward(ctx, grad2_grad_input, grad2_grad_grid):
        grid, = ctx.saved_tensors
        return _GridSampleForward.apply(grad2_grad_input, grid) if ctx.needs_input_grad[0] else None, None, None


class LieRotationMeter(Metric):
    def __init__(self):
        super().__init__()
        self.mean = MeanMetric()

    def _rotate(self, imgs, angle):
        angle = angle.view(-1)
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        zeros = torch.zeros_like(cos_a)
        matrix = torch.stack([cos_a, -sin_a, zeros, sin_a, cos_a, zeros], dim=-1).view(-1, 2, 3)
        matrix = matrix.expand(imgs.shape[0], -1, -1)
        grid = F.affine_grid(matrix, imgs.shape, align_corners=False)
        return _GridSampleForward.apply(imgs, grid)

    def _lie_derivative(self, model, imgs):
        def rotated_model(theta):
            return model(self._rotate(imgs, theta))
        return jvp(rotated_model, torch.zeros(1, requires_grad=True, device=imgs.device), torch.ones(1, device=imgs.device))[-1]

    def update(self, model, imgs):
        deriv = self._lie_derivative(model, imgs)
        self.mean.update((deriv.flatten(1).norm(dim=1) ** 2) / deriv.shape[1:].numel())

    def compute(self):
        return self.mean.compute()


class RTSRotation(Metric):
    def __init__(self, num_classes: int, n_angles: int = 16):
        super().__init__()
        self.chance = 1.0 / num_classes
        self.n_angles = n_angles
        self.acc_v = MeanMetric()
        self.acc_t = MeanMetric()

    def _rotate(self, imgs, angle):
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        zeros = torch.zeros_like(cos_a)
        matrix = torch.stack([cos_a, -sin_a, zeros, sin_a, cos_a, zeros], dim=-1).view(-1, 2, 3)
        matrix = matrix.expand(imgs.shape[0], -1, -1)
        grid = F.affine_grid(matrix, imgs.shape, align_corners=False)
        return _GridSampleForward.apply(imgs, grid)

    def update(self, model: nn.Module, imgs: torch.Tensor, labels: torch.Tensor) -> None:
        angles = torch.linspace(0, 2 * torch.pi, self.n_angles + 1, device=imgs.device)[:-1]

        with torch.no_grad():
            logits_vanilla = model(imgs)
            logits_transformed = torch.stack([
                model(self._rotate(imgs, angle.expand(1))) for angle in angles
            ], dim=1)

        self.acc_v.update((logits_vanilla.argmax(1) == labels).float())
        self.acc_t.update((logits_transformed.argmax(2) == labels.unsqueeze(1)).float().mean(1))

    def compute(self) -> torch.Tensor:
        return (self.acc_t.compute() - self.chance) / (self.acc_v.compute() - self.chance + 1e-8)
    

def rts(logits_vanilla: torch.Tensor, logits_transformed: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    chance = 1.0 / num_classes
    acc_v = (logits_vanilla.argmax(1) == labels).float().mean().item()
    acc_t = (logits_transformed.argmax(2) == labels.unsqueeze(1)).float().mean().item()
    return (acc_t - chance) / (acc_v - chance + 1e-8)


def _lie_derivative(model: torch.nn.Module, imgs: torch.Tensor, transform) -> torch.Tensor:
    def rotated_model(theta: torch.Tensor) -> torch.Tensor:
        z = model(Resampling()(imgs, transform(None, theta), double_diff=True))
        return transform(z, -theta) if z.ndim == 4 else z
    return jvp(rotated_model, torch.zeros(1, requires_grad=True, device=imgs.device), torch.ones(1, device=imgs.device))[-1]


class LieDerivative(Metric):
    def __init__(self):
        super().__init__()
        self.mean = MeanMetric()

    def update(self, model: torch.nn.Module, imgs: torch.Tensor, transform) -> None:
        deriv = _lie_derivative(model, imgs, transform)
        d_out = deriv.shape[1:].numel()
        self.mean.update((deriv.flatten(1).norm(dim=1) ** 2) / d_out)

    def compute(self) -> torch.Tensor:
        return self.mean.compute()


class RTS(Metric):
    def __init__(self, num_classes: int):
        super().__init__()
        self.chance = 1.0 / num_classes
        self.acc_v = MeanMetric()
        self.acc_t = MeanMetric()

    def update(self, logits_vanilla: torch.Tensor, logits_transformed: torch.Tensor, labels: torch.Tensor) -> None:
        self.acc_v.update((logits_vanilla.argmax(1) == labels).float())
        self.acc_t.update((logits_transformed.argmax(2) == labels.unsqueeze(1)).float().mean(1))

    def compute(self) -> torch.Tensor:
        return (self.acc_t.compute() - self.chance) / (self.acc_v.compute() - self.chance + 1e-8)
    

class ListMeanMetric(MeanMetric):
    """Aggregate a stream of lists of values into their mean values per list element.
    
    This metric extends MeanMetric to handle lists of values, computing separate
    mean metrics for each position in the list. All input lists must have the same length.
    
    As input to ``forward`` and ``update`` the metric accepts:
    - ``value`` (:class:`~list` of :class:`~float` or :class:`~torch.Tensor`): 
      a list of float values or tensors with arbitrary shape ``(...,)``
    - ``weight`` (:class:`~float`, :class:`~torch.Tensor`, or :class:`~list`): 
      a single weight applied to all values, or a list of weights matching the value list length
    
    As output of `forward` and `compute` the metric returns:
    - ``agg`` (:class:`~list` of :class:`~torch.Tensor`): 
      list of scalar float tensors with aggregated (weighted) mean for each position
    
    Args:
        nan_strategy: options (same as MeanMetric):
            - ``'error'``: if any `nan` values are encountered will give a RuntimeError
            - ``'warn'``: if any `nan` values are encountered will give a warning and continue
            - ``'ignore'``: all `nan` values are silently removed
            - a float: if a float is provided will impute any `nan` values with this value
        kwargs: Additional keyword arguments, see :ref:`Metric kwargs` for more info.
    
    Raises:
        ValueError: If input lists have inconsistent lengths or if ``nan_strategy`` is invalid
    
    Example:
        >>> from torchmetrics.aggregation import MeanMetric  # assuming this exists
        >>> metric = ListMeanMetric()
        >>> metric.update([1, 2, 3])
        >>> metric.update([4, 5, 6])
        >>> metric.compute()
        [tensor(2.5), tensor(3.5), tensor(4.5)]
        
        >>> # With weights
        >>> metric = ListMeanMetric()
        >>> metric.update([1, 2], weight=2.0)
        >>> metric.update([3, 4], weight=1.0)
        >>> metric.compute()
        [tensor(1.6667), tensor(2.6667)]
    """
    
    def __init__(
        self,
        nan_strategy: Union[str, float] = "warn",
        **kwargs: Any,
    ) -> None:
        # Don't call super().__init__ since we'll manage multiple metrics
        # Instead, initialize the base class attributes manually
        self.nan_strategy = nan_strategy
        self.metrics: List[MeanMetric] = []
        
        # Store kwargs for creating new metrics
        self.metric_kwargs = kwargs
        self.raw_register = []
    
    def _ensure_metrics(self, length: int) -> None:
        """Ensure we have the right number of MeanMetric instances."""
        # Create individual MeanMetric instances for each position
        if len(self.metrics) == 0:
            for _ in range(length):
                metric = MeanMetric(nan_strategy=self.nan_strategy, **self.metric_kwargs)
                self.metrics.append(metric)
    
    def update(self, value: List[Union[float, Tensor]], register: bool = False) -> None:
        """Update state with list of data.
        
        Args:
            value: List of float or tensor values. All elements will be processed
                with their corresponding MeanMetric instance.
        """
        # if not isinstance(value, list):
        #     raise ValueError("Value must be a list")
        
        if len(value) == 0:
            return
            
        # Ensure we have the right number of metrics
        self._ensure_metrics(len(value))

        # Update each metric with its corresponding value and weight
        for i, val in enumerate(value):
            self.metrics[i].to(val.device).update(val)
            
        if register:
            self.raw_register.extend(torch.stack(value, dim=0).sum(0).detach().cpu().numpy().tolist())
    
    def get_all_values(self):
        return self.raw_register
    
    def get_value(self, index: int):
        return self.raw_register[index]
    
    def compute(self) -> List[Tensor]:
        """Compute the aggregated values for each list position.
        
        Returns:
            List of tensors containing the mean value for each position in the input lists.
        """
        if not self.metrics:
            raise RuntimeError("No data has been added to the metric yet")
        
        return [metric.compute() for metric in self.metrics]
    
    def reset(self) -> None:
        """Reset all internal metrics."""
        for metric in self.metrics:
            metric.reset()
        self.raw_register = []
    
    def forward(self, value: List[Union[float, Tensor]], weight: Union[float, Tensor, List[Union[float, Tensor]]] = 1.0) -> List[Tensor]:
        """Forward method that updates and computes in one call."""
        self.update(value, weight)
        return self.compute()
    
    @property
    def device(self) -> torch.device:
        """Get device of the metrics."""
        if self.metrics:
            return self.metrics[0].device
        return torch.device('cpu')
    
    def to(self, device: Union[torch.device, str]) -> 'ListMeanMetric':
        """Move all metrics to device."""
        for metric in self.metrics:
            metric.to(device)
        return self


class MultiTransformAccuracyMeter:
    
    def __init__(self, transform_a: List[float], transform_b: List[float], 
                 num_classes: int, device: Union[str, torch.device]):
        self.transform_a = transform_a
        self.transform_b = transform_b
        self.num_classes = num_classes
        self.device = device

        self.meters = {}
        for a in self.transform_a:
            for b in self.transform_b:
                key = (self.make_hashable(a), self.make_hashable(b))
                self.meters[key] = Accuracy(
                    task="multiclass",
                    num_classes=num_classes,
                ).to(device)
    
    @staticmethod
    def make_hashable(x):
        return tuple(x) if isinstance(x, (list, tuple)) else x
    
    def reset(self) -> None:
        """Reset all accuracy meters."""
        for meter in self.meters.values():
            meter.reset()
    
    def update(self, preds: torch.Tensor, gt: torch.Tensor) -> None:
        for transform_a_idx, a in enumerate(self.transform_a):
            for transform_b_idx, b in enumerate(self.transform_b):
                key = (self.make_hashable(a), self.make_hashable(b))
                transform_preds = preds[:, transform_a_idx, transform_b_idx, :]  # Shape: (B, C)
                self.meters[key].update(transform_preds, gt)
    
    def compute(self, as_list: bool = False) -> Dict[tuple, torch.Tensor]:
        return {
            key: meter.compute().cpu().numpy().tolist() if as_list else meter.compute()
            for key, meter in self.meters.items()
        }
    
    def compute_mean(self) -> torch.Tensor:
        accuracies = self.compute()
        return torch.stack(list(accuracies.values())).mean()
    
    def to(self, device: Union[str, torch.device]) -> 'MultiTransformAccuracyMeter':
        self.device = device
        for meter in self.meters.values():
            meter.to(device)
        return self


class SingleTransformAccuracyMeter:
    """
    A class to manage accuracy meter for multiple samples over a single transformation (orbit).
    
    Args:
        orbit_size: Number of orbit samples over the transformation
        num_classes: Number of classes for multiclass classification
        device: Device to move meter to (e.g., 'cuda', 'cpu')
    """
    
    def __init__(self, orbit_size: int, num_classes: int, device: Union[str, torch.device]):
        self.orbit_size = orbit_size
        self.num_classes = num_classes
        self.device = device
        
        # Create accuracy meters for each orbit sample
        self.meters = {}
        for orbit_idx in range(orbit_size):
            self.meters[orbit_idx] = Accuracy(
                task="multiclass", 
                num_classes=num_classes
            ).to(device)
    
    def reset(self) -> None:
        """Reset all accuracy meters."""
        for meter in self.meters.values():
            meter.reset()
    
    def update(self, preds: torch.Tensor, gt: torch.Tensor) -> None:
        """
        Update all meters with predictions and ground truth.
        
        Args:
            preds: Predictions tensor of shape (B, O, C) where:
                   B = batch size, O = orbit size, C = number of classes
            gt: Ground truth tensor of shape (B,) - same label for all orbit samples in each batch
        """
        batch_size, orbit_size, num_classes = preds.shape
        
        if orbit_size != self.orbit_size:
            raise ValueError(f"Orbit size ({orbit_size}) must match expected orbit size ({self.orbit_size})")
        
        if num_classes != self.num_classes:
            raise ValueError(f"Number of classes ({num_classes}) must match expected classes ({self.num_classes})")
        
        if gt.shape[0] != batch_size:
            raise ValueError(f"Ground truth batch size ({gt.shape[0]}) must match predictions batch size ({batch_size})")
        
        # Update each orbit sample's meter
        for orbit_idx in range(self.orbit_size):
            orbit_preds = preds[:, orbit_idx, :]  # Shape: (B, C)
            self.meters[orbit_idx].update(orbit_preds, gt)
    
    def compute(self, as_list: bool = False) -> Dict[int, torch.Tensor]:
        """
        Compute accuracy for each orbit sample.
        
        Args:
            as_list: If True, return accuracies as Python lists, otherwise as tensors
            
        Returns:
            Dictionary mapping orbit indices to their computed accuracy values
        """
        return {
            orbit_idx: meter.compute().cpu().numpy().tolist() if as_list else meter.compute()
            for orbit_idx, meter in self.meters.items()
        }
    
    def compute_mean(self) -> torch.Tensor:
        """
        Compute mean accuracy across all orbit samples.
        
        Returns:
            Mean accuracy across all orbit samples
        """
        accuracies = self.compute()
        return torch.stack(list(accuracies.values())).mean()
    
    def compute_std(self) -> torch.Tensor:
        """
        Compute standard deviation of accuracy across all orbit samples.
        
        Returns:
            Standard deviation of accuracy across all orbit samples
        """
        accuracies = self.compute()
        return torch.stack(list(accuracies.values())).std()
    
    def to(self, device: Union[str, torch.device]) -> 'SingleTransformAccuracyMeter':
        """Move all meters to specified device."""
        self.device = device
        for meter in self.meters.values():
            meter.to(device)
        return self
    