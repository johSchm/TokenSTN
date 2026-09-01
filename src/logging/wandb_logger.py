import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
import numpy as np
import os
import time
from collections import defaultdict
import wandb
from PIL import Image, UnidentifiedImageError
from torch import Tensor
from box import Box
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from typing import Union, List
from src.logging.base import ExperimentLogger, StringLogType
from matplotlib.figure import Figure


def fetch_config(project: str, run_name: str, entity: str = None) -> Union[Box, None]:
	api = wandb.Api()
	path = f"{entity}/{project}" if entity else project
	runs = api.runs(path, filters={"display_name": run_name})

	matches = [r for r in runs if r.name == run_name]
	if not matches:
		print(f'No {project}/{run_name} matches.')
		return None

	run = matches[-1]

	# run.config is a dict; strip W&B's "desc"/"value" wrapping if present
	raw = dict(run.config)
	cleaned = {
		k: (v['value'] if isinstance(v, dict) and set(v.keys()) <= {'desc', 'value'} else v)
		for k, v in raw.items()
	}

	return Box(cleaned, box_dots=True)

	
def get_id_ood(dataset, run, take_max=False):
	accs = []
	fetchable = True
	i = 0
	while fetchable:
		acc = fetch(dataset, run_name=run, metric=f"acc_per_transform/test/orbit_{i}", take_max=take_max)
		if acc is None:
			fetchable = False
			continue
		i = i + 1
		accs.append(acc)
	if len(accs) == 0:
		return {'id': None, 'ood': None}
	return {'id': accs[len(accs)//2], 'ood': np.mean(accs)}


def fetch(project: str, metric: str, run_name: str = None, run_id: str = None, entity: str = None, 
		  return_sequence: bool = False, take_max: bool = False) -> Union[float, List[float], None]:
	if not run_name and not run_id:
		raise ValueError("Either run_name or run_id must be provided.")

	api = wandb.Api()
	path = f"{entity}/{project}" if entity else project

	if run_id:
		run_path = f"{path}/{run_id}"
		try:
			run = api.run(run_path)
		except Exception:
			print(f"No run found at path '{run_path}'.")
			return None
	else:
		runs = api.runs(path, filters={"display_name": run_name})
		matches = [r for r in runs if r.name == run_name]
		if not matches:
			print(f'No {project}/{run_name} matches.')
			return None
		run = matches[-1]

	# Use scan_history for full sequences to avoid W&B's default 500-point downsampling
	# scan_history is also needed when reducing across all logged values (take_max),
	# since run.history() downsamples by default and could miss the true maximum.
	if return_sequence or take_max:
		history = run.scan_history(keys=[metric])
	else:
		history = run.history(keys=[metric], pandas=False)

	label = run_id or run_name
	values = [row[metric] for row in history if metric in row and row[metric] is not None]

	if not values:
		print(f'No {project}/{label} values for metric "{metric}".')
		return None

	if return_sequence:
		return values
	return max(values) if take_max else values[-1]


def _cfg_to_dict(cfg) -> dict:
	if isinstance(cfg, Box):
		return _cfg_to_dict(cfg.to_dict())
	if isinstance(cfg, dict):
		return {k: _cfg_to_dict(v) for k, v in cfg.items()}
	if isinstance(cfg, (list, tuple)):
		return [_cfg_to_dict(v) for v in cfg]
	return cfg


def has_trainable_params(model):
	try:
		# return any(p.requires_grad for p in model.parameters())
		return model.parameters()
	except (AttributeError, TypeError):
		return False
	

def safe_log(calls):
	for f in calls:
		try:
			f()
		except Exception:
			import traceback
			traceback.print_exc()


class WandbLogger(ExperimentLogger):
    def __init__(self, enabled: bool = True, project: str = "saccader",
                 name: str = None, group=None,
                 base_config=None, mod_config=None,
                 backbone_config=None, eval_config=None, resume_id=None,
                 **kwargs):
        super().__init__()
        self.enabled = enabled
        self._buffer: dict[int, dict] = defaultdict(dict)
        self._wall_start = time.perf_counter()

        if self.enabled:
            config = {
                **({"base":     _cfg_to_dict(base_config)}     if base_config     is not None else {}),
                **({"module":   _cfg_to_dict(mod_config)}      if mod_config      is not None else {}),
                **({"backbone": _cfg_to_dict(backbone_config)} if backbone_config is not None else {}),
                **({"eval":     _cfg_to_dict(eval_config)}     if eval_config     is not None else {}),
            }
            wandb.init(project=project, name=name,
                       config=config, group=group,
                       id=resume_id, resume="must" if resume_id else None, **kwargs)
            self.start_step = wandb.run.step if resume_id else 0
        else:
            self.start_step = 0

        self._step = self.start_step

    def _store(self, metrics: dict, step: int):
        self._buffer[step].update(metrics)
        self._step = max(self._step, step)

    def log(self, metrics: dict, step: int):
        if self.enabled:
            self._store(metrics, step)

    def log_string(self, key: str, value: str, type: StringLogType) -> None:
        if not self.enabled:
            return
        if type is StringLogType.TAG:
            wandb.run.summary[key] = value
        else:
            wandb.config.update({key: value}, allow_val_change=True)

    def log_figure(self, fig: Figure, name: str) -> None:
        if not self.enabled:
            return
        self._store({name: wandb.Image(fig)}, self._step)

    def log_number(self, key: str, value: int | float, step: int | None = None) -> None:
        if not self.enabled:
            return
        self._store({key: value}, self._step if step is None else step)

    def log_file(self, file_path: str) -> None:
        if self.enabled:
            wandb.save(file_path)

    def flush(self) -> None:
        if not self.enabled:
            return
        for step in sorted(self._buffer):
            wandb.log(self._buffer[step], step=step)
        self._buffer.clear()

    def close(self, e: BaseException | None = None) -> None:
        if self.enabled:
            self.flush()
            wandb.finish(exit_code=1 if e is not None else 0)

    def log_order(self, models: dict[str, nn.Module], step: int):
        if not self.enabled:
            return
        for name, model in models.items():
            if model is None:
                continue
            order = getattr(model, 'order', None)
            if isinstance(order, dict):
                self._store({f"model/order/{name}/{k}": v for k, v in order.items()}, step)
            elif isinstance(order, (int, float)):
                self._store({f"model/order/{name}": order}, step)
            else:
                self._store({f"model/order/{name}": 1}, step)

    def log_num_parameters(self, models: dict[str, nn.Module], step: int):
        if not self.enabled:
            return
        total = 0
        metrics = {}
        for name, model in models.items():
            if model is None:
                continue
            n = sum(p.numel() for p in model.parameters() if p.requires_grad) if has_trainable_params(model) else 0
            metrics[f"model/num_params/{name}"] = n
            total += n
        metrics["model/num_params/total"] = total
        self._store(metrics, step)

    def log_losses(self, losses: dict[str, Tensor | float], step: int):
        self.log({f"loss/{k}": v.item() if isinstance(v, Tensor) else v
                  for k, v in losses.items()}, step)

    def log_accuracy(self, acc_meter, step: int, split: str = "train"):
        if not self.enabled:
            return

        if hasattr(acc_meter, "compute_mean"):
            per_transform = acc_meter.compute()

            per_transform_scalars = {}
            for key, val in per_transform.items():
                label = f"orbit_{key}" if isinstance(key, int) else "_".join(f"{v:.3f}" for v in key)
                per_transform_scalars[f"acc_per_transform/{split}/{label}"] = val.item() * 100.

            mean_acc = acc_meter.compute_mean().item() * 100.
            self._store({f"acc/{split}": mean_acc, **per_transform_scalars}, step)

            best_key = f"best_acc/{split}"
            if mean_acc > wandb.run.summary.get(best_key, 0.0):
                wandb.run.summary[best_key] = mean_acc
        else:
            acc_val = acc_meter.compute().item() if hasattr(acc_meter, 'compute') else acc_meter.avg
            acc_val = acc_val * 100.
            self._store({f"acc/{split}": acc_val}, step)
            best_key = f"best_acc/{split}"
            if acc_val > wandb.run.summary.get(best_key, 0.0):
                wandb.run.summary[best_key] = acc_val

    def log_lr(self, optimizer: torch.optim.Optimizer, step: int):
        self.log({f"lr/group_{i}": pg["lr"]
                  for i, pg in enumerate(optimizer.param_groups)}, step)

    def log_gradient_norms(self, model: nn.Module, step: int):
        if not self.enabled:
            return
        per_layer = {f"grad_norm/{n}": p.grad.detach().norm().item()
                     for n, p in model.named_parameters() if p.grad is not None}
        total = sum(v ** 2 for v in per_layer.values()) ** 0.5
        self._store({"grad_norm/total": total, **per_layer}, step)

    def log_weights(self, model: nn.Module, step: int):
        if not self.enabled:
            return
        metrics = {}
        for name, param in model.named_parameters():
            d = param.detach()
            metrics[f"weights/{name}/norm"] = d.norm().item()
            metrics[f"weights/{name}/mean"] = d.mean().item()
            metrics[f"weights/{name}/std"]  = d.std().item() if d.numel() > 1 else 0.0
            if param.grad is not None:
                metrics[f"grad/{name}/norm"] = param.grad.detach().norm().item()
        self._store(metrics, step)

    def log_flops(self, models: dict[str, nn.Module], step: int, split: str, input_shape: tuple, **kwargs):
        if not self.enabled:
            return

        def get_flops(model: nn.Module) -> int:
            if hasattr(model, 'count_flops'):
                return model.count_flops()
            elif hasattr(model, 'flops'):
                return model.flops()
            else:
                from fvcore.nn import FlopCountAnalysis
                device = next(model.parameters()).device
                sample_input = torch.zeros(1, *input_shape, device=device)
                flops = FlopCountAnalysis(model, sample_input)
                flops.unsupported_ops_warnings(False)
                return flops.total()

        metrics = {}
        total_flops = 0

        for name, model in models.items():
            if model is None:
                continue
            if not has_trainable_params(model):
                flops = 0
            else:
                flops = get_flops(model)
            metrics[f'{split}/flops/{name}'] = flops
            total_flops += flops

        metrics[f'{split}/flops/total'] = total_flops
        self._store(metrics, step)

    def log_peak_memory(self, step: int, device: torch.device = None, split: str = 'train'):
        if not self.enabled or not torch.cuda.is_available():
            return
        device = device or torch.device("cuda")
        self._store({
            f'{split}/mem/peak_allocated_mb': torch.cuda.max_memory_allocated(device) / 1024 ** 2,
            f'{split}/mem/peak_reserved_mb':  torch.cuda.max_memory_reserved(device)  / 1024 ** 2,
        }, step)
        torch.cuda.reset_peak_memory_stats(device)

    def log_runtime(self, batch_times: list, step: int, split: str, duration: float = None):
        if not self.enabled:
            return

        elapsed = duration if duration is not None else time.perf_counter() - self._wall_start

        metrics = {
            f'{split}/runtime/walltime_sec': elapsed,
            f'{split}/runtime/walltime_min': elapsed / 60.0,
        }

        if batch_times:
            times = torch.tensor(batch_times, dtype=torch.float32)
            metrics[f'{split}/runtime/batch_mean_ms'] = times.mean().item() * 1000
            metrics[f'{split}/runtime/batch_std_ms'] = times.std().item() * 1000

        self._store(metrics, step)

    def log_plot(self, key: str, path: str, step: int):
        if not self.enabled or not os.path.exists(path):
            return
        try:
            with Image.open(path) as img:
                img.load()
                self._store({key: wandb.Image(img.copy())}, step)
        except (UnidentifiedImageError, OSError) as e:
            print(f"WandbLogger: Skipping plot {path} due to error: {e}")
            return

    def log_tparams(self, tparams: dict[str | None],
                    step: int, split: str = "train") -> None:
        if not self.enabled:
            return

        metrics = {}
        for name, tp in tparams.items():
            if tp is None:
                continue
            for f in ("value", "mean", "a", "b"):
                t = getattr(tp, f, None)
                if t is None:
                    continue
                v = t.detach().mean(0).float().cpu().flatten()
                if v.numel() == 0 or not torch.isfinite(v).any():
                    continue
                metrics[f"tparam/{split}/{name}/{f}"] = wandb.Histogram(v.numpy())

            # rotation `value` is (cos, sin); the angle is what you actually want to see
            if name == "rotation" and tp.value is not None and tp.value.shape[-1] == 2:
                ang = torch.atan2(tp.value[..., 1], tp.value[..., 0]) \
                        .detach().float().cpu().flatten()
                metrics[f"tparam/{split}/{name}/angle"] = wandb.Histogram(ang.numpy())

        if metrics:
            self._store(metrics, step)

    def summary(self, key: str, value):
        if self.enabled:
            wandb.run.summary[key] = value

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(exc)