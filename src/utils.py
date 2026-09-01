import torch
import os
import math
import random
import numpy as np
from torchvision.transforms.functional import to_pil_image, to_tensor
from PIL import Image
from timm.utils import adaptive_clip_grad
from torch import optim
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR
from src.config import config


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def get_kl_weight(epoch, start_epoch=0, warm_up_epochs=10, max_beta=0.1):
	if epoch < start_epoch:
		return 0.0
	if epoch >= start_epoch + warm_up_epochs:
		return max_beta
	# Linear ramp
	return max_beta * ((epoch - start_epoch) / warm_up_epochs)


class NativeScalerWithGradNormCount:
	state_dict_key = "amp_scaler"

	def __init__(self, enabled=True):
		"""
		Args:
			enabled: Whether to use AMP scaling. Set to False for non-AMP training.
		"""
		self._scaler = torch.amp.GradScaler(enabled=enabled)
		self._enabled = enabled

	def __call__(self, loss, optimizer, clip_grad=None, parameters=None, 
			  create_graph=False, update_grad=True, use_adaptive_clip=False, 
			  adaptive_clip_factor=0.01, adaptive_clip_eps=1e-3):
		"""
		Args:
			loss: Loss tensor to backward
			optimizer: Optimizer to step
			clip_grad: Maximum gradient norm for standard clipping (mutually exclusive with use_adaptive_clip)
			parameters: Model parameters
			create_graph: Whether to create computation graph for backward
			update_grad: Whether to actually step the optimizer
			use_adaptive_clip: Whether to use adaptive gradient clipping (for BN-free networks)
			adaptive_clip_factor: Lambda parameter for adaptive clipping
			adaptive_clip_eps: Epsilon for adaptive clipping
		"""
		# loss.backward(create_graph=create_graph)
		# if update_grad:
		# 	if clip_grad is not None:
		# 		torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
		# 	optimizer.step()
		# optimizer.zero_grad()
		# return None
		if self._enabled:
			self._scaler.scale(loss).backward(create_graph=create_graph)
		else:
			loss.backward()
		if update_grad:
			self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
			
			if use_adaptive_clip:
				norm = adaptive_clip_grad(
					parameters, 
					clip_factor=adaptive_clip_factor,
					eps=adaptive_clip_eps,
					norm_type=2.0
				)
			elif clip_grad is not None:
				# Standard gradient clipping
				norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
			else:
				# Just compute norm without clipping
				norm = ampscaler_get_grad_norm(parameters) if parameters is not None else None
			
			# Handle both AMP and non-AMP cases
			if self._enabled:
				self._scaler.step(optimizer)
				self._scaler.update()
			else:
				# Direct optimizer step when AMP is disabled
				optimizer.step()
		else:
			norm = None
		optimizer.zero_grad()
		return norm

	def state_dict(self):
		return self._scaler.state_dict()

	def load_state_dict(self, state_dict):
		self._scaler.load_state_dict(state_dict)
		 

def ampscaler_get_grad_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
	if isinstance(parameters, torch.Tensor):
		parameters = [parameters]
	parameters = [p for p in parameters if p.grad is not None]
	norm_type = float(norm_type)
	if len(parameters) == 0:
		return torch.tensor(0.)
	device = parameters[0].grad.device
	if norm_type == math.inf:
		total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
	else:
		total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(),
														norm_type).to(device) for p in parameters]), norm_type)
	return total_norm


def parse_optimizer(parameters):
	if config.optimizer.name == 'AdamW':
		optimizer = optim.AdamW(
			filter(lambda p: p.requires_grad, parameters),
			lr=config.optimizer.lr,
			weight_decay=config.optimizer.weight_decay,
			betas=config.optimizer.betas,
			eps=config.optimizer.eps 
		)
	elif config.optimizer.name == 'SGD':
		optimizer = optim.SGD(
			filter(lambda p: p.requires_grad, parameters),
			lr=config.optimizer.lr,
			weight_decay=config.optimizer.weight_decay,
		)
	else:
		raise NotImplementedError
	return optimizer


def build_scheduler(optimizer, step_per_epoch):
	num_steps = int(config.training.num_epochs * step_per_epoch)
	warmup_steps = int(config.scheduler.warmup_epochs * step_per_epoch)
	
	lr_min = config.scheduler.lr_min
	warmup_lr = config.scheduler.warmup_lr
	
	scheduler = None
	
	if config.scheduler.name == 'cosine':
		scheduler = CosineLRScheduler(
			optimizer,
			t_initial=num_steps,
			lr_min=lr_min,
			warmup_lr_init=warmup_lr,
			warmup_t=warmup_steps,
			warmup_prefix=True,
			cycle_limit=1,
			t_in_epochs=False,
		)
	
	elif config.scheduler.name == 'cosine_restarts':
		T_0 = config.scheduler.T_0
		T_mult = config.scheduler.T_mult
		
		t_initial = T_0 * step_per_epoch
		
		scheduler = CosineLRScheduler(
			optimizer,
			t_initial=t_initial,
			lr_min=lr_min,
			warmup_lr_init=warmup_lr,
			warmup_t=warmup_steps,
			warmup_prefix=True,
			cycle_limit=config.training.num_epochs // T_0 + 1,
			cycle_decay=config.scheduler.cycle_decay,
			cycle_mul=T_mult,
			t_in_epochs=False,
		)
	
	elif config.scheduler.name == 'linear':
		def linear_schedule_with_warmup(step):
			if step < warmup_steps:
				return warmup_lr / config.optimizer.lr + (1.0 - warmup_lr / config.optimizer.lr) * step / warmup_steps
			else:
				progress = (step - warmup_steps) / (num_steps - warmup_steps)
				return max(lr_min / config.optimizer.lr, 1.0 - progress * (1.0 - lr_min / config.optimizer.lr))
		
		scheduler = LambdaLR(optimizer, lr_lambda=linear_schedule_with_warmup)
	
	elif config.scheduler.name == 'medmnist':
		gamma = 0.1
		milestones = [int(0.5 * config.training.num_epochs), 
					  int(0.75 * config.training.num_epochs)]
		scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
	
	return scheduler


def fix_seed(seed: int = 42):
    # Python random
    random.seed(seed)
    # NumPy random
    np.random.seed(seed)
    # PyTorch random
    torch.manual_seed(seed)
    # PyTorch CUDA random (if using GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save(
	ckpt_folder: str,
	epoch: int,
	optimizer,
	acc: float = None,
	norm: float = None,
	model=None
):
	os.makedirs(ckpt_folder, exist_ok=True)
	
	if model is None:
		return
	
	if model.base is not None:
		torch.save({
			'model_state_dict': model.base.state_dict(),
			'optimizer_state_dict': optimizer.state_dict(),
			'epoch': epoch,
			'val_acc': acc,
			'val_norm': norm,
		}, os.path.join(ckpt_folder, f"base.pth"))

	if model.module is not None:
		torch.save({
			'model_state_dict': model.module.state_dict(),
			'optimizer_state_dict': optimizer.state_dict(),
			'epoch': epoch,
			'val_acc': acc,
			'val_norm': norm,
		}, os.path.join(ckpt_folder, f"module.pth"))

	print('Saved Checkpoint.')


def prepare_batch(batch, device: str = 'cpu', target_len: int = 2):
	if isinstance(batch, (list, tuple)):
		batch = [e.to(device, non_blocking=True).contiguous() for e in batch]
	else:
		batch = [batch.to(device, non_blocking=True).contiguous()]
	if len(batch) < target_len:
		batch = batch + [None for _ in range(target_len - len(batch))]
	return batch


def get_num_classes(dataset):
	if hasattr(dataset, 'num_classes'):
		return dataset.num_classes
	raise NotImplementedError


class CircularMask:
	"""Apply a circular mask to an image, filling the area outside the circle with a specified value.
	
	Args:
		fill (float or tuple): Value to fill the masked area with. 
							  For PIL images, use int (0-255) or tuple of ints for RGB.
							  For tensors, use float (0.0-1.0) or tensor. Default: 0.0
		
	Note:
		- Input can be PIL Image or torch.Tensor with shape (C, H, W) or (B, C, H, W)
		- The circular mask is centered and uses the maximum possible radius that fits in the image
		- Returns the same type as input (PIL -> PIL, Tensor -> Tensor)
	"""
	
	def __init__(self, enabled=False, fill=0.0):
		super().__init__()
		self.enabled = enabled
		self.fill = fill
	
	def __call__(self, image):
		"""
		Args:
			image (PIL.Image or torch.Tensor): Input image
			
		Returns:
			PIL.Image or torch.Tensor: Image with circular mask applied (same type as input)
		"""
		if not self.enabled:
			return image
		# Handle PIL Image input
		if isinstance(image, Image.Image):
			return self._apply_to_pil(image)
		elif isinstance(image, torch.Tensor):
			return self._apply_to_tensor(image)
		else:
			raise TypeError("Input should be a PIL Image or torch.Tensor")
	
	def _apply_to_pil(self, pil_image):
		"""Apply circular mask to PIL Image"""
		# Convert to tensor for processing
		tensor_image = to_tensor(pil_image)
		
		# Apply mask to tensor
		masked_tensor = self._apply_mask(tensor_image, fill_for_tensor=True)
		
		# Convert back to PIL
		return to_pil_image(masked_tensor)
	
	def _apply_to_tensor(self, image):
		"""Apply circular mask to tensor"""
		# Work with a copy to avoid modifying the original
		image = image.clone()
		return self._apply_mask(image, fill_for_tensor=False)
	
	def _apply_mask(self, image, fill_for_tensor=False):
		"""Apply the circular mask to a tensor image"""
		image_size = image.shape[-1]
		center = (image_size // 2, image_size // 2)
		radius = min(center[0], center[1], image_size - center[0], image_size - center[1])
			
		Y, X = np.ogrid[:image_size, :image_size]
		dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
		mask = dist_from_center > radius
		
		if image.ndim == 3:  # Single image (C, H, W)
			mask = torch.tensor(mask, device=image.device)[None, ...].repeat(image.shape[0], 1, 1)
		else:  # Batch (B, C, H, W)
			b, c = image.shape[0], image.shape[1]
			mask = torch.tensor(mask, device=image.device)[None, None, ...].repeat(b, c, 1, 1)

		# Handle different fill types
		fill_value = self.fill
		if fill_for_tensor and isinstance(self.fill, (int, float)):
			# When converting from PIL, normalize fill value from 0-255 to 0-1 range
			if isinstance(self.fill, int) and self.fill > 1:
				fill_value = self.fill / 255.0
		elif fill_for_tensor and isinstance(self.fill, (tuple, list)):
			# Convert RGB tuple from 0-255 to 0-1 range
			fill_value = torch.tensor([f / 255.0 for f in self.fill], device=image.device)

		if isinstance(fill_value, torch.Tensor):
			if image.ndim == 3 and fill_value.ndim == 1:  # fill shape (C,), image shape (C, H, W)
				for c in range(image.shape[0]):
					image[c][mask[c]] = fill_value[c]
			elif image.ndim == 4 and fill_value.shape == (1, 3, 1, 1):  # batch case
				image[mask] = fill_value.expand_as(image)[mask]
			else:
				image[mask] = fill_value
		else:
			image[mask] = fill_value
			
		return image
	
	def __repr__(self):
		return f"{self.__class__.__name__}(fill={self.fill})"

