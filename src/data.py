import os
from PIL import Image
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Dataset, Sampler
import medmnist

from src.config import config
from src.utils import CircularMask
from src.spaces import PolarTransform

import math
import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm
from einops import rearrange, repeat
from src.transform import orbit_sampling, AffineTransformation
import torchvision
import json
from torchvision.datasets import VisionDataset

import torch
from torch.utils.data import Dataset

from src.transform import (
	AffineTransformation,
	TComposition,
	Resampling,
	get_rotation_param,
	get_scaling_param,
	get_shearing_param,
	get_translation_hor_param,
	get_translation_ver_param,
)


import torch

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from src.config.values import selected as config

def norm(x):
	"""
	Normalize image tensor using ImageNet statistics.
	
	Args:
		x: Image tensor with channel dimension containing 3 channels.
		   Can have arbitrary leading dimensions (..., 3, H, W)
		   Values should be in [0, 1]
		
	Returns:
		Normalized tensor with ImageNet mean and std
	"""
	# Create shape for broadcasting: (..., 3, 1, 1)
	# This works for any number of leading dimensions
	shape = [1] * x.ndim
	shape[-3] = 3  # Set channel dimension to 3
	
	mean = torch.tensor(config.norm_mean).view(shape).to(x.device)
	std = torch.tensor(config.norm_std).view(shape).to(x.device)
	return (x - mean) / std


def denorm(x):
	"""
	Denormalize image tensor using ImageNet statistics.
	
	Args:
		x: Normalized image tensor with channel dimension containing 3 channels.
		   Can have arbitrary leading dimensions (..., 3, H, W)
		
	Returns:
		Denormalized tensor with values approximately in [0, 1]
	"""
	# Create shape for broadcasting: (..., 3, 1, 1)
	# This works for any number of leading dimensions
	shape = [1] * x.ndim
	shape[-3] = 3  # Set channel dimension to 3
	
	mean = torch.tensor(config.norm_mean).view(shape).to(x.device)
	std = torch.tensor(config.norm_std).view(shape).to(x.device)
	return x * std + mean


class IndexedDataset(Dataset):
	def __init__(self, dataset):
		self.dataset = dataset
		self.num_classes = dataset.num_classes

	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, idx):
		batch = self.dataset[idx]
		return (*batch, torch.tensor(idx, dtype=torch.long))


class DeterministicAugmentor:
	def __init__(
		self,
		rotation_domain: float = 30.0,
		scale_domain: float = 0.25,
		shear_domain: float = 0.2,
		translation_domain: float = 0.3,
		fill: float = 0.0,
	):
		self.rotation_domain = rotation_domain
		self.scale_domain = scale_domain
		self.shear_domain = shear_domain
		self.translation_domain = translation_domain
		self.fill = fill

	def _get_params(self, sample_idx: int, seed: int, H: int, W: int) -> dict:
		rng = torch.Generator()
		rng.manual_seed(seed * 1_000_003 + sample_idx)

		def uniform(lo, hi):
			return (torch.rand(1, generator=rng) * (hi - lo) + lo).item()

		shear_deg = math.degrees(self.shear_domain)

		return dict(
			angle=uniform(-self.rotation_domain, self.rotation_domain),
			scale=uniform(1 - self.scale_domain, 1.0),
			shear=[uniform(-shear_deg, shear_deg)],
			translate=[
				0,
				uniform(-self.translation_domain, self.translation_domain) * H,
			],
		)

	def __call__(self, x: torch.Tensor, batch_idx: int, seed: int = 42) -> torch.Tensor:
		imgs = x if x.dim() == 4 else x.unsqueeze(0)
		B, C, H, W = imgs.shape
		batch_size = imgs.shape[0]

		out = torch.stack([
			TF.affine(
				imgs[i],
				**self._get_params(batch_idx * batch_size + i, seed, H, W),
				interpolation=InterpolationMode.BILINEAR,
				fill=self.fill,
			)
			for i in range(B)
		])

		return out.squeeze(0) if x.dim() == 3 else out  

class AugmentedDataset(Dataset):
	def __init__(
		self,
		dataset: Dataset,
		seed: int,
		n_samples: int = 16,
		rotation_domain: float = math.pi,
		scale_domain: float = 0.25,
		shear_domain: float = 0.2,
		translation_domain: float = 0.3,
	):
		self.dataset = dataset
		self.seed = seed
		self.n_samples = n_samples
		self.rotation_domain = rotation_domain
		self.scale_domain = scale_domain
		self.shear_domain = shear_domain
		self.translation_domain = translation_domain

		self._compose = TComposition()
		self._resample = Resampling()
		self._indices = self._sample_indices(len(dataset))

	def _sample_indices(self, n: int) -> torch.Tensor:
		rng = torch.Generator()
		rng.manual_seed(self.seed)
		return torch.randint(0, self.n_samples, (n, 4), generator=rng)

	def _build_transform(self, idx: int) -> torch.Tensor:
		n = self._indices[idx]
		device = torch.device("cpu")

		rotation = get_rotation_param(n[0:1], domain=self.rotation_domain, n_samples=self.n_samples)
		scale = get_scaling_param(n[1:2], domain=self.scale_domain, n_samples=self.n_samples)
		shear = get_shearing_param(n[2:3], domain=self.shear_domain, n_samples=self.n_samples)
		translation = get_translation_hor_param(n[3:4], domain=self.translation_domain, n_samples=self.n_samples)

		T = self._compose(
			translation=translation.to(device),
			scaling=scale.to(device),
			rotation=rotation.to(device),
			shearing=shear[:, 0:1].to(device),
		)
		return T

	def __len__(self) -> int:
		return len(self.dataset)

	def __getitem__(self, idx: int):
		data, target = self.dataset[idx]

		T = self._build_transform(idx)
		x = data if data.dim() == 4 else data.unsqueeze(0)
		x = self._resample(x, T)
		return x.squeeze(0), target
	

class STNWrapper(Dataset):
	def __init__(self, dataset, model, dataset_name, n_test_rotations=8, 
				 variance_threshold=0.01, min_accuracy=0.1, 
				 device='cuda', num_channels=3, cache_dir='./cache',
				 force_recreate=False):
		self.dataset = dataset
		self.model = model
		self.dataset_name = dataset_name
		self.n_test_rotations = n_test_rotations
		self.variance_threshold = variance_threshold
		self.min_accuracy = min_accuracy
		self.device = device
		self.num_channels = num_channels
		self.cache_dir = cache_dir
		self.valid_indices = []
		self._filter_dataset(force_recreate)
		
	def _cache_path(self):
		os.makedirs(self.cache_dir, exist_ok=True)
		return os.path.join(self.cache_dir, f"{self.dataset_name}_indices.json")

	def _load_indices(self):
		path = self._cache_path()
		if os.path.exists(path):
			with open(path, 'r') as f:
				self.valid_indices = json.load(f)
			print(f"Loaded {len(self.valid_indices)} cached indices from {path}")
			return True
		return False

	def _save_indices(self):
		path = self._cache_path()
		with open(path, 'w') as f:
			json.dump(self.valid_indices, f)
		print(f"Saved {len(self.valid_indices)} indices to {path}")
		
	def _is_informative(self, data, target):
		with torch.no_grad():
			data = data.unsqueeze(0).to(self.device)
			
			orbit = orbit_sampling(
				data, 
				AffineTransformation.ROTATION.value,
				n_samples=self.n_test_rotations,
				domain=[[torch.pi]], 
				extend=0
			)[0]
			
			if data.shape[1] == 3 and self.num_channels == 1:
				orbit = torchvision.transforms.functional.rgb_to_grayscale(
					orbit, num_output_channels=1
				)

			logits = self.model(orbit.squeeze(0).squeeze(0))

			is_correct = logits.argmax(dim=-1) == torch.tensor(target).to(logits.device)
			orbit_accuracy = is_correct.float().sum().item() / self.n_test_rotations

			is_alwatys_wrong = orbit_accuracy == 0.
			is_invariant = orbit_accuracy > 0.8

			return not (is_alwatys_wrong or is_invariant)
	
	def _filter_dataset(self, force_recreate=False):
		if not force_recreate and self._load_indices():
			return

		self.model.eval()
		
		excluded_count = 0
		kept_count = 0
		
		pbar = tqdm(range(len(self.dataset)), desc="Filtering dataset")
		
		for idx in pbar:
			data, target = self.dataset[idx]
			is_informative = self._is_informative(data, target)
			
			if is_informative:
				self.valid_indices.append(idx)
				kept_count += 1
			else:
				excluded_count += 1
			
			pbar.set_postfix({
				"excluded": excluded_count,
				"kept": kept_count
			})

		self._save_indices()
		
	def __len__(self):
		return len(self.valid_indices)
	
	def __getitem__(self, idx):
		original_idx = self.valid_indices[idx]
		return self.dataset[original_idx]
	
	@property
	def num_classes(self):
		return self.dataset.num_classes if hasattr(self.dataset, 'num_classes') else None


class AdaptiveNormalize(torch.nn.Module):
	"""Normalize that adapts to input channel count."""
	def __init__(self, mean, std):
		super().__init__()
		self.mean = torch.tensor(mean)
		self.std = torch.tensor(std)
	
	def forward(self, x):
		# Adapt mean/std to match number of channels
		if x.shape[0] == 1:
			mean = self.mean[0:1]
			std = self.std[0:1]
		else:
			mean = self.mean
			std = self.std
		return transforms.functional.normalize(x, mean, std)


def get_transform(split: str = 'train', augment_scale: float = 1.0):
	transform = []

	if config.data.augment is not None and config.data.rotpad:
		rot_pad     = math.ceil(config.data.image_size * (math.sqrt(2) - 1) / 2)
		padded_size = config.data.image_size + 2 * rot_pad
	else:
		rot_pad     = 0
		padded_size = config.data.image_size

	transform += [
		transforms.Resize(
			size=(config.data.image_size, config.data.image_size),
			interpolation=config.data.interpolation_mode,
		)
	]
	if rot_pad > 0:
		transform += [transforms.Pad(rot_pad, fill=0)]

	if split == 'train' and config.data.augment is not None:
		# pre_crop_size now scales off padded_size so the extra border is preserved
		pre_crop_size = int(padded_size * config.data.pre_crop_factor)
		transform += [
			transforms.Resize((pre_crop_size, pre_crop_size), interpolation=InterpolationMode.BICUBIC),
			transforms.RandomHorizontalFlip(),
		]
		if config.data.augment.blur > 0:
			transform += [
				transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))], p=config.data.augment.blur),
				transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=config.data.augment.blur),
			]
		if config.data.augment.pad > 0.:
			transform += [
				transforms.Pad(int(config.data.image_size * config.data.augment.pad), padding_mode=config.data.augment.pad_mode)
			]
		if config.data.augment.rotation + config.data.augment.scaling + config.data.augment.shearing > 0:
			# scaled_rotation    = config.data.augment.rotation    * augment_scale
			# scaled_scaling     = config.data.augment.scaling     * augment_scale
			# scaled_shearing    = config.data.augment.shearing    * augment_scale
			# scaled_translation = config.data.augment.translation * augment_scale

			shear = (180 / torch.pi) * config.data.augment.shearing
			transform += [
				transforms.RandomAffine(
					degrees=(-config.data.augment.rotation, config.data.augment.rotation), 
					scale=(1-config.data.augment.scaling, 1),
					shear=(-shear, shear), 
					translate=(-config.data.augment.translation, config.data.augment.translation),
					interpolation=transforms.InterpolationMode.BILINEAR, 
					fill=config.fill)
			]
		if config.data.augment.color > 0:
			transform += [
				transforms.ColorJitter(config.data.augment.color, config.data.augment.color, config.data.augment.color, config.data.augment.hue)
			]
		if config.data.augment.autoaugm:
			transform += [
				transforms.AutoAugment(interpolation=InterpolationMode.BICUBIC)
			]

	if split == 'train' and config.data.augment is not None:
		transform += [
			transforms.CenterCrop(pre_crop_size),
			transforms.RandomCrop(padded_size),   # crops to padded_size, not image_size
		]

	if config.data.circular_mask:
		transform += [
			CircularMask(fill=config.fill),
		]

	transform += [
		transforms.ToTensor(),
	]

	if split == 'train' and config.data.augment is not None:
		if config.data.augment.erase > 0.:
			transform += [
				transforms.RandomErasing(p=config.data.augment.erase, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
			]

	if 'polar' in config.data.space:
		transform += [
			PolarTransform(log=config.data.space == 'logpolar')
		]

	if config.data.normalize:
		transform += [
			AdaptiveNormalize(config.norm_mean, config.norm_std)
		]

	if config.data.num_channels == 1:
		transform += [
			transforms.Grayscale(1)
		]

	return transforms.Compose(transform)



def get_loader(dataset: str, split: str = 'train', train_at_eval: bool = False):
	transform = get_transform(split)

	if dataset == 'mnist':
		dataset_obj = MNIST(root='./cache', train=split=='train', transform=transform)
	elif dataset == 'fmnist':
		dataset_obj = FashionMNIST(root='./cache', train=split=='train', transform=transform)
	elif dataset == 'imagenet200':
		dataset_obj = ImageNet200(config.local.imagenet200_path, split=='train', transform=transform)
	elif dataset == 'cifar10':
		dataset_obj = CIFAR10(config.local.cifar10_path, split=='train', transform=transform)
	elif dataset == 'stl10':
		dataset_obj = STL10(config.local.stl10_path, split=='train', transform=transform)
	elif dataset == 'eu':
		dataset_obj = EUMoths(config.local.eu_moth_path, split=='train', transform=transform)
	elif dataset == 'ecu':
		dataset_obj = EcuadorMoths(config.local.ecu_moth_path, split=='train', transform=transform)
	elif dataset in medmnist.INFO.keys():
		os.makedirs(config.local.med_mnist_path, exist_ok=True)
		DataClass = getattr(medmnist, medmnist.INFO[dataset]['python_class'])
		dataset_obj = DataClass(split, transform, as_rgb=True, download=config.local.med_mnist_download, root=config.local.med_mnist_path)
		dataset_obj.num_classes = len(medmnist.INFO[dataset]['label'])
	else:
		raise NotImplementedError(f'Dataset {dataset} is not available.')
	
	if split == 'train' and not train_at_eval:
		sampler = RandomSampler(dataset_obj)
	else:  # (train at eval)/val/test
		sampler = SequentialSampler(dataset_obj)

	batch_size = config.batch_size
	# if split == 'test':
	#     batch_size = batch_size // max([
	#         config.EvalRotationConfig.rotation,
	#         config.EvalScalingConfig.scaling,
	#         config.EvalRotoscaleConfig.rotation,
	#         config.EvalRotoscaleConfig.scaling,
	#     ])
		
	# this is required only for orbit prior (target) based training but to reduce clutter
	# we use it consitently; it also does not add any significant runtime overhead
	dataset_obj = IndexedDataset(dataset_obj)
	
	loader = DataLoader(
		dataset_obj, 
		sampler=sampler,
		batch_size=batch_size, 
		num_workers=8, 
		drop_last=config.drop_last, 
		pin_memory=True,
	)
	return loader


class MNIST(torchvision.datasets.MNIST):
	def __init__(self, root, train=True, transform=None):
		super().__init__(root, train=train, transform=transform, download=True)
		self.num_classes = 10

	def __getitem__(self, idx):
		img, label = self.data[idx], int(self.targets[idx])
		img = Image.fromarray(img.numpy()).convert("RGB")
		if self.transform:
			img = self.transform(img)
		return img, label
	

class FashionMNIST(torchvision.datasets.FashionMNIST):
	def __init__(self, root, train=True, transform=None):
		super().__init__(root, train=train, transform=transform, download=True)
		self.num_classes = 10

	def __getitem__(self, idx):
		img, label = self.data[idx], int(self.targets[idx])
		img = Image.fromarray(img.numpy()).convert("RGB")
		if self.transform:
			img = self.transform(img)
		return img, label

	
class CIFAR10(torchvision.datasets.CIFAR10):
	def __init__(self, root, train=True, transform=None):
		super().__init__(root, train=train, transform=transform, download=True)
		self.num_classes = 10

	def __getitem__(self, idx):
		img, label = self.data[idx], int(self.targets[idx])
		img = Image.fromarray(img)  # already HxWx3 uint8
		if self.transform:
			img = self.transform(img)
		return img, label


class STL10(torchvision.datasets.STL10):
	def __init__(self, root, train=True, transform=None):
		split = "train" if train else "test"
		super().__init__(root, split=split, transform=transform, download=True)
		self.num_classes = 10

	def __getitem__(self, idx):
		img, label = self.data[idx], int(self.labels[idx])
		img = Image.fromarray(img.transpose(1, 2, 0))  # CxHxW → HxWxC
		if self.transform:
			img = self.transform(img)
		return img, label
	

class ImageNet200(VisionDataset):
	num_classes = 200

	def __init__(self, root, train=True, transform=None):
		super().__init__(root, transform=transform)
		split = "train" if train else "val"
		self.dataset = torchvision.datasets.ImageFolder(
			os.path.join(root, split)
		)
		self.num_classes = len(self.dataset.classes)

	def __len__(self): return len(self.dataset)

	def __getitem__(self, idx):
		img, label = self.dataset[idx]
		if self.transform:
			img = self.transform(img)
		return img, label
	 

class EcuadorMoths(Dataset):
	"""
	Custom PyTorch Dataset for Ecuador Moths dataset loading images directly from source.
	"""
	def __init__(self, root, train=True, transform=None):
		self.root = root
		self.train = train
		self.transform = transform

		# Paths to the original data files
		img_list_path = os.path.join(root, 'imagelist.txt')
		label_list_path = os.path.join(root, 'labels.txt')
		split_list_path = os.path.join(root, 'tr_ID.txt')

		# Read and filter the data
		self.samples = []
		self.class_names = set()
		with open(img_list_path, 'r') as f_img, \
			 open(label_list_path, 'r') as f_label, \
			 open(split_list_path, 'r') as f_split:

			for img, label, split in zip(f_img, f_label, f_split):
				img_path = img.strip()
				label_val = int(label.strip())
				split_val = int(split.strip())

				# Filter by train/test split
				# split != 0 means training, split == 0 means testing
				if (split_val != 0 and train) or (split_val == 0 and not train):
					full_path = os.path.join(root, img_path)
					self.samples.append((full_path, label_val))
				self.class_names.add((label_val, self.get_class_name(img_path)))

		# Create label mapping to ensure contiguous labels starting from 0
		self.label_mapping = self.create_label_mapping()
		self.class_names = {self.label_mapping[i]: name for i, name in self.class_names}
		self.class_names = [self.class_names[i] for i in sorted(self.class_names)]
		self.num_classes = self.get_num_classes()

	def create_label_mapping(self):
		"""Create mapping from original labels to contiguous labels starting from 0."""
		labels = [label for _, label in self.samples]
		return {old_label: new_label for new_label, old_label in enumerate(sorted(set(labels)))}

	def get_class_name(self, filename):
		name = os.path.splitext(filename)[0]
		return ' '.join(word.capitalize() for word in name.split('/')[0].split('_'))

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, idx):
		img_path, original_label = self.samples[idx]

		# Load and convert image
		try:
			image = Image.open(img_path).convert('RGB')
		except Exception as e:
			print(f"Error loading image {img_path}: {e}")
			# Return a black image as fallback
			image = Image.new('RGB', (224, 224), color='black')

		# Map original label to new label
		label = self.label_mapping[original_label]

		if self.transform:
			image = self.transform(image)

		return image, label

	def get_num_classes(self):
		return len(self.label_mapping)


class EUMoths(Dataset):
	"""
	Custom PyTorch Dataset for EU Moths dataset loading images directly from source.
	"""
	def __init__(self, root, train=True, transform=None):
		self.root = root
		self.train = train
		self.transform = transform

		# Paths to the original data files
		img_list_path = os.path.join(root, 'images.txt')
		label_list_path = os.path.join(root, 'labels.txt')
		split_list_path = os.path.join(root, 'tr_ID.txt')

		# Files to exclude
		exclude_files = [
			"gwk19august2014_176_pareulype_berberea.jpg",
			"gwk28märz2016_069_biston_strataria.jpg",
			"gwk19september2014_316_c_atocala_nupta.jpg"
		]

		# Read and filter the data
		self.samples = []
		with open(img_list_path, 'r') as f_img, \
			 open(label_list_path, 'r') as f_label, \
			 open(split_list_path, 'r') as f_split:

			for img, label, split in zip(f_img, f_label, f_split):
				img_path = img.strip().split()[1]  # Extract filename from second column
				label_val = int(label.strip())
				split_val = int(split.strip())

				# Skip excluded files
				if os.path.basename(img_path) in exclude_files:
					continue

				# Filter by train/test split
				# split != 0 means training, split == 0 means testing
				if (split_val != 0 and train) or (split_val == 0 and not train):
					full_path = os.path.join(root, 'images', img_path)
					self.samples.append((full_path, label_val))

		# Create label mapping to ensure contiguous labels starting from 0
		self.label_mapping = self.create_label_mapping()

		self.num_classes = self.get_num_classes()

	def create_label_mapping(self):
		"""Create mapping from original labels to contiguous labels starting from 0."""
		labels = [label for _, label in self.samples]
		unique_labels = sorted(set(labels))
		return {old_label: new_label for new_label, old_label in enumerate(unique_labels)}

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, idx):
		img_path, original_label = self.samples[idx]

		# Load and convert image
		try:
			image = Image.open(img_path).convert('RGB')
		except Exception as e:
			print(f"Error loading image {img_path}: {e}")
			# Return a black image as fallback
			image = Image.new('RGB', (224, 224), color='black')

		# Map original label to new label
		label = self.label_mapping[original_label]

		if self.transform:
			image = self.transform(image)

		return image, label

	def get_num_classes(self):
		return len(self.label_mapping)


class EcuadorMoths(Dataset):
	"""
	Custom PyTorch Dataset for Ecuador Moths dataset loading images directly from source.
	"""
	def __init__(self, root, train=True, transform=None):
		self.root = root
		self.train = train
		self.transform = transform

		# Paths to the original data files
		img_list_path = os.path.join(root, 'imagelist.txt')
		label_list_path = os.path.join(root, 'labels.txt')
		split_list_path = os.path.join(root, 'tr_ID.txt')

		# Read and filter the data
		self.samples = []
		self.class_names = set()
		with open(img_list_path, 'r') as f_img, \
			 open(label_list_path, 'r') as f_label, \
			 open(split_list_path, 'r') as f_split:

			for img, label, split in zip(f_img, f_label, f_split):
				img_path = img.strip()
				label_val = int(label.strip())
				split_val = int(split.strip())

				# Filter by train/test split
				# split != 0 means training, split == 0 means testing
				if (split_val != 0 and train) or (split_val == 0 and not train):
					full_path = os.path.join(root, img_path)
					self.samples.append((full_path, label_val))
				self.class_names.add((label_val, self.get_class_name(img_path)))

		# Create label mapping to ensure contiguous labels starting from 0
		self.label_mapping = self.create_label_mapping()
		self.class_names = {self.label_mapping[i]: name for i, name in self.class_names}
		self.class_names = [self.class_names[i] for i in sorted(self.class_names)]
		self.num_classes = self.get_num_classes()

	def create_label_mapping(self):
		"""Create mapping from original labels to contiguous labels starting from 0."""
		labels = [label for _, label in self.samples]
		return {old_label: new_label for new_label, old_label in enumerate(sorted(set(labels)))}

	def get_class_name(self, filename):
		name = os.path.splitext(filename)[0]
		return ' '.join(word.capitalize() for word in name.split('/')[0].split('_'))

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, idx):
		img_path, original_label = self.samples[idx]

		# Load and convert image
		try:
			image = Image.open(img_path).convert('RGB')
		except Exception as e:
			print(f"Error loading image {img_path}: {e}")
			# Return a black image as fallback
			image = Image.new('RGB', (224, 224), color='black')

		# Map original label to new label
		label = self.label_mapping[original_label]

		if self.transform:
			image = self.transform(image)

		return image, label

	def get_num_classes(self):
		return len(self.label_mapping)
