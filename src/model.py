import os
import torch
import torch.nn as nn
import timm
from MedViT.model import MedViT_small, MedViT_base, MedViT_large

from src.config import config


def create_medvit_model(model_name, num_classes):
	model_name_lower = model_name.lower()

	medvit_model_map = {
		'medvit_small': MedViT_small,
		'medvit_base': MedViT_base,
		'medvit_large': MedViT_large,
	}

	return medvit_model_map[model_name_lower](num_classes=num_classes)


class PartiallyFrozenModel(nn.Module):
    """Wraps *base* and freezes the first ``freeze_fraction`` of its immediate
    child layers (by position in ``named_children()``).

    Frozen layers are always held in **eval** mode regardless of what is passed
    to ``.train()`` — this keeps BatchNorm running-stats and Dropout behaviour
    intact for the frozen trunk.  Non-frozen layers follow the requested mode
    normally.

    Parameters
    ----------
    base:
        The model to wrap.  Must have at least one named child.
    freeze_fraction:
        Fraction in ``[0, 1]``.  ``0.0`` freezes nothing; ``1.0`` freezes
        every layer (pure feature-extraction / eval mode).
    """

    def __init__(self, base: nn.Module, freeze_fraction: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= freeze_fraction <= 1.0:
            raise ValueError(
                f"freeze_fraction must be in [0, 1], got {freeze_fraction}"
            )

        self.base = base
        children = list(base.named_children())

        if not children:
            raise ValueError(
                "base model has no named children — cannot freeze by layer"
            )

        n_freeze = round(len(children) * freeze_fraction)
        self._frozen_names    = frozenset(name for name, _ in children[:n_freeze])
        self._trainable_names = frozenset(name for name, _ in children[n_freeze:])
        for name, module in base.named_children():
            if name in self._frozen_names:
                for p in module.parameters():
                    p.requires_grad_(False)

    def forward(self, x):
        return self.base(x)

    def train(self, mode: bool = True) -> "PartiallyFrozenModel":
        # Set own flag (don't call super().train() — it would recurse into all
        # children and undo our per-layer override).
        self.training      = mode
        self.base.training = mode
        for name, module in self.base.named_children():
            if name in self._frozen_names:
                module.eval()
            else:
                module.train(mode)
        return self

    def eval(self) -> "PartiallyFrozenModel":
        return self.train(False)

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        return self.base.state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self.base.load_state_dict(state_dict, strict=strict, assign=assign)


def build_base(model_name: str,
			   num_classes: int,
			   device: str = 'cpu',
			   pretrained: bool = True) -> nn.Module:
	model_name_lower = model_name.lower()
	
	if model_name_lower == 'equiv':
		# from canprior.resnet import resnet18
		# model = resnet18(num_classes=num_classes, order={'rotation': 4, 'scaling': 2})
		from canprior.sim2 import SIM2GCNN
		model = SIM2GCNN(num_classes=num_classes)
		return model.to(device)

	timm_model_map = {

		# ── ResNet ──────────────────────────────────────────────────────────────
		'resnet18':             'resnet18',
		'resnet34':             'resnet34',
		'resnet50':             'resnet50',
		'resnet101':            'resnet101',
		'resnet152':            'resnet152',
		'resnext50':            'resnext50_32x4d',
		'resnext101':           'resnext101_32x8d',
		'wide_resnet50':        'wide_resnet50_2',
		'wide_resnet101':       'wide_resnet101_2',

		# ── Vision Transformer ──────────────────────────────────────────────────
		# augreg = AugReg paper; pretrained in21k → ft in1k
		'vit_b8_224':           'vit_base_patch8_224.augreg_in21k_ft_in1k',
		'vit_b16_224':          'vit_base_patch16_224.augreg_in21k_ft_in1k',
		'vit_b32_224':          'vit_base_patch32_224.augreg_in21k_ft_in1k',
		'vit_b16_384':          'vit_base_patch16_384.augreg_in21k_ft_in1k',
		'vit_l16_224':          'vit_large_patch16_224.augreg_in21k_ft_in1k',
		'vit_l16_384':          'vit_large_patch16_384.augreg_in21k_ft_in1k',
		'vit_h14_224':          'vit_huge_patch14_224.orig_in21k',           # no in1k ft available

		# ── DeiT-III ────────────────────────────────────────────────────────────
		# fb_in22k_ft_in1k available for all sizes + 384 up-res variants
		'deit3_224_small':      'deit3_small_patch16_224.fb_in22k_ft_in1k',
		'deit3_224_base':       'deit3_base_patch16_224.fb_in22k_ft_in1k',
		'deit3_224_large':      'deit3_large_patch16_224.fb_in22k_ft_in1k',
		'deit3_224_huge':       'deit3_huge_patch14_224.fb_in22k_ft_in1k',
		'deit3_384_small':      'deit3_small_patch16_384.fb_in22k_ft_in1k',
		'deit3_384_base':       'deit3_base_patch16_384.fb_in22k_ft_in1k',
		'deit3_384_large':      'deit3_large_patch16_384.fb_in22k_ft_in1k',

		# ── Swin Transformer v1 ─────────────────────────────────────────────────
		# tiny has no ms_in22k release; small/base/large do
		'swin_224_tiny':        'swin_tiny_patch4_window7_224',                   # in1k only
		'swin_224_small':       'swin_small_patch4_window7_224.ms_in22k_ft_in1k',
		'swin_224_base':        'swin_base_patch4_window7_224.ms_in22k_ft_in1k',
		'swin_224_large':       'swin_large_patch4_window7_224.ms_in22k_ft_in1k',
		'swin_384_base':        'swin_base_patch4_window12_384.ms_in22k_ft_in1k',
		'swin_384_large':       'swin_large_patch4_window12_384.ms_in22k_ft_in1k',

		# ── Swin Transformer v2 ─────────────────────────────────────────────────
		# 256 variants: tiny/small have no ms_in22k release, base does
		'swin2_256_tiny':       'swinv2_tiny_window16_256',                        # in1k only
		'swin2_256_small':      'swinv2_small_window16_256',                       # in1k only
		'swin2_256_base':       'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',
		# 384 variants: in22k pretrain → 192→384 transfer fine-tune
		'swin2_384_base':       'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k',
		'swin2_384_large':      'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k',

		# ── ConvNeXt v1 ─────────────────────────────────────────────────────────
		'convnext_224_tiny':    'convnext_tiny.fb_in22k_ft_in1k',
		'convnext_224_small':   'convnext_small.fb_in22k_ft_in1k',
		'convnext_224_base':    'convnext_base.fb_in22k_ft_in1k',
		'convnext_224_large':   'convnext_large.fb_in22k_ft_in1k',
		'convnext_224_xlarge':  'convnext_xlarge.fb_in22k_ft_in1k',
		'convnext_384_base':    'convnext_base.fb_in22k_ft_in1k_384',
		'convnext_384_large':   'convnext_large.fb_in22k_ft_in1k_384',
		'convnext_384_xlarge':  'convnext_xlarge.fb_in22k_ft_in1k_384',

		# ── ConvNeXt v2 ─────────────────────────────────────────────────────────
		# fcmae pretrain → in22k ft → in1k ft; small has no in22k release
		'convnext2_224_tiny':   'convnextv2_tiny.fcmae_ft_in22k_in1k',
		'convnext2_224_base':   'convnextv2_base.fcmae_ft_in22k_in1k',
		'convnext2_224_large':  'convnextv2_large.fcmae_ft_in22k_in1k',
		'convnext2_384_base':   'convnextv2_base.fcmae_ft_in22k_in1k_384',
		'convnext2_384_large':  'convnextv2_large.fcmae_ft_in22k_in1k_384',
		'convnext2_512_huge':   'convnextv2_huge.fcmae_ft_in22k_in1k_512',

		# ── EVA-02 ──────────────────────────────────────────────────────────────
		# mim_in22k = masked image modelling on in22k; large uses merged-38M corpus
		'eva02_336_tiny':       'eva02_tiny_patch14_336.mim_in22k_ft_in1k',
		'eva02_336_small':      'eva02_small_patch14_336.mim_in22k_ft_in1k',
		'eva02_448_base':       'eva02_base_patch14_448.mim_in22k_ft_in1k',
		'eva02_448_large':      'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k',

		# ── EfficientNet ────────────────────────────────────────────────────────
		'efficientnet_b0':      'efficientnet_b0',
		'efficientnet_b1':      'efficientnet_b1',
		'efficientnet_b2':      'efficientnet_b2',
		'efficientnet_b3':      'efficientnet_b3',
		'efficientnet_b4':      'efficientnet_b4',
		'efficientnet_b5':      'efficientnet_b5',
		'efficientnetv2_s':     'tf_efficientnetv2_s.in21k_ft_in1k',
		'efficientnetv2_m':     'tf_efficientnetv2_m.in21k_ft_in1k',
		'efficientnetv2_l':     'tf_efficientnetv2_l.in21k_ft_in1k',
		'efficientnetv2_xl':    'tf_efficientnetv2_xl.in21k_ft_in1k',

		# ── MaxViT ──────────────────────────────────────────────────────────────
		# no in22k pretrain exists; in1k only
		'maxvit_224_tiny':      'maxvit_tiny_tf_224.in1k',
		'maxvit_224_small':     'maxvit_small_tf_224.in1k',
		'maxvit_224_base':      'maxvit_base_tf_224.in1k',
		'maxvit_224_large':     'maxvit_large_tf_224.in1k',
		'maxvit_384_tiny':      'maxvit_tiny_tf_384.in1k',
		'maxvit_384_small':     'maxvit_small_tf_384.in1k',
		'maxvit_384_base':      'maxvit_base_tf_384.in1k',
		'maxvit_384_large':     'maxvit_large_tf_384.in1k',
		'maxvit_512_base':      'maxvit_base_tf_512.in1k',
		'maxvit_512_large':     'maxvit_large_tf_512.in1k',

		# ── RegNet ──────────────────────────────────────────────────────────────
		'regnet_y_400mf':       'regnet_y_400mf',
		'regnet_y_800mf':       'regnet_y_800mf',
		'regnet_y_1_6gf':       'regnet_y_1_6gf',
		'regnet_y_3_2gf':       'regnet_y_3_2gf',
		'regnet_y_8gf':         'regnet_y_8gf',
		'regnet_y_16gf':        'regnet_y_16gf',
		'regnet_y_32gf':        'regnet_y_32gf',

		# ── Mobile ──────────────────────────────────────────────────────────────
		'mobilenetv3_small':    'mobilenetv3_small_100.lamb_in1k',
		'mobilenetv3_large':    'mobilenetv3_large_100.ra_in1k',
		'mobilevit_s':          'mobilevit_s.cvnets_in1k',
		'mobilevit_xs':         'mobilevit_xs.cvnets_in1k',
		'mobilevit_xxs':        'mobilevit_xxs.cvnets_in1k',

		# ── DenseNet ────────────────────────────────────────────────────────────
		'densenet121':          'densenet121',
		'densenet169':          'densenet169',
		'densenet201':          'densenet201',
	}
	

	if 'medvit' in model_name_lower:
		model = create_medvit_model(model_name_lower, num_classes=num_classes)
	elif model_name_lower == 'mlp':
		# model = nn.Sequential(
		#     nn.Flatten(),
		#     nn.Linear(28*28, 512),
		#     nn.ReLU(),
		#     nn.Dropout(0.5),
		#     nn.Linear(512, num_classes)
		# )
		model = nn.Sequential(
			# 3 x 28 x 28
			nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
			nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
			nn.MaxPool2d(2),  # -> 128 x 14 x 14
			nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
			nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
			nn.MaxPool2d(2),  # -> 256 x 7 x 7
			nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.GELU(),
			nn.AdaptiveAvgPool2d(1),  # -> 512 x 1 x 1
			nn.Flatten(),
			nn.Linear(512, 256), nn.GELU(),
			nn.Dropout(0.0),
			nn.Linear(256, num_classes)
		)
	else:
		timm_name = timm_model_map[model_name_lower]
		model = timm.create_model(
			timm_name,
			pretrained=pretrained,
			num_classes=num_classes,
			drop_rate=config.training.dropout
		)

	if config.frozen_base > 0:
		model = PartiallyFrozenModel(model, freeze_fraction=config.frozen_base)

	return model.to(device).eval()


def build_module(model_name: str, base: nn.Module, device: str = 'cuda'):
	from src.stn.stn import SpatialTransformer, STNIdentity

	if model_name == '':
		return STNIdentity()

	if model_name == 'stn':
		from src.stn.localizer import Localizer
		model = SpatialTransformer(
			input_channels=config.module.input_channels,
			mode=config.module.mode,
			localizer=Localizer(base, config.module.localization),
			head_dropout=config.module.head_dropout,
			head_embedding=config.module.head_embedding,
			temperature=config.module.temperature,
			en_heads=list(config.module.en_heads),
			polar_size=config.module.polar_size,
			en_bound=config.module.bound
		).to(device)
	elif model_name == 'its':
		from its.search import InverseTransformationSearch
		from its.transform import AffineTransformation
		model = InverseTransformationSearch(
			model=None,
			transformation=[
				AffineTransformation.TRANSLATION.value, 
				AffineTransformation.ROTATION.value, 
				AffineTransformation.SCALING.value,
				AffineTransformation.SHEARING.value,
			],
			domain=[
				[-0.25, 0.25],
				[-torch.pi, torch.pi], 
				[-0.25, 0.25],
				[-0.25, 0.25]
			],
			n_samples=9,
			n_hypotheses=1,
			en_normalization=True,
			mc_steps=10,
			change_of_mind='score',
			en_unique_class_condition=False,
			gaussian_filter_channel_wise=True,
			confidence_module=None,
			extend=1
		)

	return model


def load_weights(model, path: str, device: str = 'cpu'):
	if not os.path.exists(path):
		print(f'[WARN] No ckpt found under {path}')
		return model
	state_dict = torch.load(path, weights_only=False, map_location=device)

	medvit_imagenet_names = ['MedViT_small_im1k', 'MedViT_base_im1k', 'MedViT_large_im1k']
	is_medvit_imagenet = any([name in path for name in medvit_imagenet_names])
	model_key = 'model' if is_medvit_imagenet else 'model_state_dict'
	state_dict = state_dict[model_key]

	new_state_dict = {}
	for key, value in state_dict.items():
		if key.startswith('fc.1.'):
			new_key = key.replace('fc.1.', 'fc.')
			new_state_dict[new_key] = value
		elif key.startswith('module.'):
			new_key = key.replace('module.', '')
			new_state_dict[new_key] = value
		else:
			new_state_dict[key] = value
		
		if is_medvit_imagenet:
			if key == 'proj_head.0.weight':
				new_value = model.proj_head[0].weight
				new_state_dict[key] = new_value
			elif key == 'proj_head.0.bias':
				new_value = model.proj_head[0].bias
				new_state_dict[key] = new_value

	model.load_state_dict(new_state_dict, strict=True)
	return model.to(device)
