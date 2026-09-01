from dataclasses import replace
from torchvision.transforms import transforms

from src.config import schema


online_augment_default = schema.OnlineAugmentConfig(
	rotation=180.0,
	scaling=0.0,
	shearing=0.0,
	translation=0.0,
)


augment_default = schema.AugmentConfig(
	blur=0.1,
	pad=0.0, # TODO remove?
	rotation=0.,
	scaling=0.,
	shearing=0.0,
	translation=0.0,
	color=0.,
	hue=0.,
	autoaugm=False,
	erase=0.,
	online=False
)


data_default = schema.DataConfig(
	rotpad=False,
	num_channels=3,
	image_size=224,
	interpolation_mode=transforms.InterpolationMode.BILINEAR,
	pre_crop_factor=1.0,
	circular_mask=True,
	normalize=True,
	augment=augment_default,
	space='cartesian',
)


module_default = schema.ModuleConfig(
	mode='prob',
	localization='token',
	emded_dim=512,
	layer_idx=2,
	input_channels=3,
	head_dropout=0.,
	head_embedding=128,
	temperature=1.0,
	en_heads=('rotation', 'reflection'),# 'scaling', 'shearing', 'translation'), rotation', 
	polar_size=224,
	unit_rot=True, # TODO can be removed
	bound=True,
	prior='gauss',
	localizer_depth=2,
	supervised=False # TODO remove as should be covered by loss = 'orbit'
)


target_default = schema.TargetConfig(
	rotation=180,
	order=16
)


optimizer_default = schema.OptimizerConfig(
    name='AdamW',
    lr=1e-4,
    weight_decay=0.05,
    betas=(0.9, 0.999),
    eps=1e-8,
    grad_clip=1.0,
)

scheduler_default = schema.SchedulerConfig(
    name='cosine',
    lr_min=1e-6,
    warmup_epochs=5,
    warmup_lr=1e-6,
    T_0=50, 
	T_mult=1,
    cycle_decay=1.0,
)


training_default = schema.TrainingConfig(
	num_epochs=50,
	dropout=0.,
	cross_entropy_label_smoothing=0.1,
	save_best=True,
	num_samples=1,
	losses = ['dist'],
	loss_weights = {'cls': 1.0, 'dist': 1.0, 'orbit': 1.0},
	curriculum=False,
	dist_reweight=True,
	dist_reweight_eps=45.0,
)


eval_vanilla = schema.EvalConfig(
	name='vanilla',
	shearing=0.0,
	rotation=0,
	scaling=0,
	translation=0,
	circular_mask=True,
	pooling='canonical',
	num_samples=10
)
eval_rotation = replace(eval_vanilla, name='rotation', rotation=17)
eval_scaling = replace(eval_vanilla, name='scaling', scaling=17)
eval_rotoscale = replace(eval_vanilla, name='rotoscale', rotation=17, scaling=17)
eval_rotoscale_averaging = replace(eval_vanilla, name='rotoscale_averaging', rotation=5, scaling=5)
eval_shear_rotoscale = replace(eval_vanilla, name='shear_rotoscale', shearing=0.25, rotation=17, scaling=17)


local_default = schema.LocalConfig(
	logger=schema.NullLoggerConfig(),
	data_base_path='.',
	eu_moth_relpath='eu-moths/eu-moths-dataset',
	ecu_moth_relpath='moths/ecuador-moths/',
	med_mnist_relpath='medmnist/medmnist_v2',
	cifar10_relpath='cifar',
	stl10_relpath='stl10',
	imagenet200_relpath='',
	med_mnist_download=True,
	cache_dir='cache',
	config_dir='configs',
	module_dir='module',
	base_dir='base',
	model_dir='models',
	ckpt_dir='checkpoints',
	output_dir='output'
)

from src.config.local import local_config
try:
	from src.config.local import local_config
except ImportError:
	print('WARNING: No local config found, using default values. To specify local config, create src/config/local.py with a local_config variable.')
	local_config = local_default


default = schema.ExperimentConfig(
	online_augment=online_augment_default,
	data=data_default,
	module=module_default,
	optimizer=optimizer_default,
	scheduler=scheduler_default,
	training=training_default,
	target=target_default,
	evals=[eval_rotation], # eval_vanilla, 
	local=local_config,
	normalize=True,
	circular_mask=True,
	norm_mean=[0.485, 0.456, 0.406], # [0.5, 0.5, 0.5]
	norm_std=[0.229, 0.224, 0.225], # [0.5, 0.5, 0.5]
	amp=True,
	cleaner=False,
	fill=0., # check with padding mode
	batch_size=128,
	drop_last=False,
	frozen_base=0.5,
	padding_mode='zeros',
	save_best=True,
	log_every=50, # TODO remove?
)


selected = default