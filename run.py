import argparse
import os
import sys


def build_parser():
	parser = argparse.ArgumentParser(description='STN CLI')
	parser.add_argument('-g', '--gpu', nargs='*', type=int, default=[0], 
						help='CUDA visible devices.')
	parser.add_argument('-d', '--dataset', type=str, default='fmnist', 
						choices=[
							'eu', 'ecu', 'mnist', 'fmnist', 'imagenet200',
							'cifar10', 'stl10',
							'pathmnist', 'chestmnist', 'dermamnist', 'octmnist',
							'pneumoniamnist', 'retinamnist', 'breastmnist', 'bloodmnist',
							'tissuemnist', 'organamnist', 'organcmnist', 'organsmnist',
							],
						help='Name of the dataset.')
	parser.add_argument('-b', '--base', type=str, default='mlp',
						 help='Base model / downstream; eg medViT')
	# NOTE in this version, its used as a flag to enable the module or not, the rest comes from the config
	parser.add_argument('-m', '--module', type=str, default='',
						help='Canonicalization module; eg stn/prob')
	parser.add_argument('-c', '--ckpt', nargs='*', type=str, default=[],
						help='Checkpoint or list of checkpoint folders (base, module).')
	parser.add_argument('-t', '--train', action='store_true', default=False,
						help='Train the model')
	parser.add_argument('-i', '--intent', type=str, default='',
						help='Short description of the intent behind starting this experiment.')
	parser.add_argument('-s', '--seed', type=int, default=42,
						help='Seed for random state initialization.')
	return parser


def parse_checkpoint_args(ckpt):
	i, config = 0, {'base': None, 'module': None}
	while i < len(ckpt):
		if ckpt[i] in ['base', 'module']:
			config[ckpt[i]] = ckpt[i + 1]
			i += 2
	return config


def parse_args():
	parser = build_parser()   
	args = parser.parse_args()
	args.ckpt = parse_checkpoint_args(args.ckpt)
	return args


def main():
	args = parse_args()
	cmd = ' '.join(sys.argv)

	device = 'cpu'
	if len(args.gpu) >= 0:
		os.environ['CUDA_VISIBLE_DEVICES'] = ','.join([str(g) for g in args.gpu])
		device = 'cuda:0'

	# imports here as otherwise setting cude visibility does not work
	import medmnist
	from datetime import datetime
	from src.config import config
	from src.utils import fix_seed
	from src.data import get_loader
	from src.model import build_base, load_weights, build_module
	from src.train import train
	from src.eval import eval
	from src.canonicalizer import Wrapper
	from src.logging.base import StringLogType
	from src.logging.factory import logger_factory

	ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, 'test')

	logger = logger_factory('_'.join([args.base, args.module, args.dataset]), args.intent)
	logger.log_cmd()
	logger.log_config()
	logger.log_git(os.getcwd())
	
	sys.path.append(os.path.dirname(os.getcwd()))

	fix_seed(args.seed)

	val_loader = get_loader(args.dataset, split='val')
	num_classes = val_loader.dataset.num_classes

	base_ckpt_path = None
	base = build_base(args.base, num_classes, device=device)
	if args.ckpt['base'] is not None:
		base_ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, args.ckpt['base'])
		base = load_weights(base, os.path.join(base_ckpt_path, 'base.pth'), device)

		logger.log_string('base_ckpt_path', base_ckpt_path, type=StringLogType.TAG)

	module = build_module(args.module, base=base, device=device)
	if args.ckpt['module'] is not None:
		ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, args.ckpt['module'])
		module = load_weights(module, os.path.join(ckpt_path, 'module.pth'), device)

		logger.log_string('module_ckpt_path', ckpt_path, type=StringLogType.TAG)

	# if args.module == '':
	#     model = STNIdentity(base)
	# else:


	# save torchvista model graph visualization
	# torchvista_input_shape = (config.BATCH_SIZE, config.ModuleConfig.input_channels, config.DataConfig.image_size, config.DataConfig.image_size)
	# original_forward = model.forward

	# log model in train configuration
	# module.train()
	# model.forward = partial(original_forward,
	#                         num_samples=config.TrainingConfig.num_samples,
	#                         return_head_input=True,
	#                         return_distribution_params=True,
	#                         return_components=config.TrainingConfig.dist_loss
	#                         )
	# save_torchvista(ckpt_path, model, 'model_train', torchvista_input_shape, device)
	# model.forward = original_forward

	# log model in test configuration
	# model.eval()
	# model.forward = partial(original_forward,
	#                         num_samples=config.TrainingConfig.num_samples,
	#                         return_embeddings=True,
	#                         return_distribution_params=True)
	# # save_torchvista(ckpt_path, model, 'model_test', torchvista_input_shape, device)
	# model.forward = original_forward


	###########################
	########## TRAIN ##########
	###########################
	medmnist_train_evaluator = None
	medmnist_val_evaluator = None
	medmnist_test_evaluator = None
	if args.dataset in medmnist.INFO.keys():
		medmnist_train_evaluator = medmnist.Evaluator(args.dataset, 'train', root=config.local.med_mnist_path)
		medmnist_val_evaluator = medmnist.Evaluator(args.dataset, 'val', root=config.local.med_mnist_path)
		medmnist_test_evaluator = medmnist.Evaluator(args.dataset, 'test', root=config.local.med_mnist_path)

	multilabel = (medmnist_train_evaluator is not None
			and medmnist_train_evaluator.info['task'] == 'multi-label, binary-class')

	model = Wrapper(base, module, multilabel=multilabel)

	if args.train:
		ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, 
								datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')[:-3])
		
		logger.log_string('ckpt_path', ckpt_path, type=StringLogType.TAG)
		
		train_loader = get_loader(args.dataset, split='train')

		if config.module.supervised and args.module != '':
			model.build_orbit_target(
				train_loader,
				base_ckpt_path=base_ckpt_path,
				ckpt_path=ckpt_path
			)
			from src.viz import avg_orbit_plot
			fig = avg_orbit_plot(args.dataset, args.ckpt['base'], 'rotation')
			logger.log_figure(fig, 'target/orbit/rotation')

		if config.training.dist_reweight and args.module != '':
			model.build_inv_weight(train_loader, device=device)

			# if args.module != '':

				# train_loader = DataLoader(
				#     STNWrapper(
				#         dataset=train_loader.dataset,
				#         dataset_name=args.dataset,
				#         model=base,
				#         n_test_rotations=9,
				#         variance_threshold=0.01,
				#         min_accuracy=0.,
				#         device=device,
				#         num_channels=config.DataConfig.num_channels
				#     ), 
				#     batch_size=train_loader.batch_size,
				#     shuffle=hasattr(train_loader, 'sampler') and train_loader.sampler is None,
				#     num_workers=train_loader.num_workers,
				#     pin_memory=True
				# )
			
		args.ckpt['base'] = args.ckpt['module'] = train(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			logger=logger,
			medmnist_train_evaluator=medmnist_train_evaluator,
			medmnist_val_evaluator=medmnist_val_evaluator,
			device=device,
			ckpt_path=ckpt_path,
			multilabel=multilabel
		)

	###########################
	

	# re-create and load the best saved model from training
	# base = build_base(args.base, num_classes, device=device)
	if args.ckpt['base'] is not None:
		print(f'Loading best base from {args.ckpt['base']}')
		ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, args.ckpt['base'])
		base = load_weights(base, os.path.join(ckpt_path, 'base.pth'), device)

	# module = build_module(args.module, device=device)
	if args.ckpt['module'] is not None:
		print(f'Loading best module from {args.ckpt['module']}')
		ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, args.ckpt['module'])
		module = load_weights(module, os.path.join(ckpt_path, 'module.pth'), device)


	##########################
	########## TEST ##########
	##########################
	test_loader = get_loader(args.dataset, split='test')

	cmd_file = os.path.join(config.local.ckpt_dir, args.dataset, args.ckpt['base'], 'command.txt')
	with open(cmd_file, 'w') as f:
		f.write(cmd + '\n')

	ckpt_name = args.ckpt['base']
	if args.ckpt['module'] is not None:
		ckpt_name = args.ckpt['module']
	ckpt_path = os.path.join(config.local.ckpt_dir, args.dataset, ckpt_name)

	for eval_config in config.evals:  # NOTE: also enable the config in get_loader where the batch size is adapted
		eval(
			model=model,
			test_loader=test_loader,
			eval_config=eval_config, 
			logger=logger,
			ckpt_path=ckpt_path,
			device=device,
			medmnist_test_evaluator=medmnist_test_evaluator,
		)
	###########################


	print('Done.')


if __name__ == '__main__':
	main()
