from src.logging.base import ExperimentLogger
import torch
import torch.nn as nn
from tqdm import tqdm
from torchmetrics import Accuracy
from torch.optim.lr_scheduler import MultiStepLR
import medmnist
import gc
from src.utils import (
	prepare_batch, 
	save, 
	parse_optimizer, 
	build_scheduler, 
	NativeScalerWithGradNormCount,
)
from src.pbar import ModernTrainingBar
from src.tracker import BestTracker
from src.metric import ListMeanMetric
from src.config import config
from src.data import denorm, norm
from src.viz import correction_plot, plot_stn_distribution
from src.transform import TComposition, Resampling


def validation(model, data_loader,
		 accuracy_meter, loss_meter, logger: ExperimentLogger,
		 epoch, objective_tracker, optimizer, highlight,
		 medmnist_evaluator: medmnist.Evaluator | None = None,
		 device: str = 'cuda', ckpt_path = None):
	model.eval()

	accuracy_meter.reset()
	loss_meter.reset()

	if config.cleaner:
		torch.cuda.empty_cache()
		gc.collect()

	all_act_output = torch.tensor([]).to(device)
	pbar = tqdm(data_loader)
	pbar_desc = ModernTrainingBar()
	epoch_losses = []
	epoch_loss_names = []

	with torch.no_grad():
		for batch in pbar:
			data, target, idx = prepare_batch(batch, device)
				
			if medmnist_evaluator is not None:
				if medmnist_evaluator.info['task'] == 'multi-label, binary-class':
					# dataset is ChestMNIST, which has a multi-label target
					target = target.to(torch.float32)
				else:
					target = torch.squeeze(target, 1).long()

			target = {'label': target}

			with torch.amp.autocast("cuda", enabled=config.amp):
				out = model(data)

				act_output = out.prediction
				if medmnist_evaluator is not None:
					if medmnist_evaluator.info['task'] == 'multi-label, binary-class':
						m = nn.Sigmoid()
						act_output = m(out.prediction).to(device)
					else:
						m = nn.Softmax(dim=1)
						act_output = m(out.prediction).to(device)
			
			if medmnist_evaluator is not None:
				all_act_output = torch.cat((all_act_output, act_output), 0)
			
			accuracy_meter.update(out.prediction, target['label'])
			accuracy = accuracy_meter.compute().cpu().numpy() * 100
			pbar.set_description(pbar_desc.update(
				phase='val',
				epoch=epoch,
				n_epochs=config.training.num_epochs,
				losses=0,
				objectives=accuracy,
				lr=optimizer.param_groups[0]['lr'],
				highlight=highlight
			))
			
		for loss, loss_name in zip(epoch_losses, epoch_loss_names):
			logger.log_number(f'val/loss_{loss_name}', loss, step=epoch)
		
		accuracy = accuracy_meter.compute()
		logger.log_number(f'val/accuracy', accuracy, step=epoch)

		# print(data_loader.dataset.num_classes, output.shape, data.shape)
		medmnist_auc, medmnist_acc = None, None
		if medmnist_evaluator is not None:
			medmnist_auc, medmnist_acc = medmnist_evaluator.evaluate(all_act_output.detach().cpu().numpy())
			logger.log_number(f'val/medmnist_auc', medmnist_auc, step=epoch)
			logger.log_number(f'val/medmnist_acc', medmnist_acc, step=epoch)

		if hasattr(model.module, 'HEADS'):
			logger.log_tparams(
				{h: getattr(out.stn, h) for h in model.module.HEADS.keys()},
				step=epoch, split="val",
			)

		highlight = False
		if medmnist_evaluator is not None:
			is_better = objective_tracker.update(medmnist_auc)
		else:
			is_better = objective_tracker.update(accuracy)
		if not config.save_best:
			is_better = True  # always save last epoch if not tracking best

		save(ckpt_folder=ckpt_path,
			epoch=epoch,
			acc=objective_tracker.get_best(),
			optimizer=optimizer if is_better else None,
			model=model if is_better else None,
		)
		highlight = is_better

		if model.module is not None:
			fig = correction_plot(denorm(data), denorm(out.image),
									out.prediction.argmax(-1) == target['label'],
									model.base(out.image).argmax(-1) == target['label'])
			logger.log_figure(fig, 'train/correction')
			try:
				fig = plot_stn_distribution(out.stn)
				logger.log_figure(fig, 'train/head/rotation')
			except:
				print('Skipping rotation head distr logging...')
	
	return highlight


def train(model, train_loader, val_loader, logger: ExperimentLogger,
			medmnist_train_evaluator: medmnist.Evaluator | None = None,
			medmnist_val_evaluator: medmnist.Evaluator | None = None,
			device: str = 'cuda', ckpt_path = None, multilabel=False):
	
	n_classes = train_loader.dataset.num_classes
	accuracy_meter = (Accuracy(task='multilabel', num_labels=n_classes)
			if multilabel else Accuracy(task='multiclass', num_classes=n_classes)).to(device)

	parameters = filter(lambda p: p.requires_grad, model.parameters())
	optimizer = parse_optimizer(parameters)
	optimizer.zero_grad()

	scheduler = build_scheduler(optimizer, step_per_epoch=len(train_loader))
		
	loss_scaler = NativeScalerWithGradNormCount(enabled=config.amp)
		
	objective_tracker = BestTracker(mode='max')
	loss_meter = ListMeanMetric().to(device)

	highlight = False
	pbar_desc = ModernTrainingBar()
	if config.cleaner:
		torch.cuda.empty_cache()
		gc.collect()

	for epoch in range(config.training.num_epochs):
		model.train()
		accuracy_meter.reset()
		loss_meter.reset()
		train_pbar = tqdm(train_loader)

		for batch_idx, batch in enumerate(train_pbar):
			data, target, idx = prepare_batch(batch, device)

			global_step = epoch * len(train_loader) + batch_idx

			# cast/squeeze target based on task and num_samples
			if medmnist_train_evaluator is not None:
				if medmnist_train_evaluator.info['task'] == 'multi-label, binary-class':
					# dataset is ChestMNIST, which has a multi-label target
					target = target.to(torch.float32)
				else:
					target = torch.squeeze(target, 1).long()

			target = {'label': target}

			if 'dist' in config.training.losses and model.module is not None:
				from src.transform import TComposition, Resampling
				if config.training.curriculum:
					curriculum_scale = min(1.0, (epoch + 1) / max(1, config.training.num_epochs))
				else:
					curriculum_scale = 1.0
				B = data.shape[0]

				def _u(b):
					return (torch.rand(B, device=data.device) * 2 - 1) * b * curriculum_scale

				gt = {}
				if config.online_augment.rotation > 0:
					gt['rotation'] = _u((config.online_augment.rotation / 180) * torch.pi)
				if config.online_augment.scaling > 0:
					gt['scaling'] = 1.0 + _u(config.online_augment.scaling)
				if config.data.augment.shearing > 0:
					gt['shearing'] = _u(config.online_augment.shearing)
				if config.online_augment.translation > 0:
					gt['translation'] = torch.stack(
						[_u(config.online_augment.translation), _u(config.online_augment.translation)], dim=-1
					)

				if hasattr(model.module, 'HEADS') and 'reflection' in model.module.HEADS:
					# Random ±1 per sample (50 % flip rate); reflection is discrete (Z/2Z)
					gt['reflection'] = torch.where(
						torch.rand(B, device=data.device) < 0.5,
						torch.full((B,), -1.0, device=data.device),
						torch.ones(B, device=data.device),
					)

				T_gt = TComposition()(
					translation=gt.get('translation'),
					scaling=gt.get('scaling'),
					shearing=gt.get('shearing'),
					rotation=gt.get('rotation'),
					reflection=gt.get('reflection'),
				)

				data = denorm(data)
				data = Resampling()(data, T_gt)
				data = norm(data)

				target = target | gt
			
			with torch.amp.autocast("cuda", enabled=config.amp):
				out = model(data)
				losses = model.loss(out, target, idx=idx, epoch=epoch)

			accuracy_meter.update(out.prediction, target['label'])
			loss_meter.update([l.mean() for l in losses.values()])

			loss_scaler(
				losses['total'].mean(),
				optimizer,
				clip_grad=config.optimizer.grad_clip,
				parameters=parameters,
				use_adaptive_clip=False,
				create_graph=hasattr(optimizer, 'is_second_order') and optimizer.is_second_order,
			)

			if scheduler is not None and not isinstance(scheduler, MultiStepLR):
				global_step = epoch * len(train_loader) + batch_idx
				scheduler.step_update(global_step + 1)
			
			accuracy = accuracy_meter.compute().cpu().numpy() * 100
			train_pbar.set_description(pbar_desc.update(
				phase='train',
				epoch=epoch,
				n_epochs=config.training.num_epochs,
				losses=[l.cpu().numpy() for l in loss_meter.compute()],
				objectives=accuracy,
				lr=optimizer.param_groups[0]['lr'],
				highlight=highlight
			))

			if batch_idx % config.log_every == 0:
				step = epoch * (1 + len(train_loader)//config.log_every) + batch_idx//config.log_every
				logger.log_number('train/accuracy', accuracy, step=step)
				logger.log_number('train/lr', optimizer.param_groups[0]['lr'], step=step)
				logger.log_number(f'train/loss', losses['total'], step=step)
				
		if scheduler is not None and isinstance(scheduler, MultiStepLR):
			scheduler.step()

		highlight = validation(model, val_loader,
							 accuracy_meter, loss_meter, logger,
							 epoch, objective_tracker, optimizer, highlight,
							 medmnist_val_evaluator, device, ckpt_path)
		
		logger.flush()

	return ckpt_path.split('/')[-1]
