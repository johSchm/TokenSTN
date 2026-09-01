from src.logging.base import ExperimentLogger
import os
import torch
import torch.nn as nn
import yaml
import json
import numpy as np
from tqdm import tqdm
from datetime import datetime
from einops import rearrange
from torchmetrics import Accuracy
import medmnist
import torchvision.utils as vutils
import torchvision
from src.config import config
from src.config.schema import EvalConfig
import math
from PIL import Image
from src.utils import CircularMask, prepare_batch
from src.metric import (
	MultiTransformAccuracyMeter,
	SingleTransformAccuracyMeter,
)
from src.transform import (
	orbit_sampling, 
	AffineTransformation,
	get_rotation_param_orbit, 
	get_scaling_param_orbit, 
	get_translation_hor_param_orbit, 
	get_translation_ver_param_orbit, 
	semidirect_product, 
	Resampling,
	TRotation,
	TScaling,
	TShearing,
)
from src.data import DeterministicAugmentor, norm, denorm
from src.viz import save_image_grid

def get_rectification(a_distr, r_distr, target):
	T = None
	target = torch.tensor(target, device=a_distr.device)
	if a_distr is not None:
		angles = target - a_distr.argmax(-1)
		angles = angles * (2*torch.pi / a_distr.shape[-1])
		T = TRotation()(T=None, angle=angles)
	if r_distr is not None:
		radius = torch.tensor(a_distr.shape[-1] / 2, device=r_distr.device)
		scaling = (target - r_distr.argmax(dim=-1)) / radius
		scaling = torch.exp(-scaling * radius.log()) - 1.
		# scaling = torch.clamp(scaling, -0.25, 0.25)
		scaling = scaling[:, None].repeat(1, 2)
		T = TScaling()(T=T, scaling=scaling)
	return T


def correction(data, a_distr, r_distr, target):
	T = get_rectification(a_distr, r_distr, target)
	data = Resampling()(data, T).to(data.device)
	return data


def stringify_keys(d):
	clean_dict = {}
	for k, v in d.items():
		# Convert (0.1, 0.2) -> "0.1_0.2"
		if isinstance(k, tuple):
			# NOTE hotfix as translations are [hor, ver=0, hor=0, ver]
			key_str = f"{k[0]}_{k[-1]}"
		else:
			key_str = str(k)
		clean_dict[key_str] = v
	return clean_dict


def log_eval_batch(data_input, data_output, predictions, target, model, original_data,
				   orbit_size=1, num_samples=16):

	w = int(data_input.shape[-1] * 0.05)
	data_input = rearrange(data_input, '(b o) c h w -> b o c h w', o=orbit_size)
	num_samples = min(num_samples, data_input.shape[0])
	
	correct = (predictions.argmax(-1) == target[:, None].repeat(1, orbit_size))

	with torch.no_grad():
		base_preds = model.base(original_data[:num_samples])
	base_correct = (base_preds.argmax(-1) == target[:num_samples])

	data_input = torchvision.transforms.v2.functional.grayscale_to_rgb(data_input)
	data_output = torchvision.transforms.v2.functional.grayscale_to_rgb(data_output)
	original_data = torchvision.transforms.v2.functional.grayscale_to_rgb(original_data)

	def add_border(img, is_correct):
		if img.shape[0] == 1:
			img = img.repeat(3, 1, 1)
		img = img.clone()
		color = torch.tensor([0, 1, 0] if is_correct else [1, 0, 0]).view(3, 1, 1)
		img[:, :w, :] = color
		img[:, -w:, :] = color
		img[:, :, :w] = color
		img[:, :, -w:] = color
		return img

	orig_row, orbit_row, rect_row = [], [], []
	for i in range(num_samples):
		orig_row.append(add_border(original_data[i], base_correct[i].item()))
		for _ in range(orbit_size - 1):
			orig_row.append(torch.zeros_like(original_data[i]))
		for o in range(orbit_size):
			orbit_row.append(add_border(data_input[i, o], correct[i, o].item()))
			img_out = data_output[i, o] if data_output.ndim == 5 else data_output[i]
			rect_row.append(add_border(img_out, correct[i, o].item()))

	grid = vutils.make_grid(orig_row + orbit_row + rect_row, nrow=orbit_size)
	grid = denorm()(grid)
	grid = (grid.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
	Image.fromarray(grid).save('eval_batch.png')


def eval(model, test_loader,
		 eval_config: EvalConfig, logger: ExperimentLogger,
		 ckpt_path: str, device: str = 'cuda',
		 medmnist_test_evaluator: medmnist.Evaluator | None = None):
	
	eval_path = os.path.join(ckpt_path, 'eval')
	os.makedirs(eval_path, exist_ok=True)

	n_classes = test_loader.dataset.num_classes

	mode = 'vanilla'
	if eval_config.translation > 0:
		mode = 'translation'
	elif eval_config.rotation > 0 and eval_config.scaling > 0:
		mode = 'rotoscale'
	elif eval_config.rotation > 0:
		mode = 'rotation'
	elif eval_config.scaling > 0:
		mode = 'scaling'

	if hasattr(eval_config, 'n_samples'):
		mode = 'rndaffine'
		augmenter = DeterministicAugmentor(
			# n_samples=eval_config.n_samples,
			rotation_domain=eval_config.rotation,
			scale_domain=eval_config.scaling,
			shear_domain=eval_config.shearing,
			translation_domain=eval_config.translation
		)
	
	if mode == 'rotoscale':
		rotations = get_rotation_param_orbit(eval_config.rotation, 180., extend=0, shift=0).cpu().numpy().tolist()
		scalings = get_scaling_param_orbit(eval_config.scaling, 0.25, extend=0, shift=0).cpu().numpy().tolist()
		accuracy_meter = MultiTransformAccuracyMeter(rotations, scalings, num_classes=n_classes, device=device)
	elif mode == 'translation':
		translation_hor = get_translation_hor_param_orbit(eval_config.translation, 0.5, extend=0, shift=0).squeeze().cpu().numpy().tolist()
		translation_ver = get_translation_ver_param_orbit(eval_config.translation, 0.5, extend=0, shift=0).squeeze().cpu().numpy().tolist()
		accuracy_meter = MultiTransformAccuracyMeter(translation_hor, translation_ver, num_classes=n_classes, device=device)
	elif mode == 'rotation':
		accuracy_meter = SingleTransformAccuracyMeter(orbit_size=eval_config.rotation, num_classes=n_classes, device=device)
	elif mode == 'scaling':
		accuracy_meter = SingleTransformAccuracyMeter(orbit_size=eval_config.scaling, num_classes=n_classes, device=device)
	# elif mode == 'rndaffine':
	#     accuracy_meter = SingleTransformAccuracyMeter(orbit_size=eval_config.n_samples, num_classes=n_classes, device=device)
	else:
		accuracy_meter = Accuracy('multiclass', num_classes=n_classes).to(device)

	# When TTA is active the orbit dimension is collapsed into an averaged
	# prediction, so we always use a flat multiclass accuracy meter.
	tta_n = getattr(eval_config, 'tta', 0)
	if tta_n > 0:
		accuracy_meter = Accuracy('multiclass', num_classes=n_classes).to(device)

	model.eval()
	
	accuracy_meter.reset()
	start_time = datetime.now()
	inference_times = []
	test_act_output = torch.tensor([]).to(device)
	
	pbar = tqdm(test_loader, desc=f"Evaluating {mode}")
	with torch.no_grad():
		for batch_idx, batch in enumerate(pbar):
			data, target, idx = prepare_batch(batch, device)

			if batch_idx == 0:
				try:
					logger.log_flops({'base': model.base, 'module': model.module}, 
									input_shape=data.shape[1:], step=0, split='test')
				except:
					print('FLOPS logging failed.')
					
			if mode == 'rndaffine':
				data = norm()(augmenter(denorm()(data), batch_idx))

			if mode == 'translation':
				data = semidirect_product(
					data, AffineTransformation.TRANSLATION_HOR.value, AffineTransformation.TRANSLATION_VER.value,
					n_samples_A=eval_config.translation, n_samples_B=eval_config.translation,
					domain=([[0.5]], [[0.5]]), extend=0, order='AB'
				)[0].squeeze()
			elif mode == 'rotoscale':
				data = semidirect_product(
					data, AffineTransformation.ROTATION.value, AffineTransformation.SCALING.value,
					n_samples_A=eval_config.rotation, n_samples_B=eval_config.scaling,
					domain=([[torch.pi]], [[0.25]]), extend=0, order='AB'
				)[0].squeeze()
				data = rearrange(data, 'b orot os c h w -> (b orot os) c h w', orot=eval_config.rotation, os=eval_config.scaling)
				
			elif mode == 'rotation':
				data = orbit_sampling(data, AffineTransformation.ROTATION.value,
									n_samples=eval_config.rotation, domain=[[torch.pi]], extend=0)[0]
				data = rearrange(data.squeeze(1), 'b o c h w -> (b o) c h w')
				
			elif mode == 'scaling':
				data = orbit_sampling(data, AffineTransformation.SCALING.value,
									n_samples=eval_config.scaling, domain=[[0.25]], extend=0)[0]
				data = rearrange(data.squeeze(1), 'b o c h w -> (b o) c h w')

			# elif mode == 'rndaffine':
			#     data = rearrange(data.squeeze(1), 'b o c h w -> (b o) c h w')

			batch_start = datetime.now()

			out = model(data)
			output = rearrange(out.prediction, '(b o) c -> b o c', o=eval_config.rotation)

			# TODO hotfix
			if eval_config.rotation > 0 and eval_config.scaling > 0:
				output = rearrange(output, '(b orot os) c -> b orot os c', orot=eval_config.rotation, os=eval_config.scaling)

			if tta_n > 0:
				idx1 = torch.randint(0, output.shape[1], (tta_n,))
				idx2 = torch.randint(0, output.shape[1], (tta_n,))
				output = output[:, idx1, idx2].mean(1)

			act_output = output
			if medmnist_test_evaluator is not None:
				if medmnist_test_evaluator.info['task'] == 'multi-label, binary-class':
					# dataset is ChestMNIST, which has a multi-label target
					target = target.to(torch.float32)
					m = nn.Sigmoid()
					act_output = m(output).to(device)
				else:
					target = torch.squeeze(target, 1).long()
					m = nn.Softmax(dim=1)
					act_output = m(output).to(device)

			batch_time = (datetime.now() - batch_start).total_seconds()
			inference_times.append(batch_time)
			accuracy_meter.update(output, target)

			if medmnist_test_evaluator is not None:
				test_act_output = torch.cat((test_act_output, act_output), 0)

			if hasattr(accuracy_meter, 'compute_mean'):
				current_acc = accuracy_meter.compute_mean()
			else:
				current_acc = accuracy_meter.compute()

			pbar.set_postfix({'accuracy': f'{current_acc.cpu().item() * 100:.4f}'})

	# mean_accuracy = current_acc.cpu().item() * 100
	# acc_list = accuracy_meter.compute(as_list=True)

	with open(os.path.join(eval_path, f"{start_time}.yaml"), 'w') as f:
		yaml.dump(eval_config, f, default_flow_style=False, indent=2)

	logger.log_number(f'test/{eval_config.name}/rotation', eval_config.rotation)
	logger.log_number(f'test/{eval_config.name}/scaling', eval_config.scaling)
	logger.log_number(f'test/{eval_config.name}/translation', eval_config.translation)

	logger.log_file(ckpt_path)

	if medmnist_test_evaluator is not None:
		medmnist_auc, medmnist_acc = medmnist_test_evaluator.evaluate(test_act_output.detach().cpu().numpy())
		logger.log_number(f'test/{eval_config.name}/medmnist_auc', medmnist_auc)
		logger.log_number(f'test/{eval_config.name}/medmnist_acc', medmnist_acc)
