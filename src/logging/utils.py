from src.logging.base import ExperimentLogger
import torch
from torchvista import trace_model
import os
import pandas as pd
import mlflow


def save_torchvista(logger: ExperimentLogger, ckpt_path, model, name, input_shape, device):
	torchvista_path = os.path.join(ckpt_path, f'{name}.html')
	print(f'Exporting {name} computational graph with torchvista to: {torchvista_path}')
	
	example_input = torch.rand(input_shape, dtype=torch.float32).to(device)
	trace_model(model, example_input, collapse_modules_after_depth=0, export_format='html', export_path=torchvista_path)
	
	logger.log_file(torchvista_path)


def get_runs_by_name(name, comparator='=') -> pd.DataFrame:
    experiments = mlflow.search_experiments()
    experiment_ids = [str(e.experiment_id) for e in experiments]
    return mlflow.search_runs(experiment_ids=experiment_ids, filter_string=f'tags.mlflow.runName {comparator} "{name}"')
