from src.logging.base import ExperimentLogger
from src.logging.null_logger import NullLogger
from src.logging.mlflow_logger import MlflowLogger
from src.logging.wandb_logger import WandbLogger
from src.config import config
from src.config.schema import MLFlowLoggerConfig, WandBLoggerConfig, NullLoggerConfig


def logger_factory(experiment_name: str, run_name: str) -> ExperimentLogger:
    if isinstance(config.local.logger, NullLoggerConfig):
        return NullLogger()
    elif isinstance(config.local.logger, WandBLoggerConfig):
        return WandbLogger(
            project=config.local.logger.project_name,
            group=experiment_name,
            name=run_name
        )
    elif isinstance(config.local.logger, MLFlowLoggerConfig):
        return MlflowLogger(
            experiment_name,
            run_name,
            config.local.logger.project_name,
            config.local.logger.tracking_uri,
        )
