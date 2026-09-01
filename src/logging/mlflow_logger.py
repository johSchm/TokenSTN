from matplotlib.figure import Figure
import traceback

import mlflow
from mlflow.entities import RunStatus

from .base import ExperimentLogger, StringLogType


class MlflowLogger(ExperimentLogger):
    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        project_name: str,
        tracking_uri: str = "http://localhost:5000",
    ):
        super().__init__()

        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.project_name = project_name
        self.run_id = None
        self.run_name = run_name

        self._connect_run()

    def _connect_run(self):
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        mlflow.set_experiment_tag("project", self.project_name)

        if self.run_id is not None:
            current_run = mlflow.active_run()

            if not (current_run is not None and self.run_id == current_run.info.run_id):
                mlflow.start_run(self.run_id)
        else:
            self.run_id = mlflow.start_run(run_name=self.run_name).info.run_id

    def log_string(self, key: str, value: str, type: StringLogType) -> None:
        if type == StringLogType.PARAMETER:
            mlflow.log_param(key, value)
        elif type == StringLogType.TAG:
            mlflow.set_tag(key, value)

    def log_figure(self, fig: Figure, name: str) -> None:
        mlflow.log_figure(fig, f"{name}.pdf")

    def log_number(self, key: str, value: int | float, step: int | None = None) -> None:
        mlflow.log_metric(key, value, step)
    
    def log_file(self, file_path: str) -> None:
        mlflow.log_artifact(file_path)

    def flush(self) -> None: pass

    def close(self, e: BaseException | None = None) -> None:
        if e is None:
            status = RunStatus.FINISHED
        elif isinstance(e, KeyboardInterrupt):
            status = RunStatus.KILLED
        else:
            status = RunStatus.FAILED

            e_str = traceback.format_exc()
            mlflow.set_tag("Error", e_str)
            print(e_str)

        mlflow.end_run(status=RunStatus.to_string(status))
