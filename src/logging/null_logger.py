from matplotlib.figure import Figure
from .base import ExperimentLogger, StringLogType


class NullLogger(ExperimentLogger):
    def log_string(self, key: str, value: str, type: StringLogType) -> None: pass

    def log_figure(self, fig: Figure, name: str) -> None: pass

    def log_number(self, key: str, value: int | float, step: int | None = None) -> None: pass

    def log_file(self, file_path: str) -> None: pass

    def flush(self) -> None: pass

    def close(self, e: BaseException | None = None) -> None: pass
