from abc import ABC, abstractmethod
from src.config import config
import subprocess
import sys
import inspect
from enum import Enum
from typing import Any, Dict, List, Union

from matplotlib.figure import Figure


def git_output(cmd: List[str], git_dir: str | None):
    return (
        subprocess.check_output(["git"] + cmd, cwd=git_dir, stderr=subprocess.DEVNULL)
        .decode()
        .strip()
    )


def is_scalar(x):
    return isinstance(x, (int, float, str, bool, type(None)))


def flatten_namespace(ns: dict[str, Any], prefix: str = "", seen: set | None = None) -> dict[str, Any]:
    if seen is None:
        seen = set()

    flat: dict[str, Any] = {}

    for name, val in ns.items():
        if name.startswith("__") or inspect.ismodule(val):
            continue

        key = f"{prefix}{name}" if prefix else name

        # prevent infinite recursion
        obj_id = id(val)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if is_scalar(val):
            flat[key] = val

        elif isinstance(val, dict):
            flat.update(
                flatten_namespace(val, key + ".", seen)
            )

        elif hasattr(val, "__dict__") and not inspect.isroutine(val):
            attrs = {
                k: v for k, v in vars(val).items()
                if not k.startswith("_")
            }
            flat.update(
                flatten_namespace(attrs, key + ".", seen)
            )

        else:
            flat[key] = val

    return flat


def flatten_dict(
    d: Union[
        Dict[Union[str, bytes, int, Enum, float, bool], Any], List[Any], None, str, Any
    ],
    prefix: str = "",
    sep: str = ".",
) -> Dict:
    flat = {}

    if not isinstance(d, dict):
        raise NotImplementedError()

    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else k

        if isinstance(v, dict):
            flat.update(flatten_dict(v, str(key), sep))
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    flat.update(flatten_dict(item, f"{key}{sep}{i}", sep))
                else:
                    flat[f"{key}{sep}{i}"] = item
        else:
            flat[key] = v

    return flat


def _get_cmd() -> str:
    cmd = " ".join(sys.argv)
    cmd = f"python {cmd}"

    return cmd


class StringLogType(Enum):
    PARAMETER = "parameter"
    TAG = "tag"


class ExperimentLogger(ABC):
    def __init__(self) -> None:
        super().__init__()

    def log_cmd(self) -> None:
        self.log_string("command", _get_cmd(), type=StringLogType.TAG)

    def log_config(self) -> None:
        for key, value in flatten_namespace(vars(config), 'config.').items():
            self.log_string(key, str(value), type=StringLogType.PARAMETER)

    def log_git(self, git_dir: str | None) -> None:
        git_checks = {
            "git_commit": ["rev-parse", "HEAD"],
            "git_dirty": ["status", "--porcelain"],
            "git_branch": ["rev-parse", "--abbrev-ref", "HEAD"],
            "git_remote": ["config", "--get", "remote.origin.url"],
        }
        git_results = {}

        for key, val in git_checks.items():
            try:
                git_out = git_output(val, git_dir)
            except Exception:
                git_out = "unknown"

            git_results[key] = git_out

        for key, val in git_results.items():
            self.log_string(key, val, type=StringLogType.TAG)
    
    @abstractmethod
    def log_string(self, key: str, value: str, type: StringLogType) -> None: ...

    @abstractmethod
    def log_figure(self, fig: Figure, name: str) -> None: ...

    @abstractmethod
    def log_number(self, key: str, value: int | float, step: int | None = None) -> None: ...

    @abstractmethod
    def log_file(self, file_path: str) -> None: ...

    @abstractmethod
    def flush(self) -> None: ...

    @abstractmethod
    def close(self, e: BaseException | None = None) -> None: ...
