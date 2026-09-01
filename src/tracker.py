import pickle
from collections import defaultdict
from pathlib import Path


class ParameterLogger:
    """
    Logs weights, biases, and gradients for selected modules over time.
    Stores only summary stats -> memory efficient.
    """

    def __init__(self, save_dir="param_logs"):
        self.history = defaultdict(list)
        self.step = 0
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True, parents=True)

    # ---------- internal ----------
    def _stats(self, tensor):
        t = tensor.detach().float()
        return {
            "mean": t.mean().item(),
            "std": t.std().item(),
            "norm": t.norm().item(),
        }

    def _log(self, name, tensor):
        if tensor is None:
            return

        self.history[name].append({
            "step": self.step,
            **self._stats(tensor)
        })

    # ---------- public ----------
    def set_step(self, step):
        self.step = step

    def attach(self, module, module_name):
        """
        Attach to a module and automatically track
        - weights
        - biases
        - gradients
        """

        for name, param in module.named_parameters():
            full_name = f"{module_name}.{name}"

            # gradient hook (automatic)
            param.register_hook(
                lambda grad, n=full_name: self._log(f"{n}.grad", grad)
            )

            # keep reference for weight logging
            param._logger_name = full_name

    def log_weights(self, model):
        """
        Call after optimizer step.
        """
        for p in model.parameters():
            if hasattr(p, "_logger_name"):
                self._log(f"{p._logger_name}.data", p.data)

    def save(self, filename="history.pkl"):
        path = self.save_dir / filename
        with open(path, "wb") as f:
            pickle.dump(dict(self.history), f)

        print(f"Saved parameter history → {path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class BestTracker:
    def __init__(self, mode='max'):
        """
        Initialize the tracker.
        
        Args:
            mode (str): 'max' for maximization (e.g., accuracy) or 'min' for minimization (e.g., loss/norm)
        """
        self.mode = mode.lower()
        if self.mode not in ['max', 'min']:
            raise ValueError("Mode must be 'max' or 'min'")
        
        self.best_value = None
        self.best_solution = None
    
    def update(self, value, solution=None):
        """
        Check if the new value is better and update if so.
        
        Args:
            value: The new value to compare
            solution: Optional solution/data associated with this value
            
        Returns:
            bool: True if this is a new best value, False otherwise
        """
        if self.best_value is None:
            # First value is always the best
            self.best_value = value
            self.best_solution = solution
            return True
        
        is_better = (
            (self.mode == 'max' and value > self.best_value) or
            (self.mode == 'min' and value < self.best_value)
        )
        
        if is_better:
            self.best_value = value
            self.best_solution = solution
            return True
        
        return False
    
    def get_best(self):
        """Return the best value and solution as a tuple."""
        if self.best_solution is None:
            return self.best_value
        return self.best_value, self.best_solution
