from typing import List, Union, Any, Optional

from colorama import Fore, Back, Style, init
init(autoreset=True)

class ModernTrainingBar:
    def __init__(self):
        self.icons = {
            'train': '🔥',
            'valid': '✨',
            'test': '🎯',
            'loss': '📉',
            'accuracy': '🎪',
            'norm': '🎪',
            'epoch': '⚡',
            'time': '⏱️',
            'memory': '🧠',
            'lr': '📊',
            'best': '⭐',
            'saved': '💾',
            'checkbox_green': '✅',
            'checkbox_gray': '☑️',
            # Additional icons for different metric types
            'metric': '📊',
            'score': '🎯',
            'error': '❌',
            'precision': '🎯',
            'recall': '🔄',
            'f1': '⚖️'
        }
        
        self.colors = {
            'epoch': Fore.CYAN,
            'loss': Fore.RED,
            'accuracy': Fore.GREEN,
            'norm': Fore.GREEN,
            'time': Fore.YELLOW,
            'phase': Fore.MAGENTA,
            'value': Fore.WHITE,
            'separator': Fore.BLUE,
            'highlight': Fore.BLACK + Back.YELLOW,
            'best': Fore.GREEN + Style.BRIGHT,
            'gray': Fore.LIGHTBLACK_EX,
            'checkbox_green': Fore.GREEN,
            'checkbox_gray': Fore.LIGHTBLACK_EX,
            # Additional colors for different metric types
            'metric': Fore.CYAN,
            'objective': Fore.GREEN
        }
        
        self.is_highlighted = False
    
    def format_number(self, value, decimals=4):
        """Format a number with specified decimal places."""
        if isinstance(value, float):
            return f"{value:.{decimals}f}"
        return str(value)
    
    def _get_icon_for_metric(self, metric_name: str) -> str:
        """Get appropriate icon for a metric based on its name."""
        metric_lower = metric_name.lower()
        
        # Check for specific metric types
        if 'loss' in metric_lower or 'error' in metric_lower:
            return self.icons['loss']
        elif 'acc' in metric_lower or 'accuracy' in metric_lower:
            return self.icons['accuracy']
        elif 'norm' in metric_lower:
            return self.icons['norm']
        elif 'precision' in metric_lower:
            return self.icons['precision']
        elif 'recall' in metric_lower:
            return self.icons['recall']
        elif 'f1' in metric_lower:
            return self.icons['f1']
        elif 'score' in metric_lower:
            return self.icons['score']
        else:
            return self.icons['metric']
    
    def _get_color_for_metric(self, metric_name: str) -> str:
        """Get appropriate color for a metric based on its name."""
        metric_lower = metric_name.lower()
        
        if 'loss' in metric_lower or 'error' in metric_lower:
            return self.colors['loss']
        elif 'acc' in metric_lower or 'accuracy' in metric_lower:
            return self.colors['accuracy']
        elif 'norm' in metric_lower:
            return self.colors['norm']
        else:
            return self.colors['metric']
    
    def _format_losses(self, losses: List[Union[float, int]], loss_names: Optional[List[str]] = None) -> List[str]:
        """Format loss values into display strings."""
        formatted_losses = []
        losses = losses if isinstance(losses, list) or isinstance(losses, tuple) else [losses]
        for i, loss in enumerate(losses):
            if loss_names and i < len(loss_names):
                name = loss_names[i]
            else:
                name = f"L{i+1}"
            
            icon = self._get_icon_for_metric(name)
            formatted_losses.append(f"{icon} {name}: {loss:.4f}")
        
        return formatted_losses
    
    def _format_objectives(self, objectives: List[Union[float, int]], objective_names: Optional[List[str]] = None, 
                          objective_formats: Optional[List[str]] = None) -> List[str]:
        """Format objective values into display strings."""
        formatted_objectives = []
        objectives = objectives if isinstance(objectives, list) or isinstance(objectives, tuple) else [objectives]
        for i, obj in enumerate(objectives):
            if obj is None:
                continue
            # Get name
            if objective_names and i < len(objective_names):
                name = objective_names[i]
            else:
                name = f"Obj{i+1}"
            
            # Get format
            if objective_formats and i < len(objective_formats):
                format_type = objective_formats[i]
            else:
                format_type = "default"
            
            # Format value based on type
            if format_type == "percentage":
                value_str = f"{(obj * 100):.2f}%"
            elif format_type == "integer":
                value_str = f"{int(obj)}"
            elif format_type.startswith("decimal_"):
                decimals = int(format_type.split("_")[1])
                value_str = f"{obj:.{decimals}f}"
            else:  # default
                value_str = f"{obj:.2f}"
            
            icon = self._get_icon_for_metric(name)
            formatted_objectives.append(f"{icon} {value_str}")
        
        return formatted_objectives
    
    def update(self, phase: str, epoch: int, n_epochs: int, 
               losses: List[Union[float, int]], 
               objectives: Optional[List[Union[float, int]]] = None,
               loss_names: Optional[List[str]] = None,
               objective_names: Optional[List[str]] = None,
               objective_formats: Optional[List[str]] = None,
               lr: Optional[float] = None, 
               highlight: bool = False) -> str:
        """
        Update the training bar with flexible losses and objectives.
        
        Args:
            phase: Training phase ('train', 'valid', 'test', etc.)
            epoch: Current epoch (0-indexed)
            n_epochs: Total number of epochs
            losses: List of loss values
            objectives: Optional list of objective/metric values
            loss_names: Optional list of names for losses (default: L1, L2, ...)
            objective_names: Optional list of names for objectives (default: Obj1, Obj2, ...)
            objective_formats: Optional list of format types for objectives:
                - "percentage": multiply by 100 and add %
                - "integer": display as integer
                - "decimal_X": display with X decimal places
                - "default": display with 2 decimal places
            lr: Optional learning rate
            highlight: Whether to highlight this update
            
        Returns:
            Formatted string for display
            
        Example:
            >>> bar = ModernTrainingBar()
            >>> # Basic usage
            >>> output = bar.update('train', 0, 100, [0.45, 0.32])
            >>> 
            >>> # With objectives
            >>> output = bar.update('valid', 0, 100, [0.45], [0.89, 12.3], 
            ...                     loss_names=['CrossEntropy'], 
            ...                     objective_names=['Accuracy', 'Norm'],
            ...                     objective_formats=['percentage', 'decimal_1'])
        """
        # Icons
        i = self.icons
        phase_icon = i.get(phase.lower(), '📝')
        
        # Checkbox based on highlight
        checkbox_icon = i['checkbox_green'] if highlight else i['checkbox_gray']
        checkbox_color = self.colors['checkbox_green'] if highlight else self.colors['checkbox_gray']

        # Format basic components
        phase_str = f"{phase_icon} {phase.upper()}"
        epoch_str = f"{checkbox_icon}{epoch+1:>{2}}/{n_epochs}" if highlight else f"{checkbox_icon} {epoch+1:>{2}}/{n_epochs}"
        
        # Format losses
        loss_strs = self._format_losses(losses, loss_names)
        
        # Format objectives if provided
        objective_strs = []
        if objectives:
            objective_strs = self._format_objectives(objectives, objective_names, objective_formats)
        
        # Collect all uncolored parts
        uncolored_parts = [phase_str, epoch_str] + loss_strs + objective_strs
        
        # Add learning rate if provided
        if lr is not None:
            lr_str = f"{i['lr']} {lr:.5f}"
            uncolored_parts.append(lr_str)
        
        # Apply coloring based on phase
        if phase.lower() != 'train':
            # Colored output for non-train phases
            colored_parts = [
                f"{self.colors['phase']}{phase_str}{Style.RESET_ALL}",
                f"{checkbox_color}{epoch_str}{Style.RESET_ALL}"
            ]
            
            # Color losses
            for loss_str in loss_strs:
                colored_parts.append(f"{self.colors['loss']}{loss_str}{Style.RESET_ALL}")
            
            # Color objectives
            for obj_str in objective_strs:
                # Determine color based on objective name
                obj_name = obj_str.split(' ')[1] if ' ' in obj_str else 'metric'
                color = self._get_color_for_metric(obj_name)
                colored_parts.append(f"{color}{obj_str}{Style.RESET_ALL}")
            
            # Add learning rate if present
            if lr is not None:
                colored_parts.append(f"{self.colors['value']}{uncolored_parts[-1]}{Style.RESET_ALL}")
            
            return " ".join(colored_parts)
        
        else:
            # Gray output for train phase
            gray_parts = []
            for i, part in enumerate(uncolored_parts):
                if i == 1:  # Epoch part with checkbox
                    gray_parts.append(f"{checkbox_color}{part}{Style.RESET_ALL}")
                else:
                    gray_parts.append(f"{self.colors['gray']}{part}{Style.RESET_ALL}")
            
            return " ".join(gray_parts)
    