import os
from torchvision.transforms import transforms

from dataclasses import dataclass


@dataclass
class OnlineAugmentConfig:
    rotation: float  # Rotation angle in radians  # previously 180.0; 0.0 for medmnist
    scaling: float  # Scaling factor (0.0 to 1.0)
    shearing: float  # Shearing angle in radians
    translation: float  # Translation factor

    def is_active(self) -> bool:
        return any([
            self.rotation != 0.0,
            self.scaling != 0.0,
            self.shearing != 0.0,
            self.translation != 0.0,
        ])


@dataclass
class AugmentConfig:
    blur: float  # Probability for blur augmentation (0.0 to 1.0)
    pad: float  # Padding factor relative to image size
    # NOTE the rotation artefacts when generating orbits need to be masked by reapplying the circ mask
    rotation: float  # Rotation angle in radians
    scaling: float  # Scaling factor (0.0 to 1.0)
    shearing: float  # Shearing angle in radians
    translation: float  # Translation factor
    color: float  # Color jitter factor (0.0 to 1.0)
    hue: float  # Hue jitter factor
    autoaugm: bool  # Whether to use AutoAugment
    erase: float  # Probability for random erasing (0.0 to 1.0)
    online: bool


@dataclass
class DataConfig:
    rotpad: bool
    num_channels: int
    image_size: int  # 224 for medmnist
    interpolation_mode: transforms.InterpolationMode
    pre_crop_factor: float
    circular_mask: bool
    normalize: bool
    augment: AugmentConfig | None  # None for medmnist
    space: str
    fill: int | str = 0 # fill for masking; can also be 'reflect'


@dataclass
class TargetConfig:
    rotation: float = 0 # Rotation angle in radians  # previously 180.0; 0.0 for medmnist
    scaling: float = 0 # Scaling factor (0.0 to 1.0)
    shearing: float = 0 # Shearing angle in radians
    translation: float = 0 # Translation factor
    # disable orbit prior (target) training by setting the order to <= 0
    order: int = 0 # how many regular samples along each orbit to take


@dataclass
class ModuleConfig:
    mode: str  # 'vanilla', 'diffeo', 'prob', 'polar', 'logpolar'
    localization: str  # either pixel (baseline) or token (ours)
    emded_dim: int  # number of dimensions in token embeddings (must match the output dim of patch_embed)
    # The patch embedding output dims for MedViT can be found in Table 1 of the MedViT paper, given by C 
    # in the MedViT-S column and the respective "Patch Embedding" line. Watch out for the number of repetitions
    # in stage 3, when using the patch embedding at or after the third stage!
    layer_idx: int  # slice MedViT model at this patch embed layer for module stem
    # with (medvit_ignore_identity_patch_embeds = True) the embed dims for MedViT-S (medvit_base) per layer idx are
    # [96, 192, 384, 384, 384, 384, 768] (repeat 384 2x for MedViT-T and 6x for MedViT-L instead)
    # mobilevit 16,16,24,48,64,320
    # medvit_ignore_identity_patch_embeds: bool = True  # whether to ignore patch embeds inside a stage block in patch embed indexing
    input_channels: int
    head_dropout: float
    head_embedding: int  # emb dim for heads
    temperature: float  # for sampling (in prob mode)
    en_heads: tuple  # ('rotation',) # heads to use (translation, reflection, rotation, shearing, scaling)
    polar_size: int  # downsampling for polar input (to disable set to image size)
    unit_rot: bool  # if enabled angles are regressed as unit vectors instead of angles
    bound: bool  # bounded or unbounded regression of transformation params 
    prior: str  # gauss gamma
    localizer_depth: int  # default: 2 (default for MedMNIST)
    supervised: bool # using the orbit prior during training

@dataclass
class OptimizerConfig:
    name: str  # AdamW for medmnist
    lr: float  # 0.001 for medmnist
    weight_decay: float  # default: 0.01; default for medmnist
    betas: tuple  # default: (0.9, 0.999); default for medmnist
    eps: float  # default: 1e-08; default for medmnist
    grad_clip: float | None  # previously 1.0


@dataclass
class SchedulerConfig:
    name: str  # 'medmnist' for medmnist
    lr_min: float
    warmup_epochs: int
    warmup_lr: float
    T_0: int
    T_mult: int
    cycle_decay: float


@dataclass
class TrainingConfig:
    num_epochs: int  # 100 for medmnist
    dropout: float # base model
    cross_entropy_label_smoothing: float  # default: 0.0; previously 0.1; default for medmnist
    save_best: bool  # True for medmnist; False means last-epoch model is saved

    # only relevant for prob stns
    num_samples: int  # previously 2
    losses: list[str] # any subset of {'cls', 'dist', 'orbit'}
    loss_weights: dict
    curriculum: bool

    # dist loss reweighting by base-model rotation sensitivity (Lie derivative approx)
    dist_reweight: bool = False       # weight dist losses by rotation sensitivity
    dist_reweight_eps: float = 15.0   # rotation epsilon in degrees for finite-diff approx


@dataclass
class EvalConfig:
    name: str
    shearing: float
    rotation: int
    scaling: int
    translation: int
    circular_mask: bool
    # pooling options:
    # transformations: pools transformation matrices
    # canonical: pools canonical coordinates like unit vectors for rotation, or scaling floats
    # mean_logits: avg pools the resulting logits for each transformed input
    # max_logits: max pools the resulting logits for each transformed input
    pooling: str
    num_samples: int


@dataclass
class NullLoggerConfig:
    pass


@dataclass
class MLFlowLoggerConfig:
    tracking_uri: str = 'sqlite:///mlflow.db'
    project_name: str = 'STN'


@dataclass
class WandBLoggerConfig:
    project_name: str = 'STN'


@dataclass
class LocalConfig:
    logger: NullLoggerConfig | MLFlowLoggerConfig

    data_base_path: str

    eu_moth_relpath: str
    ecu_moth_relpath: str
    med_mnist_relpath: str
    imagenet200_relpath: str
    cifar10_relpath: str
    stl10_relpath: str

    med_mnist_download: bool

    cache_dir: str
    config_dir: str
    module_dir: str
    base_dir: str
    model_dir: str
    ckpt_dir: str
    output_dir: str

    @property
    def cifar10_path(self) -> str: return os.path.join(self.data_base_path, self.cifar10_relpath)
    @property
    def stl10_path(self) -> str: return os.path.join(self.data_base_path, self.stl10_relpath)
    @property
    def imagenet200_path(self) -> str: return os.path.join(self.data_base_path, self.imagenet200_relpath)
    @property
    def eu_moth_path(self) -> str: return os.path.join(self.data_base_path, self.eu_moth_relpath)
    @property
    def ecu_moth_path(self) -> str: return os.path.join(self.data_base_path, self.ecu_moth_relpath)
    @property
    def med_mnist_path(self) -> str: return os.path.join(self.data_base_path, self.med_mnist_relpath)


@dataclass
class ExperimentConfig:
    online_augment: OnlineAugmentConfig
    data: DataConfig
    module: ModuleConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    training: TrainingConfig
    evals: list[EvalConfig]
    local: LocalConfig
    target: TargetConfig

    # plotting, normalisation, pre-processing
    normalize: bool
    circular_mask: bool
    norm_mean: list[float]  # imagenet: [0.485, 0.456, 0.406]; medmnist: [0.5, 0.5, 0.5]
    norm_std: list[float]  # imagenet: [0.229, 0.224, 0.225]; medmnist: [0.5, 0.5, 0.5]

    amp: bool  # medvit gives nan during training with AMP on
    cleaner: bool
    fill: float
    batch_size: int  # 128 for medmnist
    drop_last: bool
    frozen_base: float  # now in percentage
    padding_mode: str
    save_best: bool  # disable if trained with curriculum

    log_every: int  # number of train steps
