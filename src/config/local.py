from dataclasses import replace
from src.config import schema
from src.config.values import local_default#, module_default, default

local_config = replace(
    local_default, 
    logger=schema.WandBLoggerConfig(),
    data_base_path='//data/share/public',
    eu_moth_relpath='eu-moths/eu-moths-dataset',
    ecu_moth_relpath='moths/ecuador-moths/',
    med_mnist_relpath='medmnist/medmnist_v2',
    imagenet200_relpath='imagenet-tiny/tiny-imagenet-200',
    cifar10_relpath='cifar',
    stl10_relpath='stl10',
)


# module_config = replace(
#     module_default, 
#     en_heads=('rotation',)
# )

# selected = replace(
#     default, 
#     local=local_config, 
#     module=module_config,
#     frozen_base=1.0,
# )