# Lens model configuration
MODEL_ID = "lens"
MODEL_REPO = "microsoft/Lens"
PRECISION = "bf16"
GPU_TYPE = "H100"

# Modal infrastructure. These names create a distinct deployed endpoint and state.
MODAL_APP_NAME = "lens-inference"
MODEL_CACHE_VOLUME = "lens-hf-cache"
JOBS_DICT_NAME = "lens-jobs"

# Default Lens inference parameters from the microsoft/Lens model card.
DEFAULT_STEPS = 20
DEFAULT_CFG = 5.0
DEFAULT_BASE_RESOLUTION = 1440
DEFAULT_ASPECT_RATIO = "1:1"
SUPPORTED_BASE_RESOLUTIONS = (1024, 1440)
SUPPORTED_ASPECT_RATIOS = ("1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1")
