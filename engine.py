import os
import io
import threading
import gc
import time
from typing import Optional

# Package Imports
from config import (
    MODEL_REPO,
    PRECISION,
    DEFAULT_ASPECT_RATIO,
    DEFAULT_BASE_RESOLUTION,
    DEFAULT_CFG,
    DEFAULT_STEPS,
    SUPPORTED_ASPECT_RATIOS,
)
from logger import log

def build_image(python_version="3.12", common_dir=None):
    """
    Standardizes the environment with Torch 2.11 and Diffusers 0.39.dev0.
    """
    import modal
    if common_dir is None:
        common_dir = os.path.dirname(os.path.abspath(__file__))
    
    return (
        modal.Image.from_registry(f"nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root",
            "REFRESH_TAG": "2026-06-01-lens-v1",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
            "TRITON_NUM_STAGES": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "1"
        })
        .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install(
            "torch==2.11.0", 
            "torchvision==0.26.0", 
            "transformers==5.8.0",
            "diffusers==0.38.0",
            "accelerate==1.13.0", 
            "einops==0.8.2",
            "safetensors",
            "fastapi[standard]",
            "psutil",
            "huggingface_hub==1.14.0",
            "tokenizers==0.22.2",
            "kernels>=0.11.0,<0.12.0"
        )
        .add_local_dir(common_dir, remote_path="/root")
    )

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage with structured logging."""
    try:
        import psutil
        import torch
        
        ram = psutil.virtual_memory()
        ram_usage = f"{ram.used / (1024**3):.2f}/{ram.total / (1024**3):.2f} GB ({ram.percent}%)"
        
        vram_status = "N/A"
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_status = f"{vram_alloc:.2f}GB alloc / {vram_res:.2f}GB res"
            
        log.info(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        log.error(f"[Telemetry] Error logging resources: {e}")

class LensEngine:
    """A focused engine for microsoft/Lens Diffusers inference."""
    
    def __init__(self, semaphore_limit: int = 1, h100_optimizations: bool = False):
        self.lock = threading.Semaphore(semaphore_limit) 
        self.pipe = None
        self.h100_optimizations = h100_optimizations

    def load_pipeline(self, enable_h100_optimizations: Optional[bool] = None):
        """Load the microsoft/Lens pipeline from Hugging Face."""
        if enable_h100_optimizations is None:
            enable_h100_optimizations = self.h100_optimizations

        import torch
        
        log.info(">>> LENS ENGINE INITIALIZATION <<<")
        gc.collect()
        torch.cuda.empty_cache()
        
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True 
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision("high")

        log_resource_usage("Pre-Load")
        self.torch_dtype = torch.bfloat16 if (PRECISION == "bf16" or enable_h100_optimizations) else torch.float16

        log.info(f"Loading {MODEL_REPO} with LensPipeline (DType: {self.torch_dtype})...")
        from lens import LensGptOssEncoder, LensPipeline

        text_encoder_kwargs = {"subfolder": "text_encoder", "dtype": self.torch_dtype}
        try:
            from transformers import Mxfp4Config

            text_encoder_kwargs["quantization_config"] = Mxfp4Config(
                dequantize=not enable_h100_optimizations
            )
        except ImportError:
            log.warning("Transformers Mxfp4Config unavailable; loading text encoder with default quantization.")

        text_encoder = LensGptOssEncoder.from_pretrained(MODEL_REPO, **text_encoder_kwargs)
        self.pipe = LensPipeline.from_pretrained(
            MODEL_REPO,
            text_encoder=text_encoder,
            torch_dtype=self.torch_dtype,
        )
        if enable_h100_optimizations:
            self.pipe.to("cuda")
        else:
            self.pipe.enable_model_cpu_offload()

        log.info("Successfully initialized LensEngine.")
        return "HF"

    def _aspect_ratio_from_dimensions(self, width: Optional[int], height: Optional[int]) -> str:
        if not width or not height:
            return DEFAULT_ASPECT_RATIO

        requested = width / height
        return min(
            SUPPORTED_ASPECT_RATIOS,
            key=lambda ratio: abs(requested - self._ratio_value(ratio)),
        )

    @staticmethod
    def _ratio_value(ratio: str) -> float:
        left, right = ratio.split(":", 1)
        return int(left) / int(right)

    def generate(self, prompt: str, **kwargs) -> bytes:
        """Execute image generation using microsoft/Lens."""
        import torch

        with self.lock:
            if self.pipe is None:
                self.load_pipeline(enable_h100_optimizations=self.h100_optimizations)

            log.info("[Inference] Executing Lens generation")

            seed = kwargs.get("seed")
            generator = None
            if seed is not None:
                generator = torch.Generator("cuda").manual_seed(seed)

            aspect_ratio = kwargs.get("aspect_ratio")
            if not aspect_ratio:
                aspect_ratio = self._aspect_ratio_from_dimensions(kwargs.get("width"), kwargs.get("height"))

            output = self.pipe(
                prompt=prompt,
                base_resolution=kwargs.get("base_resolution", DEFAULT_BASE_RESOLUTION),
                aspect_ratio=aspect_ratio,
                num_inference_steps=kwargs.get("steps", DEFAULT_STEPS),
                guidance_scale=kwargs.get("cfg", DEFAULT_CFG),
                generator=generator,
            )
            
            img_byte_arr = io.BytesIO()
            output.images[0].save(img_byte_arr, format='PNG')
            return img_byte_arr.getvalue()
