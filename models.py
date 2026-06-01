from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, Literal

import config

class InferenceParams(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Literal["lens"] = "lens"
    steps: int = Field(config.DEFAULT_STEPS, ge=1, le=100)
    cfg: float = Field(config.DEFAULT_CFG, ge=0.0, le=20.0)
    base_resolution: Literal[1024, 1440] = config.DEFAULT_BASE_RESOLUTION
    aspect_ratio: Optional[
        Literal["1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1"]
    ] = config.DEFAULT_ASPECT_RATIO
    width: Optional[int] = Field(None, ge=512, le=2048)
    height: Optional[int] = Field(None, ge=512, le=2048)

    # Accepted for backend compatibility but not used by microsoft/Lens.
    negative_prompt: str = ""
    scheduler: Optional[str] = None
    pag_scale: Optional[float] = Field(None, ge=0.0, le=10.0)
    sag_scale: Optional[float] = Field(None, ge=0.0, le=10.0)

    @field_validator("width", "height", mode="after")
    @classmethod
    def must_be_multiple_of_8(cls, v):
        if v is not None and v % 8 != 0:
            raise ValueError("Dimensions must be a multiple of 8")
        return v

    @model_validator(mode="after")
    def require_complete_dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be supplied together")
        return self

class JobInput(InferenceParams):
    """Input for async job submission."""
    webhook_url: Optional[str] = None
    seed: Optional[int] = None

class JobStatus(BaseModel):
    """Enum-like status for jobs."""
    status: Literal["queued", "generating", "completed", "failed"]

class JobStatusData(JobStatus):
    """Response for job status polling."""
    job_id: str
    updated_at: float
    error: Optional[str] = None

class JobSubmitResponse(BaseModel):
    """Response for job submission."""
    job_id: str
    status: Literal["queued"] = "queued"
