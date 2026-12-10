"""Pydantic response models for the DeepShield API."""

from typing import List, Optional
from pydantic import BaseModel, Field


class FrameResult(BaseModel):
    frame_idx: int
    timestamp: float = 0.0
    label: str
    confidence: float
    prob_real: float


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    prob_real: float
    reasoning: dict = Field(default_factory=dict)
    gradcam_overlay_base64: Optional[str] = None


class VideoPredictionResponse(BaseModel):
    label: str
    confidence: float
    prob_real: float
    authenticity_score: float = 0.0
    decision_threshold: float = 0.5
    frames_analyzed: int
    frame_results: List[FrameResult]
    suspicious_frames: List[FrameResult] = Field(default_factory=list)
    video_metadata: dict = Field(default_factory=dict)
    manipulation_type: str = "Undetermined"
    manipulation_type_status: str = "not_supported_by_binary_model"
    limitations: List[str] = Field(default_factory=list)
    reasoning: dict = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
