from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
import numpy as np


class OCRRequest(BaseModel):
    """Request model for OCR processing"""
    image_data: str = Field(..., description="Base64 encoded image data")
    resolution_mode: Optional[str] = Field("base", description="Resolution mode: tiny, small, base, large, gundam")
    ensemble_mode: Optional[bool] = Field(True, description="Use ensemble processing for maximum accuracy")


class GroundingBox(BaseModel):
    """Bounding box for grounded text detection"""
    number: str = Field(..., description="Detected number")
    bbox: List[int] = Field(..., description="Bounding box coordinates [x, y, width, height]")
    confidence: float = Field(..., description="Confidence score for this detection")


class OCRResponse(BaseModel):
    """Response model for OCR processing"""
    numbers: List[str] = Field(..., description="List of detected 8-digit numbers")
    confidence_scores: Dict[str, float] = Field(..., description="Confidence scores for each detected number")
    consensus_strength: float = Field(..., description="Overall consensus strength (0-100)")
    raw_text: str = Field(..., description="Full extracted text with layout")
    total_variants_processed: int = Field(..., description="Number of processing variants used")
    resolution_modes_used: List[str] = Field(..., description="Resolution modes utilized")
    grounding_boxes: List[GroundingBox] = Field(..., description="Spatial locations of detected numbers")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
    model_info: Dict[str, Any] = Field(..., description="Model and processing information")


class HealthResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether DeepSeek-OCR model is loaded")
    gpu_available: bool = Field(..., description="Whether GPU is available")
    memory_usage: Dict[str, Any] = Field(..., description="Memory usage information")
    uptime_seconds: float = Field(..., description="Service uptime")


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
