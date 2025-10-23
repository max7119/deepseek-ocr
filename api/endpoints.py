import logging
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import JSONResponse
import time
import asyncio
from contextlib import asynccontextmanager

from models.response_models import (
    OCRRequest, OCRResponse, HealthResponse, ErrorResponse
)
from core.deepseek_processor import DeepSeekOCRProcessor
from core.preprocessing import ImagePreprocessor


logger = logging.getLogger(__name__)

# Global processor instance
processor: Optional[DeepSeekOCRProcessor] = None
preprocessor: Optional[ImagePreprocessor] = None


@asynccontextmanager
async def lifespan(app):
    """Application lifespan manager for startup and shutdown"""
    global processor, preprocessor
    
    # Startup
    logger.info("Starting DeepSeek-OCR API server...")
    
    try:
        # Initialize processor
        processor = DeepSeekOCRProcessor()
        await processor.initialize()
        
        # Initialize preprocessor
        preprocessor = ImagePreprocessor()
        
        logger.info("DeepSeek-OCR API server started successfully")
        
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down DeepSeek-OCR API server...")
    processor = None
    preprocessor = None


# Create router
router = APIRouter()


def get_processor() -> DeepSeekOCRProcessor:
    """Dependency to get the global processor instance"""
    if processor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR processor not initialized"
        )
    return processor


def get_preprocessor() -> ImagePreprocessor:
    """Dependency to get the global preprocessor instance"""
    if preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Preprocessor not initialized"
        )
    return preprocessor


@router.post("/ocr", response_model=OCRResponse)
async def ocr_endpoint(
    request: OCRRequest,
    ocr_processor: DeepSeekOCRProcessor = Depends(get_processor),
    img_preprocessor: ImagePreprocessor = Depends(get_preprocessor)
) -> OCRResponse:
    """
    DeepSeek-Ensemble-Verarbeitung mit maximaler Genauigkeit
    
    Dieser Endpoint verwendet die vollständige Ensemble-Strategie mit:
    - Multi-Resolution-Verarbeitung (tiny, small, base, large, gundam)
    - Multi-Preprocessing-Varianten (OpenCV + PIL)
    - Grounding-basierte räumliche Lokalisierung
    - ROI-basierte Extraktion
    - Konsens-Berechnung aus allen Varianten
    """
    start_time = time.time()
    
    try:
        logger.info("Processing OCR request with ensemble mode")
        
        # Dekodiere Base64-Bild
        image = img_preprocessor.decode_base64_image(request.image_data)
        
        # Ensemble-Verarbeitung mit Grounding
        result = await ocr_processor.process_image_ensemble(
            image, 
            use_grounding=request.ensemble_mode
        )
        
        # Erstelle Response
        response = OCRResponse(
            numbers=result["numbers"],
            confidence_scores=result["confidence_scores"],
            consensus_strength=result["consensus_strength"],
            raw_text=result["raw_text"],
            total_variants_processed=result["total_variants_processed"],
            resolution_modes_used=result["resolution_modes_used"],
            grounding_boxes=result["grounding_boxes"],
            processing_time_ms=result["processing_time_ms"],
            model_info=result["model_info"]
        )
        
        total_time = (time.time() - start_time) * 1000
        logger.info(f"OCR ensemble request completed in {total_time:.1f}ms")
        
        return response
        
    except ValueError as e:
        logger.error(f"Invalid image data: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image data: {str(e)}"
        )
        
    except Exception as e:
        logger.error(f"Error processing OCR request: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR processing failed: {str(e)}"
        )


@router.post("/ocr-fast", response_model=OCRResponse)
async def ocr_fast_endpoint(
    request: OCRRequest,
    ocr_processor: DeepSeekOCRProcessor = Depends(get_processor),
    img_preprocessor: ImagePreprocessor = Depends(get_preprocessor)
) -> OCRResponse:
    """
    Optimierte Schnellverarbeitung mit DeepSeek in single-mode
    
    Dieser Endpoint verwendet eine optimierte Single-Pass-Verarbeitung für:
    - Schnelle Latenz (unter 1 Sekunde)
    - Reduzierte Ressourcennutzung
    - Einzelner Resolution-Mode
    - Einfache Preprocessing-Pipeline
    """
    start_time = time.time()
    
    try:
        logger.info(f"Processing OCR request with fast mode (resolution: {request.resolution_mode})")
        
        # Dekodiere Base64-Bild
        image = img_preprocessor.decode_base64_image(request.image_data)
        
        # Fast-Verarbeitung
        result = await ocr_processor.process_image_fast(
            image, 
            resolution_mode=request.resolution_mode
        )
        
        # Erstelle Response
        response = OCRResponse(
            numbers=result["numbers"],
            confidence_scores=result["confidence_scores"],
            consensus_strength=result["consensus_strength"],
            raw_text=result["raw_text"],
            total_variants_processed=result["total_variants_processed"],
            resolution_modes_used=result["resolution_modes_used"],
            grounding_boxes=result["grounding_boxes"],
            processing_time_ms=result["processing_time_ms"],
            model_info=result["model_info"]
        )
        
        total_time = (time.time() - start_time) * 1000
        logger.info(f"OCR fast request completed in {total_time:.1f}ms")
        
        return response
        
    except ValueError as e:
        logger.error(f"Invalid image data: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image data: {str(e)}"
        )
        
    except Exception as e:
        logger.error(f"Error processing OCR fast request: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR fast processing failed: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_endpoint(
    ocr_processor: DeepSeekOCRProcessor = Depends(get_processor)
) -> HealthResponse:
    """
    Service-Statusüberwachung
    
    Dieser Endpoint bietet detaillierte Informationen über:
    - System-Status und Verfügbarkeit
    - Modell-Ladestatus
    - GPU/CPU-Ressourcennutzung
    - Performance-Metriken
    - Uptime und System-Informationen
    """
    try:
        logger.debug("Processing health check request")
        
        # Hole detaillierten Health-Status
        health_data = await ocr_processor.get_health_status()
        
        # Erstelle Response
        response = HealthResponse(
            status=health_data["status"],
            model_loaded=health_data["model_loaded"],
            gpu_available=health_data["gpu_available"],
            memory_usage=health_data["memory_usage"],
            uptime_seconds=health_data["uptime_seconds"]
        )
        
        logger.debug("Health check completed successfully")
        return response
        
    except Exception as e:
        logger.error(f"Error in health check: {e}")
        
        # Fallback-Response bei Fehlern
        return HealthResponse(
            status="error",
            model_loaded=False,
            gpu_available=False,
            memory_usage={"error": str(e)},
            uptime_seconds=0.0
        )


@router.get("/")
async def root_endpoint():
    """
    Root-Endpoint mit API-Informationen
    """
    return {
        "service": "DeepSeek-OCR API",
        "version": "1.0.0",
        "description": "Hochpräzise Nummernerkennung mit DeepSeek-OCR",
        "endpoints": {
            "/ocr": "Ensemble-Verarbeitung mit maximaler Genauigkeit",
            "/ocr-fast": "Optimierte Schnellverarbeitung",
            "/health": "Service-Statusüberwachung",
            "/docs": "API-Dokumentation (Swagger UI)",
            "/redoc": "Alternative API-Dokumentation"
        },
        "model": "deepseek-ai/deepseek-ocr",
        "features": [
            "Multi-Resolution Ensemble",
            "Grounding-basierte Lokalisierung", 
            "8-stellige Nummernextraktion",
            "OpenCV + PIL Preprocessing",
            "ROI-basierte Extraktion",
            "Konsens-Berechnung"
        ]
    }


@router.get("/metrics")
async def metrics_endpoint(
    ocr_processor: DeepSeekOCRProcessor = Depends(get_processor)
) -> Dict[str, Any]:
    """
    Detaillierte Performance-Metriken
    
    Dieser Endpoint bietet erweiterte Metriken für Monitoring und Debugging
    """
    try:
        health_data = await ocr_processor.get_health_status()
        
        return {
            "performance_metrics": health_data.get("performance_metrics", {}),
            "system_info": health_data.get("model_info", {}),
            "gpu_info": health_data.get("gpu_info", {}),
            "memory_usage": health_data.get("memory_usage", {}),
            "cpu_usage": health_data.get("cpu_usage", "0%"),
            "uptime_seconds": health_data.get("uptime_seconds", 0),
            "status": health_data.get("status", "unknown")
        }
        
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        return {
            "error": str(e),
            "status": "error"
        }


# Error handlers
@router.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_code=f"HTTP_{exc.status_code}",
            details={"path": str(request.url)}
        ).dict()
    )


@router.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """General exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            details={"exception": str(exc)}
        ).dict()
    )
