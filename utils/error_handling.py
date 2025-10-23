import logging
import sys
import traceback
from typing import Dict, Any, Optional, Union
from datetime import datetime
import json
import os
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
import psutil


class DeepSeekOCRError(Exception):
    """Base exception class for DeepSeek-OCR errors"""
    
    def __init__(self, message: str, error_code: str = "UNKNOWN_ERROR", 
                 details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(self.message)


class ModelInitializationError(DeepSeekOCRError):
    """Error during model initialization"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "MODEL_INIT_ERROR", details)


class ImageProcessingError(DeepSeekOCRError):
    """Error during image processing"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "IMAGE_PROCESSING_ERROR", details)


class OCRProcessingError(DeepSeekOCRError):
    """Error during OCR processing"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "OCR_PROCESSING_ERROR", details)


class EnsembleProcessingError(DeepSeekOCRError):
    """Error during ensemble processing"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "ENSEMBLE_PROCESSING_ERROR", details)


class ResourceError(DeepSeekOCRError):
    """Error related to system resources"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "RESOURCE_ERROR", details)


class ValidationError(DeepSeekOCRError):
    """Error during input validation"""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "VALIDATION_ERROR", details)


class LoggingConfig:
    """Konfiguration für das Logging-System"""
    
    def __init__(self, log_level: str = "INFO", log_file: str = "deepseek_ocr.log"):
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        self.log_file = log_file
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)
        
        # Vollständiger Pfad zur Log-Datei
        self.full_log_path = self.log_dir / self.log_file
    
    def setup_logging(self) -> logging.Logger:
        """Konfiguriert das Logging-System"""
        
        # Erstelle Logger
        logger = logging.getLogger("deepseek_ocr")
        logger.setLevel(self.log_level)
        
        # Entferne existierende Handler
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        # File Handler
        file_handler = logging.FileHandler(self.full_log_path)
        file_handler.setLevel(self.log_level)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # Error File Handler (nur Errors)
        error_handler = logging.FileHandler(self.log_dir / "errors.log")
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_formatter)
        logger.addHandler(error_handler)
        
        # Performance File Handler
        perf_handler = logging.FileHandler(self.log_dir / "performance.log")
        perf_handler.setLevel(logging.INFO)
        perf_formatter = logging.Formatter(
            '%(asctime)s - %(message)s'
        )
        perf_handler.setFormatter(perf_formatter)
        
        # Performance Logger
        perf_logger = logging.getLogger("performance")
        perf_logger.setLevel(logging.INFO)
        perf_logger.addHandler(perf_handler)
        perf_logger.propagate = False
        
        # Setze Log-Level für externe Bibliotheken
        logging.getLogger("uvicorn").setLevel(logging.INFO)
        logging.getLogger("fastapi").setLevel(logging.INFO)
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)
        logging.getLogger("vllm").setLevel(logging.WARNING)
        
        logger.info(f"Logging system configured - Level: {self.log_level}, File: {self.full_log_path}")
        
        return logger


class ErrorHandler:
    """Zentrale Klasse für Error Handling"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.error_counts = {}
        self.error_history = []
    
    def handle_error(self, error: Exception, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Behandelt einen Fehler und gibt strukturierte Informationen zurück
        
        Args:
            error: Der aufgetretene Fehler
            context: Zusätzlicher Kontext
            
        Returns:
            Strukturierte Fehlerinformationen
        """
        error_type = type(error).__name__
        error_message = str(error)
        
        # Zähle Fehler-Typen
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        # Erstelle Fehler-Eintrag
        error_entry = {
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "error_message": error_message,
            "context": context or {},
            "traceback": traceback.format_exc()
        }
        
        # Füge zur Historie hinzu (begrenzt auf 100 Einträge)
        self.error_history.append(error_entry)
        if len(self.error_history) > 100:
            self.error_history.pop(0)
        
        # Logge Fehler
        if isinstance(error, DeepSeekOCRError):
            self.logger.error(f"{error.error_code}: {error_message}", extra={
                "error_code": error.error_code,
                "details": error.details,
                "context": context
            })
        else:
            self.logger.error(f"Unhandled {error_type}: {error_message}", extra={
                "context": context,
                "traceback": traceback.format_exc()
            })
        
        # Erstelle strukturierte Antwort
        return {
            "error": error_message,
            "error_code": getattr(error, 'error_code', 'UNKNOWN_ERROR'),
            "error_type": error_type,
            "timestamp": error_entry["timestamp"],
            "details": getattr(error, 'details', {}),
            "context": context or {}
        }
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Gibt Fehler-Statistiken zurück"""
        return {
            "error_counts": self.error_counts,
            "total_errors": sum(self.error_counts.values()),
            "recent_errors": self.error_history[-10:] if self.error_history else [],
            "most_common_error": max(self.error_counts.items(), key=lambda x: x[1])[0] if self.error_counts else None
        }


class PerformanceMonitor:
    """Monitor für Performance-Metriken"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics = {
            "requests_total": 0,
            "requests_successful": 0,
            "requests_failed": 0,
            "total_processing_time": 0.0,
            "average_processing_time": 0.0,
            "min_processing_time": float('inf'),
            "max_processing_time": 0.0,
            "start_time": datetime.now()
        }
    
    def record_request(self, processing_time: float, success: bool = True):
        """Zeichnet eine Anfrage auf"""
        self.metrics["requests_total"] += 1
        self.metrics["total_processing_time"] += processing_time
        
        if success:
            self.metrics["requests_successful"] += 1
        else:
            self.metrics["requests_failed"] += 1
        
        # Update Min/Max
        self.metrics["min_processing_time"] = min(self.metrics["min_processing_time"], processing_time)
        self.metrics["max_processing_time"] = max(self.metrics["max_processing_time"], processing_time)
        
        # Update Average
        self.metrics["average_processing_time"] = (
            self.metrics["total_processing_time"] / self.metrics["requests_total"]
        )
        
        # Log Performance
        perf_logger = logging.getLogger("performance")
        perf_logger.info(f"Request processed - Time: {processing_time:.3f}s, Success: {success}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Gibt aktuelle Metriken zurück"""
        uptime = datetime.now() - self.metrics["start_time"]
        
        return {
            **self.metrics,
            "uptime_seconds": uptime.total_seconds(),
            "requests_per_second": self.metrics["requests_total"] / uptime.total_seconds() if uptime.total_seconds() > 0 else 0,
            "success_rate": self.metrics["requests_successful"] / self.metrics["requests_total"] if self.metrics["requests_total"] > 0 else 0
        }
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Gibt System-Metriken zurück"""
        try:
            # CPU und Memory
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            # Disk
            disk = psutil.disk_usage('/')
            
            metrics = {
                "cpu_percent": cpu_percent,
                "memory": {
                    "total": memory.total,
                    "available": memory.available,
                    "used": memory.used,
                    "percent": memory.percent
                },
                "disk": {
                    "total": disk.total,
                    "used": disk.used,
                    "free": disk.free,
                    "percent": (disk.used / disk.total) * 100
                }
            }
            
            # GPU-Metriken (falls verfügbar)
            try:
                import GPUtil
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    metrics["gpu"] = {
                        "name": gpu.name,
                        "memory_total": gpu.memoryTotal,
                        "memory_used": gpu.memoryUsed,
                        "memory_free": gpu.memoryFree,
                        "load": gpu.load * 100,
                        "temperature": gpu.temperature
                    }
            except ImportError:
                metrics["gpu"] = {"available": False}
            
            return metrics
            
        except Exception as e:
            self.logger.warning(f"Could not get system metrics: {e}")
            return {"error": str(e)}


class RequestValidator:
    """Validierung von API-Anfragen"""
    
    @staticmethod
    def validate_image_data(image_data: str) -> bool:
        """Validiert Base64-Bilddaten"""
        try:
            import base64
            
            # Entferne Data URL Prefix falls vorhanden
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            # Versuche Base64-Dekodierung
            decoded = base64.b64decode(image_data)
            
            # Prüfe minimale Größe (mindestens 100 Bytes)
            if len(decoded) < 100:
                raise ValidationError("Image data too small")
            
            # Prüfe maximale Größe (maximal 10MB)
            if len(decoded) > 10 * 1024 * 1024:
                raise ValidationError("Image data too large (max 10MB)")
            
            return True
            
        except Exception as e:
            raise ValidationError(f"Invalid image data: {str(e)}")
    
    @staticmethod
    def validate_resolution_mode(mode: str) -> bool:
        """Validiert Resolution-Mode"""
        valid_modes = ["tiny", "small", "base", "large", "gundam"]
        if mode not in valid_modes:
            raise ValidationError(f"Invalid resolution mode. Must be one of: {valid_modes}")
        return True


# Globale Instanzen
_logging_config = LoggingConfig()
_logger = _logging_config.setup_logging()
_error_handler = ErrorHandler(_logger)
_performance_monitor = PerformanceMonitor(_logger)


def get_logger() -> logging.Logger:
    """Gibt den globalen Logger zurück"""
    return _logger


def get_error_handler() -> ErrorHandler:
    """Gibt den globalen Error Handler zurück"""
    return _error_handler


def get_performance_monitor() -> PerformanceMonitor:
    """Gibt den globalen Performance Monitor zurück"""
    return _performance_monitor


def create_error_response(error: Exception, status_code: int = 500, 
                         context: Optional[Dict[str, Any]] = None) -> JSONResponse:
    """Erstellt eine strukturierte Fehler-Antwort"""
    error_info = _error_handler.handle_error(error, context)
    
    return JSONResponse(
        status_code=status_code,
        content=error_info
    )
