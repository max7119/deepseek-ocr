import logging
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import time

from api.endpoints import router
from models.response_models import ErrorResponse


# Konfiguriere Logging
def setup_logging():
    """Konfiguriert das Logging-System"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('deepseek_ocr.log')
        ]
    )
    
    # Setze spezifische Log-Level für verschiedene Module
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("fastapi").setLevel(logging.INFO)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    
    logger = logging.getLogger(__name__)
    logger.info("Logging system configured successfully")


# Globaler Logger
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager für Startup und Shutdown"""
    # Startup
    logger.info("🚀 Starting DeepSeek-OCR API Server...")
    startup_start = time.time()
    
    try:
        # Initialisierung wird in den Endpoints durchgeführt
        logger.info("✅ DeepSeek-OCR API Server started successfully")
        
    except Exception as e:
        logger.error(f"❌ Failed to start server: {e}")
        sys.exit(1)
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down DeepSeek-OCR API Server...")
    logger.info("✅ DeepSeek-OCR API Server shutdown completed")


# Erstelle FastAPI-App
app = FastAPI(
    title="DeepSeek-OCR API",
    description="""
    ## Hochpräzise Nummernerkennung mit DeepSeek-OCR
    
    Diese API bietet eine umfassende OCR-Lösung für die Erkennung von 8-stelligen Nummern mit höchster Genauigkeit.
    
    ### Features:
    - **Ensemble-Verarbeitung**: Multi-Resolution und Multi-Preprocessing für maximale Genauigkeit
    - **Schnellverarbeitung**: Optimierte Single-Pass-Verarbeitung für niedrige Latenz
    - **Grounding**: Räumliche Lokalisierung von erkannten Nummern
    - **OpenCV + PIL**: Umfassende Bildvorverarbeitung
    - **ROI-Extraktion**: Fokussierte Verarbeitung interessanter Regionen
    
    ### Model:
    - **DeepSeek-OCR**: 3B Parameter VLM mit LLM-zentriertem Vision Encoder
    - **vLLM**: Optimierte Inference-Engine für bis zu 2500 tokens/sec
    - **Resolution-Modi**: tiny (64 tokens), small (100 tokens), base (256 tokens), large (400 tokens), gundam (dynamic)
    
    ### Endpoints:
    - `POST /ocr`: Ensemble-Verarbeitung mit maximaler Genauigkeit
    - `POST /ocr-fast`: Optimierte Schnellverarbeitung
    - `GET /health`: Service-Statusüberwachung
    - `GET /metrics`: Detaillierte Performance-Metriken
    """,
    version="1.0.0",
    contact={
        "name": "DeepSeek-OCR API",
        "url": "https://github.com/deepseek-ai/DeepSeek-OCR",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    lifespan=lifespan
)

# Middleware-Konfiguration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In Produktion spezifische Domains verwenden
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]  # In Produktion spezifische Hosts verwenden
)


# Request-Logging Middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware für Request-Logging"""
    start_time = time.time()
    
    # Log incoming request
    logger.info(f"📥 {request.method} {request.url.path} - Client: {request.client.host}")
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Log response
    logger.info(f"📤 {request.method} {request.url.path} - Status: {response.status_code} - Time: {process_time:.3f}s")
    
    return response


# Include router
app.include_router(router, prefix="/api/v1")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint mit API-Informationen"""
    return {
        "service": "DeepSeek-OCR API",
        "version": "1.0.0",
        "description": "Hochpräzise Nummernerkennung mit DeepSeek-OCR",
        "status": "running",
        "timestamp": time.time(),
        "endpoints": {
            "/api/v1/ocr": "Ensemble-Verarbeitung mit maximaler Genauigkeit",
            "/api/v1/ocr-fast": "Optimierte Schnellverarbeitung", 
            "/api/v1/health": "Service-Statusüberwachung",
            "/api/v1/metrics": "Performance-Metriken",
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
            "Konsens-Berechnung",
            "vLLM-optimierte Inference"
        ]
    }


# Health check endpoint (ohne API-Prefix)
@app.get("/health")
async def health_check():
    """Einfacher Health Check"""
    return {
        "status": "healthy",
        "service": "DeepSeek-OCR API",
        "timestamp": time.time()
    }


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Globaler Exception Handler"""
    logger.error(f"💥 Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            details={
                "exception": str(exc),
                "path": str(request.url),
                "method": request.method
            }
        ).dict()
    )


# Startup event
@app.on_event("startup")
async def startup_event():
    """Startup Event Handler"""
    logger.info("🎯 DeepSeek-OCR API Server startup event triggered")
    
    # Zusätzliche Startup-Logik kann hier hinzugefügt werden
    # z.B. Datenbankverbindungen, Cache-Warming, etc.


# Shutdown event  
@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown Event Handler"""
    logger.info("🛑 DeepSeek-OCR API Server shutdown event triggered")
    
    # Cleanup-Logik kann hier hinzugefügt werden
    # z.B. Ressourcen freigeben, Logs schließen, etc.


def create_app() -> FastAPI:
    """Factory-Funktion für die App-Erstellung"""
    setup_logging()
    return app


# Main entry point
if __name__ == "__main__":
    # Konfiguriere Logging
    setup_logging()
    
    # Starte Server
    logger.info("🚀 Starting DeepSeek-OCR API Server...")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # In Produktion auf False setzen
        log_level="info",
        access_log=True,
        workers=1  # vLLM funktioniert am besten mit einem Worker
    )
