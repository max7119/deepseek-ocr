import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from vllm import LLM
import psutil
import GPUtil


logger = logging.getLogger(__name__)


class DeepSeekOCRProcessor:
    """
    Zentrale Processor-Klasse für DeepSeek-OCR mit Ensemble- und Fast-Modi
    
    Diese Klasse orchestriert die gesamte OCR-Pipeline mit:
    - Multi-Resolution Ensemble-Verarbeitung
    - Optimierte Schnellverarbeitung
    - Grounding-basierte räumliche Lokalisierung
    - Umfassende Bildvorverarbeitung
    """
    
    def __init__(self, model_path: str = "deepseek-ai/deepseek-ocr", 
                 resolution_mode: str = "base"):
        """
        Initialisiert den DeepSeek-OCR Processor
        
        Args:
            model_path: Pfad zum DeepSeek-OCR Modell
            resolution_mode: Standard-Auflösungsmodus (tiny, small, base, large, gundam)
        """
        self.model_path = model_path
        self.resolution_mode = resolution_mode
        self.model = None
        self.tokenizer = None
        self.ensemble_processor = None
        self.preprocessor = None
        self.grounding_processor = None
        self.number_extractor = None
        
        # System-Status
        self.is_initialized = False
        self.startup_time = None
        self.model_info = {}
        
        # Performance-Metriken
        self.total_requests = 0
        self.total_processing_time = 0.0
        self.average_processing_time = 0.0
        
        logger.info(f"DeepSeekOCRProcessor initialized with model: {model_path}")
    
    async def initialize(self) -> Dict[str, Any]:
        """
        Initialisiert alle Komponenten des OCR-Systems
        
        Returns:
            Initialisierungs-Status und System-Informationen
        """
        start_time = time.time()
        
        try:
            logger.info("Starting DeepSeek-OCR system initialization...")
            
            # 1. Initialisiere Core-Komponenten
            await self._initialize_core_components()
            
            # 2. Initialisiere Ensemble-Processor
            await self._initialize_ensemble_processor()
            
            # 3. Initialisiere Preprocessing-Module
            await self._initialize_preprocessing()
            
            # 4. Initialisiere Grounding-Processor
            await self._initialize_grounding()
            
            # 5. Initialisiere Number-Extractor
            await self._initialize_number_extractor()
            
            # 6. System-Warmup
            await self._system_warmup()
            
            # 7. Sammle System-Informationen
            self.model_info = await self._collect_system_info()
            
            self.is_initialized = True
            self.startup_time = time.time() - start_time
            
            logger.info(f"DeepSeek-OCR system initialized successfully in {self.startup_time:.2f}s")
            
            return {
                "status": "success",
                "startup_time": self.startup_time,
                "model_info": self.model_info,
                "components_initialized": [
                    "core_model", "ensemble_processor", "preprocessing", 
                    "grounding", "number_extractor"
                ]
            }
            
        except Exception as e:
            logger.error(f"Error during initialization: {e}")
            self.is_initialized = False
            raise
    
    async def process_image_ensemble(self, image: np.ndarray, 
                                   use_grounding: bool = True) -> Dict[str, Any]:
        """
        Ensemble-Methode mit multiplen DeepSeek-Inferenzen für maximale Genauigkeit
        
        Args:
            image: Eingabebild als numpy array
            use_grounding: Verwende Grounding für räumliche Lokalisierung
            
        Returns:
            Ensemble-OCR-Ergebnis mit Konsens
        """
        if not self.is_initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        start_time = time.time()
        self.total_requests += 1
        
        try:
            logger.info("Starting ensemble OCR processing...")
            
            # Verwende Ensemble-Processor für maximale Genauigkeit
            result = await self.ensemble_processor.process_ensemble(
                image, use_grounding=use_grounding
            )
            
            # Aktualisiere Performance-Metriken
            processing_time = time.time() - start_time
            self.total_processing_time += processing_time
            self.average_processing_time = self.total_processing_time / self.total_requests
            
            # Erweitere Ergebnis mit zusätzlichen Metriken
            result.update({
                "processing_mode": "ensemble",
                "system_metrics": {
                    "total_requests": self.total_requests,
                    "average_processing_time": self.average_processing_time,
                    "model_info": self.model_info
                }
            })
            
            logger.info(f"Ensemble processing completed in {processing_time:.3f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error in ensemble processing: {e}")
            raise
    
    async def process_image_fast(self, image: np.ndarray, 
                               resolution_mode: Optional[str] = None) -> Dict[str, Any]:
        """
        Optimierte Schnellverarbeitung mit DeepSeek in single-mode
        
        Args:
            image: Eingabebild als numpy array
            resolution_mode: Auflösungsmodus (überschreibt Standard)
            
        Returns:
            Fast-OCR-Ergebnis
        """
        if not self.is_initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        start_time = time.time()
        self.total_requests += 1
        
        try:
            # Verwende angegebenen oder Standard-Resolution-Mode
            mode = resolution_mode or self.resolution_mode
            
            logger.info(f"Starting fast OCR processing with mode: {mode}")
            
            # Verwende Ensemble-Processor im Fast-Mode
            result = await self.ensemble_processor.process_fast(image, mode)
            
            # Aktualisiere Performance-Metriken
            processing_time = time.time() - start_time
            self.total_processing_time += processing_time
            self.average_processing_time = self.total_processing_time / self.total_requests
            
            # Erweitere Ergebnis mit zusätzlichen Metriken
            result.update({
                "processing_mode": "fast",
                "system_metrics": {
                    "total_requests": self.total_requests,
                    "average_processing_time": self.average_processing_time,
                    "model_info": self.model_info
                }
            })
            
            logger.info(f"Fast processing completed in {processing_time:.3f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error in fast processing: {e}")
            raise
    
    def extract_numbers(self, text: str) -> List[str]:
        """
        Extrahiert 8-stellige Nummern aus Text mit Regex-Pattern
        
        Args:
            text: Eingabetext
            
        Returns:
            Liste der gefundenen 8-stelligen Nummern
        """
        if not self.number_extractor:
            logger.warning("Number extractor not initialized, using fallback")
            return self._fallback_number_extraction(text)
        
        return self.number_extractor.extract_numbers(text)
    
    async def get_health_status(self) -> Dict[str, Any]:
        """
        Gibt detaillierten System-Status zurück
        
        Returns:
            Health-Status mit System-Metriken
        """
        try:
            # GPU-Status
            gpu_available = torch.cuda.is_available()
            gpu_info = {}
            if gpu_available:
                try:
                    gpus = GPUtil.getGPUs()
                    if gpus:
                        gpu = gpus[0]
                        gpu_info = {
                            "name": gpu.name,
                            "memory_total": f"{gpu.memoryTotal}MB",
                            "memory_used": f"{gpu.memoryUsed}MB",
                            "memory_free": f"{gpu.memoryFree}MB",
                            "load": f"{gpu.load * 100:.1f}%",
                            "temperature": f"{gpu.temperature}°C"
                        }
                except Exception as e:
                    logger.warning(f"Could not get GPU info: {e}")
                    gpu_info = {"error": str(e)}
            
            # CPU und Memory-Status
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            # System-Uptime
            uptime = time.time() - (self.startup_time or time.time())
            
            return {
                "status": "healthy" if self.is_initialized else "initializing",
                "model_loaded": self.is_initialized,
                "gpu_available": gpu_available,
                "gpu_info": gpu_info,
                "memory_usage": {
                    "total": f"{memory.total / (1024**3):.1f}GB",
                    "available": f"{memory.available / (1024**3):.1f}GB",
                    "used": f"{memory.used / (1024**3):.1f}GB",
                    "percent": f"{memory.percent:.1f}%"
                },
                "cpu_usage": f"{cpu_percent:.1f}%",
                "uptime_seconds": uptime,
                "performance_metrics": {
                    "total_requests": self.total_requests,
                    "average_processing_time": self.average_processing_time,
                    "startup_time": self.startup_time
                },
                "model_info": self.model_info
            }
            
        except Exception as e:
            logger.error(f"Error getting health status: {e}")
            return {
                "status": "error",
                "error": str(e),
                "model_loaded": False,
                "gpu_available": False
            }
    
    async def _initialize_core_components(self):
        """Initialisiert Core-Model-Komponenten"""
        try:
            logger.info("Initializing core model components...")
            
            # Lade Tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            
            # Lade Modell mit vLLM für optimale Performance
            self.model = LLM(
                model=self.model_path,
                trust_remote_code=True,
                gpu_memory_utilization=0.8,
                max_model_len=2048,
                dtype="half"  # FP16 für bessere Performance
            )
            
            logger.info("Core model components initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing core components: {e}")
            raise
    
    async def _initialize_ensemble_processor(self):
        """Initialisiert Ensemble-Processor"""
        try:
            from core.ensemble import EnsembleProcessor
            
            self.ensemble_processor = EnsembleProcessor(self.model_path)
            await self.ensemble_processor.initialize_model()
            
            logger.info("Ensemble processor initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing ensemble processor: {e}")
            raise
    
    async def _initialize_preprocessing(self):
        """Initialisiert Preprocessing-Module"""
        try:
            from core.preprocessing import ImagePreprocessor
            
            self.preprocessor = ImagePreprocessor()
            
            logger.info("Preprocessing modules initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing preprocessing: {e}")
            raise
    
    async def _initialize_grounding(self):
        """Initialisiert Grounding-Processor"""
        try:
            from utils.grounding import GroundingProcessor
            
            self.grounding_processor = GroundingProcessor()
            
            logger.info("Grounding processor initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing grounding processor: {e}")
            raise
    
    async def _initialize_number_extractor(self):
        """Initialisiert Number-Extractor"""
        try:
            from utils.number_extraction import NumberExtractor
            
            self.number_extractor = NumberExtractor()
            
            logger.info("Number extractor initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing number extractor: {e}")
            raise
    
    async def _system_warmup(self):
        """Führt System-Warmup durch"""
        try:
            logger.info("Performing system warmup...")
            
            # Erstelle Test-Bild für Warmup
            test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
            
            # Warmup mit Fast-Mode
            await self.process_image_fast(test_image, "tiny")
            
            logger.info("System warmup completed successfully")
            
        except Exception as e:
            logger.warning(f"System warmup failed: {e}")
            # Warmup-Fehler sind nicht kritisch
    
    async def _collect_system_info(self) -> Dict[str, Any]:
        """Sammelt System-Informationen"""
        try:
            info = {
                "model_path": self.model_path,
                "resolution_mode": self.resolution_mode,
                "pytorch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "python_version": f"{psutil.sys.version_info.major}.{psutil.sys.version_info.minor}.{psutil.sys.version_info.micro}"
            }
            
            if torch.cuda.is_available():
                info["current_device"] = torch.cuda.current_device()
                info["device_name"] = torch.cuda.get_device_name()
            
            return info
            
        except Exception as e:
            logger.warning(f"Could not collect all system info: {e}")
            return {"error": str(e)}
    
    def _fallback_number_extraction(self, text: str) -> List[str]:
        """Fallback-Nummernextraktion ohne NumberExtractor"""
        import re
        
        # Einfaches Pattern für 8-stellige Nummern
        pattern = re.compile(r'\b\d{8}(?:-\d)?\b')
        matches = pattern.findall(text)
        
        # Normalisiere Format
        numbers = []
        for match in matches:
            if '-' in match:
                numbers.append(match)
            else:
                numbers.append(f"{match}-0")
        
        return list(set(numbers))  # Entferne Duplikate
