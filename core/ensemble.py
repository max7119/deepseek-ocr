import asyncio
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from collections import Counter
import time
from concurrent.futures import ThreadPoolExecutor
import torch
from transformers import AutoTokenizer, AutoModel
from vllm import LLM


logger = logging.getLogger(__name__)


class EnsembleProcessor:
    """Multi-Resolution und Multi-Preprocessing Ensemble-Strategie für DeepSeek-OCR"""
    
    def __init__(self, model_path: str = "deepseek-ai/deepseek-ocr"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Resolution-Modi mit Token-Limits
        self.resolution_modes = {
            "tiny": {"size": (512, 512), "tokens": 64, "priority": 1},
            "small": {"size": (640, 640), "tokens": 100, "priority": 2},
            "base": {"size": (768, 768), "tokens": 256, "priority": 3},
            "large": {"size": (1024, 1024), "tokens": 400, "priority": 4},
            "gundam": {"size": (1280, 1280), "tokens": 800, "priority": 5}
        }
        
        # Spezialisierte Prompts für Nummernextraktion
        self.extraction_prompts = [
            "Extract all 8-digit numbers with following digit from this document",
            "Identify document numbers in format XXXXXXXX-X",
            "OCR with focus on numerical sequences",
            "Find all 8-digit numbers and provide their exact locations",
            "Extract numbers with spatial awareness using grounding tags"
        ]
        
        # Grounding-Prompts für räumliche Lokalisierung
        self.grounding_prompts = [
            "Extract all 8-digit numbers with following digit from this document. Use <|grounding|> tags to mark locations: <|grounding|><|ref|>NUMBER<|/ref|><|/grounding|>",
            "Identify document numbers in format XXXXXXXX-X. Provide spatial coordinates: <|grounding|><|ref|>DOCUMENT_NUMBER<|/ref|><|/grounding|>",
            "OCR with focus on numerical sequences. Mark 8-digit numbers with bounding boxes: <|grounding|><|ref|>NUMERIC_SEQUENCE<|/ref|><|/grounding|>",
            "Find all 8-digit numbers and provide their exact locations in the image: <|grounding|><|ref|>LOCATED_NUMBER<|/ref|><|/grounding|>",
            "Extract numbers with spatial awareness. Use grounding tags for precise localization: <|grounding|><|ref|>SPATIAL_NUMBER<|/ref|><|/grounding|>"
        ]
    
    async def initialize_model(self):
        """Initialisiert das DeepSeek-OCR Modell"""
        try:
            logger.info("Initializing DeepSeek-OCR model...")
            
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
            
            logger.info("DeepSeek-OCR model initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing model: {e}")
            raise
    
    async def process_ensemble(self, image: np.ndarray, 
                            use_grounding: bool = True) -> Dict[str, Any]:
        """
        Ensemble-Verarbeitung mit maximaler Genauigkeit
        
        Args:
            image: Eingabebild
            use_grounding: Verwende Grounding für räumliche Lokalisierung
            
        Returns:
            Ensemble-Ergebnis mit Konsens
        """
        start_time = time.time()
        
        try:
            # 1. Multi-Resolution Ensemble
            resolution_results = await self._multi_resolution_ensemble(image)
            
            # 2. Multi-Preprocessing Ensemble
            preprocessing_results = await self._multi_preprocessing_ensemble(image)
            
            # 3. Grounding-basierte Extraktion (optional)
            grounding_results = []
            if use_grounding:
                grounding_results = await self._grounding_ensemble(image)
            
            # 4. ROI-basierte Extraktion
            roi_results = await self._roi_ensemble(image)
            
            # 5. Konsens-Berechnung
            all_results = (resolution_results + preprocessing_results + 
                          grounding_results + roi_results)
            
            consensus_result = self._calculate_consensus(all_results)
            
            processing_time = (time.time() - start_time) * 1000
            
            # Erstelle finales Ergebnis
            result = {
                "numbers": consensus_result["numbers"],
                "confidence_scores": consensus_result["confidence_scores"],
                "consensus_strength": consensus_result["consensus_strength"],
                "raw_text": consensus_result["raw_text"],
                "total_variants_processed": len(all_results),
                "resolution_modes_used": list(self.resolution_modes.keys()),
                "grounding_boxes": consensus_result.get("grounding_boxes", []),
                "processing_time_ms": processing_time,
                "model_info": {
                    "model_path": self.model_path,
                    "ensemble_mode": True,
                    "grounding_enabled": use_grounding
                }
            }
            
            logger.info(f"Ensemble processing completed in {processing_time:.1f}ms")
            return result
            
        except Exception as e:
            logger.error(f"Error in ensemble processing: {e}")
            raise
    
    async def process_fast(self, image: np.ndarray, 
                          resolution_mode: str = "base") -> Dict[str, Any]:
        """
        Optimierte Schnellverarbeitung mit DeepSeek in single-mode
        
        Args:
            image: Eingabebild
            resolution_mode: Auflösungsmodus für schnelle Verarbeitung
            
        Returns:
            Fast-Processing-Ergebnis
        """
        start_time = time.time()
        
        try:
            # Verwende nur einen Resolution-Mode für Geschwindigkeit
            mode_config = self.resolution_modes.get(resolution_mode, 
                                                  self.resolution_modes["base"])
            
            # Einfache Vorverarbeitung
            processed_image = await self._preprocess_for_mode(image, resolution_mode)
            
            # Single-Pass DeepSeek-Inferenz
            ocr_result = await self._single_pass_ocr(processed_image, 
                                                   self.extraction_prompts[0])
            
            # Nummernextraktion
            from utils.number_extraction import NumberExtractor
            extractor = NumberExtractor()
            numbers = extractor.extract_numbers(ocr_result["text"])
            confidence_scores = extractor.calculate_confidence(numbers, ocr_result["text"])
            
            processing_time = (time.time() - start_time) * 1000
            
            result = {
                "numbers": numbers,
                "confidence_scores": confidence_scores,
                "consensus_strength": max(confidence_scores.values()) if confidence_scores else 0.0,
                "raw_text": ocr_result["text"],
                "total_variants_processed": 1,
                "resolution_modes_used": [resolution_mode],
                "grounding_boxes": [],
                "processing_time_ms": processing_time,
                "model_info": {
                    "model_path": self.model_path,
                    "ensemble_mode": False,
                    "resolution_mode": resolution_mode
                }
            }
            
            logger.info(f"Fast processing completed in {processing_time:.1f}ms")
            return result
            
        except Exception as e:
            logger.error(f"Error in fast processing: {e}")
            raise
    
    async def _multi_resolution_ensemble(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Multi-Resolution Ensemble-Verarbeitung"""
        results = []
        
        try:
            # Verarbeite mit allen Resolution-Modi
            tasks = []
            for mode_name, mode_config in self.resolution_modes.items():
                task = self._process_resolution_mode(image, mode_name)
                tasks.append(task)
            
            # Parallele Ausführung
            mode_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filtere erfolgreiche Ergebnisse
            for i, result in enumerate(mode_results):
                if isinstance(result, dict) and "text" in result:
                    results.append(result)
                else:
                    logger.warning(f"Resolution mode {list(self.resolution_modes.keys())[i]} failed: {result}")
            
            logger.info(f"Multi-resolution ensemble completed with {len(results)} successful modes")
            
        except Exception as e:
            logger.error(f"Error in multi-resolution ensemble: {e}")
        
        return results
    
    async def _multi_preprocessing_ensemble(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Multi-Preprocessing Ensemble-Verarbeitung"""
        results = []
        
        try:
            from core.preprocessing import ImagePreprocessor
            preprocessor = ImagePreprocessor()
            
            # Erstelle OpenCV-Varianten
            opencv_variants = preprocessor.create_opencv_variants(image)
            
            # Erstelle PIL-Varianten
            pil_variants = preprocessor.create_pil_variants(image)
            
            # Kombiniere alle Varianten
            all_variants = opencv_variants + pil_variants
            
            # Verarbeite jede Variante
            tasks = []
            for i, variant in enumerate(all_variants[:10]):  # Limit auf 10 Varianten
                task = self._process_preprocessing_variant(variant, f"variant_{i}")
                tasks.append(task)
            
            # Parallele Ausführung
            variant_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filtere erfolgreiche Ergebnisse
            for result in variant_results:
                if isinstance(result, dict) and "text" in result:
                    results.append(result)
            
            logger.info(f"Multi-preprocessing ensemble completed with {len(results)} successful variants")
            
        except Exception as e:
            logger.error(f"Error in multi-preprocessing ensemble: {e}")
        
        return results
    
    async def _grounding_ensemble(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Grounding-basierte Ensemble-Verarbeitung"""
        results = []
        
        try:
            # Verarbeite mit verschiedenen Grounding-Prompts
            tasks = []
            for i, prompt in enumerate(self.grounding_prompts):
                task = self._process_grounding_prompt(image, prompt, f"grounding_{i}")
                tasks.append(task)
            
            # Parallele Ausführung
            grounding_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filtere erfolgreiche Ergebnisse
            for result in grounding_results:
                if isinstance(result, dict) and "text" in result:
                    results.append(result)
            
            logger.info(f"Grounding ensemble completed with {len(results)} successful prompts")
            
        except Exception as e:
            logger.error(f"Error in grounding ensemble: {e}")
        
        return results
    
    async def _roi_ensemble(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """ROI-basierte Ensemble-Verarbeitung"""
        results = []
        
        try:
            from core.preprocessing import ImagePreprocessor
            preprocessor = ImagePreprocessor()
            
            # Extrahiere ROI-Regionen
            roi_regions = preprocessor.extract_roi_regions(image, max_regions=5)
            
            # Verarbeite jede ROI-Region
            tasks = []
            for i, roi in enumerate(roi_regions):
                task = self._process_roi_region(roi, f"roi_{i}")
                tasks.append(task)
            
            # Parallele Ausführung
            roi_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filtere erfolgreiche Ergebnisse
            for result in roi_results:
                if isinstance(result, dict) and "text" in result:
                    results.append(result)
            
            logger.info(f"ROI ensemble completed with {len(results)} successful regions")
            
        except Exception as e:
            logger.error(f"Error in ROI ensemble: {e}")
        
        return results
    
    async def _process_resolution_mode(self, image: np.ndarray, mode: str) -> Dict[str, Any]:
        """Verarbeitet ein Bild mit einem spezifischen Resolution-Mode"""
        try:
            # Vorverarbeitung für den Mode
            processed_image = await self._preprocess_for_mode(image, mode)
            
            # OCR-Verarbeitung
            ocr_result = await self._single_pass_ocr(processed_image, 
                                                   self.extraction_prompts[0])
            
            return {
                "text": ocr_result["text"],
                "mode": mode,
                "confidence": ocr_result.get("confidence", 0.0),
                "processing_time": ocr_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"Error processing resolution mode {mode}: {e}")
            raise
    
    async def _process_preprocessing_variant(self, variant: np.ndarray, 
                                           variant_name: str) -> Dict[str, Any]:
        """Verarbeitet eine Preprocessing-Variante"""
        try:
            # OCR-Verarbeitung der Variante
            ocr_result = await self._single_pass_ocr(variant, 
                                                   self.extraction_prompts[1])
            
            return {
                "text": ocr_result["text"],
                "variant": variant_name,
                "confidence": ocr_result.get("confidence", 0.0),
                "processing_time": ocr_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"Error processing preprocessing variant {variant_name}: {e}")
            raise
    
    async def _process_grounding_prompt(self, image: np.ndarray, prompt: str, 
                                      prompt_name: str) -> Dict[str, Any]:
        """Verarbeitet ein Bild mit einem Grounding-Prompt"""
        try:
            # OCR-Verarbeitung mit Grounding
            ocr_result = await self._single_pass_ocr(image, prompt)
            
            return {
                "text": ocr_result["text"],
                "prompt": prompt_name,
                "confidence": ocr_result.get("confidence", 0.0),
                "grounding_boxes": ocr_result.get("grounding_boxes", []),
                "processing_time": ocr_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"Error processing grounding prompt {prompt_name}: {e}")
            raise
    
    async def _process_roi_region(self, roi: np.ndarray, roi_name: str) -> Dict[str, Any]:
        """Verarbeitet eine ROI-Region"""
        try:
            # OCR-Verarbeitung der ROI
            ocr_result = await self._single_pass_ocr(roi, 
                                                   self.extraction_prompts[2])
            
            return {
                "text": ocr_result["text"],
                "roi": roi_name,
                "confidence": ocr_result.get("confidence", 0.0),
                "processing_time": ocr_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"Error processing ROI region {roi_name}: {e}")
            raise
    
    async def _preprocess_for_mode(self, image: np.ndarray, mode: str) -> np.ndarray:
        """Vorverarbeitung für einen spezifischen Mode"""
        from core.preprocessing import ImagePreprocessor
        preprocessor = ImagePreprocessor()
        return preprocessor.deepseek_preprocessing(image, mode)
    
    async def _single_pass_ocr(self, image: np.ndarray, prompt: str) -> Dict[str, Any]:
        """Single-Pass OCR-Verarbeitung mit DeepSeek"""
        try:
            if not self.model or not self.tokenizer:
                raise RuntimeError("Model not initialized")
            
            # Konvertiere Bild zu Base64 für DeepSeek
            import base64
            import io
            from PIL import Image
            
            pil_image = Image.fromarray(image)
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            
            # Erstelle Prompt für DeepSeek
            full_prompt = f"<|image|>{image_base64}<|end|>{prompt}"
            
            # Tokenisierung
            inputs = self.tokenizer(full_prompt, return_tensors="pt")
            
            # Inferenz mit vLLM
            start_time = time.time()
            
            # Verwende vLLM für optimale Performance
            outputs = self.model.generate(
                inputs.input_ids,
                max_tokens=512,
                temperature=0.1,
                top_p=0.9
            )
            
            processing_time = time.time() - start_time
            
            # Dekodiere Output
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extrahiere OCR-Text (entferne Prompt-Teil)
            ocr_text = generated_text.replace(full_prompt, "").strip()
            
            return {
                "text": ocr_text,
                "confidence": 0.8,  # Placeholder - könnte aus Modell-Output extrahiert werden
                "processing_time": processing_time,
                "grounding_boxes": []  # Placeholder für Grounding-Ergebnisse
            }
            
        except Exception as e:
            logger.error(f"Error in single-pass OCR: {e}")
            raise
    
    def _calculate_consensus(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Berechnet Konsens aus allen Ensemble-Ergebnissen"""
        try:
            from utils.number_extraction import NumberExtractor
            extractor = NumberExtractor()
            
            # Sammle alle Texte
            all_texts = [result["text"] for result in all_results if "text" in result]
            
            # Extrahiere Nummern aus allen Texten
            all_numbers = []
            for text in all_texts:
                numbers = extractor.extract_numbers(text)
                all_numbers.append(numbers)
            
            # Berechne Konsens
            consensus_numbers, consensus_strength = extractor.find_consensus(all_numbers)
            
            # Berechne Confidence-Scores
            combined_text = " ".join(all_texts)
            confidence_scores = extractor.calculate_confidence(consensus_numbers, combined_text)
            
            # Sammle Grounding-Boxen
            all_grounding_boxes = []
            for result in all_results:
                if "grounding_boxes" in result:
                    all_grounding_boxes.extend(result["grounding_boxes"])
            
            return {
                "numbers": consensus_numbers,
                "confidence_scores": confidence_scores,
                "consensus_strength": consensus_strength,
                "raw_text": combined_text,
                "grounding_boxes": all_grounding_boxes
            }
            
        except Exception as e:
            logger.error(f"Error calculating consensus: {e}")
            return {
                "numbers": [],
                "confidence_scores": {},
                "consensus_strength": 0.0,
                "raw_text": "",
                "grounding_boxes": []
            }
