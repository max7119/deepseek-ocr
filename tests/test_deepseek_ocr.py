import pytest
import asyncio
import numpy as np
import base64
import io
from PIL import Image
from unittest.mock import Mock, patch, AsyncMock
import json

from core.deepseek_processor import DeepSeekOCRProcessor
from core.preprocessing import ImagePreprocessor
from core.ensemble import EnsembleProcessor
from utils.number_extraction import NumberExtractor
from utils.grounding import GroundingProcessor
from models.response_models import OCRRequest, OCRResponse, HealthResponse


class TestImagePreprocessor:
    """Tests für die Bildvorverarbeitung"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.preprocessor = ImagePreprocessor()
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    def test_decode_base64_image(self):
        """Test für Base64-Bilddekodierung"""
        # Erstelle Test-Bild
        pil_image = Image.fromarray(self.test_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Teste Dekodierung
        decoded_image = self.preprocessor.decode_base64_image(image_base64)
        
        assert decoded_image.shape == (100, 100, 3)
        assert decoded_image.dtype == np.uint8
    
    def test_decode_base64_image_with_data_url(self):
        """Test für Base64-Dekodierung mit Data URL"""
        # Erstelle Test-Bild mit Data URL
        pil_image = Image.fromarray(self.test_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        data_url = f"data:image/png;base64,{image_base64}"
        
        # Teste Dekodierung
        decoded_image = self.preprocessor.decode_base64_image(data_url)
        
        assert decoded_image.shape == (100, 100, 3)
    
    def test_deepseek_preprocessing(self):
        """Test für DeepSeek-Preprocessing"""
        processed_image = self.preprocessor.deepseek_preprocessing(self.test_image, "base")
        
        assert processed_image.shape[0] <= 768  # Base-Mode Größe
        assert processed_image.shape[1] <= 768
        assert len(processed_image.shape) == 3
    
    def test_create_opencv_variants(self):
        """Test für OpenCV-Varianten-Erstellung"""
        variants = self.preprocessor.create_opencv_variants(self.test_image)
        
        assert len(variants) >= 5  # Mindestens 5 Varianten
        for variant in variants:
            assert variant.shape == self.test_image.shape
            assert variant.dtype == np.uint8
    
    def test_create_pil_variants(self):
        """Test für PIL-Varianten-Erstellung"""
        variants = self.preprocessor.create_pil_variants(self.test_image)
        
        assert len(variants) >= 3  # Mindestens 3 Varianten
        for variant in variants:
            assert variant.shape == self.test_image.shape
            assert variant.dtype == np.uint8
    
    def test_extract_roi_regions(self):
        """Test für ROI-Region-Extraktion"""
        roi_regions = self.preprocessor.extract_roi_regions(self.test_image, max_regions=3)
        
        assert len(roi_regions) <= 3
        for roi in roi_regions:
            assert len(roi.shape) == 3  # RGB-Bild
            assert roi.dtype == np.uint8
    
    def test_invalid_image_data(self):
        """Test für ungültige Bilddaten"""
        with pytest.raises(ValueError):
            self.preprocessor.decode_base64_image("invalid_base64_data")


class TestNumberExtractor:
    """Tests für die Nummernextraktion"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.extractor = NumberExtractor()
    
    def test_extract_numbers_8digit_with_dash(self):
        """Test für 8-stellige Nummern mit Bindestrich"""
        text = "Document number: 12345678-9"
        numbers = self.extractor.extract_numbers(text)
        
        assert "12345678-9" in numbers
    
    def test_extract_numbers_8digit_with_space(self):
        """Test für 8-stellige Nummern mit Leerzeichen"""
        text = "Document number: 12345678 9"
        numbers = self.extractor.extract_numbers(text)
        
        assert "12345678-9" in numbers
    
    def test_extract_numbers_9digit(self):
        """Test für 9-stellige Nummern"""
        text = "Document number: 123456789"
        numbers = self.extractor.extract_numbers(text)
        
        assert "12345678-9" in numbers
    
    def test_extract_numbers_8digit_only(self):
        """Test für 8-stellige Nummern allein"""
        text = "Document number: 12345678"
        numbers = self.extractor.extract_numbers(text)
        
        assert "12345678-0" in numbers
    
    def test_extract_multiple_numbers(self):
        """Test für mehrere Nummern"""
        text = "Numbers: 12345678-9 and 87654321-0"
        numbers = self.extractor.extract_numbers(text)
        
        assert len(numbers) == 2
        assert "12345678-9" in numbers
        assert "87654321-0" in numbers
    
    def test_calculate_confidence(self):
        """Test für Confidence-Berechnung"""
        text = "Document number: 12345678-9"
        numbers = ["12345678-9"]
        confidence_scores = self.extractor.calculate_confidence(numbers, text)
        
        assert "12345678-9" in confidence_scores
        assert confidence_scores["12345678-9"] > 0
    
    def test_find_consensus(self):
        """Test für Konsens-Berechnung"""
        all_numbers = [
            ["12345678-9", "87654321-0"],
            ["12345678-9"],
            ["12345678-9", "11111111-1"],
            ["12345678-9"]
        ]
        
        consensus_numbers, consensus_strength = self.extractor.find_consensus(all_numbers)
        
        assert "12345678-9" in consensus_numbers
        assert consensus_strength > 50  # Sollte hohen Konsens haben
    
    def test_empty_text(self):
        """Test für leeren Text"""
        numbers = self.extractor.extract_numbers("")
        assert numbers == []
    
    def test_no_numbers(self):
        """Test für Text ohne Nummern"""
        text = "This text contains no numbers"
        numbers = self.extractor.extract_numbers(text)
        assert numbers == []


class TestGroundingProcessor:
    """Tests für den Grounding-Processor"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.grounding_processor = GroundingProcessor()
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    def test_extract_with_grounding(self):
        """Test für Grounding-Extraktion"""
        ocr_text = "Document number: <|grounding|><|ref|>12345678-9<|/ref|><|/grounding|>"
        grounding_boxes = self.grounding_processor.extract_with_grounding(
            self.test_image, ocr_text
        )
        
        assert len(grounding_boxes) >= 0  # Kann leer sein wenn keine Koordinaten
    
    def test_extract_coordinates(self):
        """Test für Koordinaten-Extraktion"""
        # Test verschiedene Koordinaten-Formate
        test_cases = [
            "12345678-9 [100, 200, 150, 30]",
            "12345678-9 (100, 200, 150, 30)",
            "12345678-9 100, 200, 150, 30"
        ]
        
        for test_case in test_cases:
            coords = self.grounding_processor._extract_coordinates(test_case)
            if coords:  # Koordinaten gefunden
                assert len(coords) == 4
                assert all(coord >= 0 for coord in coords)
    
    def test_calculate_grounding_confidence(self):
        """Test für Grounding-Confidence-Berechnung"""
        text = "12345678-9 [100, 200, 150, 30]"
        confidence = self.grounding_processor._calculate_grounding_confidence(text)
        
        assert 0 <= confidence <= 100
    
    def test_create_grounding_prompts(self):
        """Test für Grounding-Prompt-Erstellung"""
        prompts = self.grounding_processor.create_grounding_prompts()
        
        assert len(prompts) >= 3
        for prompt in prompts:
            assert "<|grounding|>" in prompt
            assert "<|ref|>" in prompt
    
    def test_validate_grounding_result(self):
        """Test für Grounding-Ergebnis-Validierung"""
        grounding_boxes = [
            {"text": "12345678-9", "bbox": [10, 10, 50, 20], "confidence": 90.0},
            {"text": "87654321-0", "bbox": [1000, 1000, 50, 20], "confidence": 80.0},  # Ungültig
            {"text": "11111111-1", "bbox": [20, 20, 5, 5], "confidence": 70.0}  # Zu klein
        ]
        
        validated = self.grounding_processor.validate_grounding_result(
            grounding_boxes, (100, 100, 3)
        )
        
        assert len(validated) == 1  # Nur eine gültige Box
        assert validated[0]["text"] == "12345678-9"


class TestDeepSeekOCRProcessor:
    """Tests für den Haupt-DeepSeek-OCR-Processor"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.processor = DeepSeekOCRProcessor()
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    @pytest.mark.asyncio
    async def test_initialize(self):
        """Test für Processor-Initialisierung"""
        with patch('core.deepseek_processor.EnsembleProcessor') as mock_ensemble:
            mock_ensemble.return_value.initialize_model = AsyncMock()
            
            result = await self.processor.initialize()
            
            assert result["status"] == "success"
            assert self.processor.is_initialized
    
    @pytest.mark.asyncio
    async def test_process_image_ensemble_not_initialized(self):
        """Test für Ensemble-Verarbeitung ohne Initialisierung"""
        with pytest.raises(RuntimeError):
            await self.processor.process_image_ensemble(self.test_image)
    
    @pytest.mark.asyncio
    async def test_process_image_fast_not_initialized(self):
        """Test für Fast-Verarbeitung ohne Initialisierung"""
        with pytest.raises(RuntimeError):
            await self.processor.process_image_fast(self.test_image)
    
    def test_extract_numbers(self):
        """Test für Nummernextraktion"""
        text = "Document number: 12345678-9"
        numbers = self.processor.extract_numbers(text)
        
        assert "12345678-9" in numbers
    
    def test_fallback_number_extraction(self):
        """Test für Fallback-Nummernextraktion"""
        # Simuliere fehlenden NumberExtractor
        self.processor.number_extractor = None
        
        text = "Document number: 12345678-9"
        numbers = self.processor.extract_numbers(text)
        
        assert "12345678-9" in numbers
    
    @pytest.mark.asyncio
    async def test_get_health_status(self):
        """Test für Health-Status"""
        health_data = await self.processor.get_health_status()
        
        assert "status" in health_data
        assert "model_loaded" in health_data
        assert "gpu_available" in health_data


class TestEnsembleProcessor:
    """Tests für den Ensemble-Processor"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.ensemble_processor = EnsembleProcessor()
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    @pytest.mark.asyncio
    async def test_initialize_model(self):
        """Test für Modell-Initialisierung"""
        with patch('core.ensemble.AutoTokenizer') as mock_tokenizer, \
             patch('core.ensemble.LLM') as mock_llm:
            
            mock_tokenizer.from_pretrained.return_value = Mock()
            mock_llm.return_value = Mock()
            
            await self.ensemble_processor.initialize_model()
            
            assert self.ensemble_processor.tokenizer is not None
            assert self.ensemble_processor.model is not None
    
    def test_resolution_modes(self):
        """Test für Resolution-Modi"""
        assert "tiny" in self.ensemble_processor.resolution_modes
        assert "small" in self.ensemble_processor.resolution_modes
        assert "base" in self.ensemble_processor.resolution_modes
        assert "large" in self.ensemble_processor.resolution_modes
        assert "gundam" in self.ensemble_processor.resolution_modes
    
    def test_extraction_prompts(self):
        """Test für Extraktions-Prompts"""
        assert len(self.ensemble_processor.extraction_prompts) >= 3
        for prompt in self.ensemble_processor.extraction_prompts:
            assert isinstance(prompt, str)
            assert len(prompt) > 0
    
    def test_grounding_prompts(self):
        """Test für Grounding-Prompts"""
        assert len(self.ensemble_processor.grounding_prompts) >= 3
        for prompt in self.ensemble_processor.grounding_prompts:
            assert "<|grounding|>" in prompt
            assert "<|ref|>" in prompt


class TestAPIEndpoints:
    """Tests für API-Endpoints"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        pil_image = Image.fromarray(self.test_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        self.image_base64 = base64.b64encode(buffer.getvalue()).decode()
    
    def test_ocr_request_model(self):
        """Test für OCR-Request-Modell"""
        request = OCRRequest(
            image_data=self.image_base64,
            resolution_mode="base",
            ensemble_mode=True
        )
        
        assert request.image_data == self.image_base64
        assert request.resolution_mode == "base"
        assert request.ensemble_mode is True
    
    def test_ocr_response_model(self):
        """Test für OCR-Response-Modell"""
        response = OCRResponse(
            numbers=["12345678-9"],
            confidence_scores={"12345678-9": 95.0},
            consensus_strength=95.0,
            raw_text="Document number: 12345678-9",
            total_variants_processed=5,
            resolution_modes_used=["base"],
            grounding_boxes=[],
            processing_time_ms=1000.0,
            model_info={"model_path": "deepseek-ai/deepseek-ocr"}
        )
        
        assert len(response.numbers) == 1
        assert response.numbers[0] == "12345678-9"
        assert response.confidence_scores["12345678-9"] == 95.0
        assert response.consensus_strength == 95.0
    
    def test_health_response_model(self):
        """Test für Health-Response-Modell"""
        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            gpu_available=True,
            memory_usage={"total": "32GB", "used": "16GB"},
            uptime_seconds=3600.0
        )
        
        assert response.status == "healthy"
        assert response.model_loaded is True
        assert response.gpu_available is True


class TestIntegration:
    """Integration-Tests"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.test_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
        # Füge etwas Text hinzu (simuliert)
        self.test_image[50:70, 50:150] = 0  # Schwarzer Balken
    
    @pytest.mark.asyncio
    async def test_full_pipeline(self):
        """Test für die vollständige Pipeline"""
        # Mock alle externen Abhängigkeiten
        with patch('core.deepseek_processor.AutoTokenizer') as mock_tokenizer, \
             patch('core.deepseek_processor.LLM') as mock_llm, \
             patch('core.ensemble.EnsembleProcessor') as mock_ensemble:
            
            # Setup Mocks
            mock_tokenizer.from_pretrained.return_value = Mock()
            mock_llm.return_value = Mock()
            mock_ensemble.return_value.initialize_model = AsyncMock()
            mock_ensemble.return_value.process_ensemble = AsyncMock(return_value={
                "numbers": ["12345678-9"],
                "confidence_scores": {"12345678-9": 95.0},
                "consensus_strength": 95.0,
                "raw_text": "Document number: 12345678-9",
                "total_variants_processed": 5,
                "resolution_modes_used": ["base"],
                "grounding_boxes": [],
                "processing_time_ms": 1000.0,
                "model_info": {"model_path": "deepseek-ai/deepseek-ocr"}
            })
            
            # Teste Pipeline
            processor = DeepSeekOCRProcessor()
            await processor.initialize()
            
            result = await processor.process_image_ensemble(self.test_image)
            
            assert result["numbers"] == ["12345678-9"]
            assert result["consensus_strength"] == 95.0
    
    def test_error_handling(self):
        """Test für Error Handling"""
        from utils.error_handling import DeepSeekOCRError, ModelInitializationError
        
        # Test Base Error
        error = DeepSeekOCRError("Test error", "TEST_ERROR")
        assert error.message == "Test error"
        assert error.error_code == "TEST_ERROR"
        
        # Test Specific Error
        error = ModelInitializationError("Model failed to load")
        assert error.message == "Model failed to load"
        assert error.error_code == "MODEL_INIT_ERROR"


# Performance Tests
class TestPerformance:
    """Performance-Tests"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.test_image = np.ones((500, 500, 3), dtype=np.uint8) * 255
    
    def test_preprocessing_performance(self):
        """Test für Preprocessing-Performance"""
        preprocessor = ImagePreprocessor()
        
        import time
        start_time = time.time()
        
        variants = preprocessor.create_opencv_variants(self.test_image)
        
        processing_time = time.time() - start_time
        
        assert processing_time < 5.0  # Sollte unter 5 Sekunden sein
        assert len(variants) >= 5
    
    def test_number_extraction_performance(self):
        """Test für Nummernextraktion-Performance"""
        extractor = NumberExtractor()
        
        # Großer Text mit vielen Nummern
        text = " ".join([f"Document {i}: {12345678 + i}-{i % 10}" for i in range(100)])
        
        import time
        start_time = time.time()
        
        numbers = extractor.extract_numbers(text)
        
        processing_time = time.time() - start_time
        
        assert processing_time < 1.0  # Sollte unter 1 Sekunde sein
        assert len(numbers) > 0


# Fixtures für Tests
@pytest.fixture
def sample_image():
    """Fixture für Test-Bild"""
    return np.ones((100, 100, 3), dtype=np.uint8) * 255


@pytest.fixture
def sample_base64_image():
    """Fixture für Base64-kodiertes Test-Bild"""
    image = np.ones((100, 100, 3), dtype=np.uint8) * 255
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def sample_text_with_numbers():
    """Fixture für Text mit Nummern"""
    return "Document number: 12345678-9, Reference: 87654321-0"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
