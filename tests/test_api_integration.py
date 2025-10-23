import pytest
import requests
import base64
import io
import numpy as np
from PIL import Image
import time
import json


class TestAPIIntegration:
    """Integration-Tests für die API"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.base_url = "http://localhost:8000"
        self.api_url = f"{self.base_url}/api/v1"
        
        # Erstelle Test-Bild
        self.test_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
        # Füge einen schwarzen Balken hinzu (simuliert Text)
        self.test_image[50:70, 50:150] = 0
        
        # Konvertiere zu Base64
        pil_image = Image.fromarray(self.test_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        self.image_base64 = base64.b64encode(buffer.getvalue()).decode()
    
    def test_server_health(self):
        """Test für Server-Gesundheit"""
        response = requests.get(f"{self.base_url}/health", timeout=10)
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
    
    def test_root_endpoint(self):
        """Test für Root-Endpoint"""
        response = requests.get(f"{self.base_url}/", timeout=10)
        
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "DeepSeek-OCR API"
        assert "endpoints" in data
    
    def test_health_endpoint(self):
        """Test für Health-Endpoint"""
        response = requests.get(f"{self.api_url}/health", timeout=10)
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "gpu_available" in data
    
    def test_metrics_endpoint(self):
        """Test für Metrics-Endpoint"""
        response = requests.get(f"{self.api_url}/metrics", timeout=10)
        
        assert response.status_code == 200
        data = response.json()
        assert "performance_metrics" in data or "error" in data
    
    def test_ocr_endpoint_ensemble(self):
        """Test für OCR-Endpoint im Ensemble-Modus"""
        payload = {
            "image_data": self.image_base64,
            "resolution_mode": "base",
            "ensemble_mode": True
        }
        
        response = requests.post(
            f"{self.api_url}/ocr",
            json=payload,
            timeout=30
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Prüfe Response-Struktur
        assert "numbers" in data
        assert "confidence_scores" in data
        assert "consensus_strength" in data
        assert "raw_text" in data
        assert "total_variants_processed" in data
        assert "resolution_modes_used" in data
        assert "grounding_boxes" in data
        assert "processing_time_ms" in data
        assert "model_info" in data
        
        # Prüfe Datentypen
        assert isinstance(data["numbers"], list)
        assert isinstance(data["confidence_scores"], dict)
        assert isinstance(data["consensus_strength"], (int, float))
        assert isinstance(data["raw_text"], str)
        assert isinstance(data["total_variants_processed"], int)
        assert isinstance(data["resolution_modes_used"], list)
        assert isinstance(data["grounding_boxes"], list)
        assert isinstance(data["processing_time_ms"], (int, float))
        assert isinstance(data["model_info"], dict)
    
    def test_ocr_endpoint_fast(self):
        """Test für OCR-Endpoint im Fast-Modus"""
        payload = {
            "image_data": self.image_base64,
            "resolution_mode": "base",
            "ensemble_mode": False
        }
        
        response = requests.post(
            f"{self.api_url}/ocr-fast",
            json=payload,
            timeout=30
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Prüfe Response-Struktur
        assert "numbers" in data
        assert "confidence_scores" in data
        assert "consensus_strength" in data
        assert "raw_text" in data
        assert "total_variants_processed" in data
        assert "resolution_modes_used" in data
        assert "grounding_boxes" in data
        assert "processing_time_ms" in data
        assert "model_info" in data
        
        # Fast-Modus sollte weniger Varianten verarbeiten
        assert data["total_variants_processed"] <= 5
    
    def test_invalid_image_data(self):
        """Test für ungültige Bilddaten"""
        payload = {
            "image_data": "invalid_base64_data",
            "resolution_mode": "base",
            "ensemble_mode": True
        }
        
        response = requests.post(
            f"{self.api_url}/ocr",
            json=payload,
            timeout=10
        )
        
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
    
    def test_invalid_resolution_mode(self):
        """Test für ungültigen Resolution-Mode"""
        payload = {
            "image_data": self.image_base64,
            "resolution_mode": "invalid_mode",
            "ensemble_mode": True
        }
        
        response = requests.post(
            f"{self.api_url}/ocr",
            json=payload,
            timeout=10
        )
        
        # Sollte entweder 400 (Validation Error) oder 200 (Fallback) sein
        assert response.status_code in [200, 400]
    
    def test_missing_image_data(self):
        """Test für fehlende Bilddaten"""
        payload = {
            "resolution_mode": "base",
            "ensemble_mode": True
        }
        
        response = requests.post(
            f"{self.api_url}/ocr",
            json=payload,
            timeout=10
        )
        
        assert response.status_code == 422  # Validation Error
    
    def test_performance_comparison(self):
        """Test für Performance-Vergleich zwischen Ensemble und Fast"""
        payload_base = {
            "image_data": self.image_base64,
            "resolution_mode": "base",
            "ensemble_mode": True
        }
        
        # Teste Ensemble-Modus
        start_time = time.time()
        response_ensemble = requests.post(
            f"{self.api_url}/ocr",
            json=payload_base,
            timeout=60
        )
        ensemble_time = time.time() - start_time
        
        # Teste Fast-Modus
        payload_fast = payload_base.copy()
        payload_fast["ensemble_mode"] = False
        
        start_time = time.time()
        response_fast = requests.post(
            f"{self.api_url}/ocr-fast",
            json=payload_fast,
            timeout=30
        )
        fast_time = time.time() - start_time
        
        # Beide sollten erfolgreich sein
        assert response_ensemble.status_code == 200
        assert response_fast.status_code == 200
        
        # Fast-Modus sollte schneller sein
        assert fast_time < ensemble_time
        
        # Prüfe Response-Zeiten
        ensemble_data = response_ensemble.json()
        fast_data = response_fast.json()
        
        assert ensemble_data["processing_time_ms"] > fast_data["processing_time_ms"]
    
    def test_different_resolution_modes(self):
        """Test für verschiedene Resolution-Modi"""
        modes = ["tiny", "small", "base", "large"]
        
        for mode in modes:
            payload = {
                "image_data": self.image_base64,
                "resolution_mode": mode,
                "ensemble_mode": False
            }
            
            response = requests.post(
                f"{self.api_url}/ocr-fast",
                json=payload,
                timeout=30
            )
            
            assert response.status_code == 200
            data = response.json()
            assert mode in data["resolution_modes_used"]
    
    def test_concurrent_requests(self):
        """Test für gleichzeitige Anfragen"""
        import threading
        import queue
        
        results = queue.Queue()
        errors = queue.Queue()
        
        def make_request():
            try:
                payload = {
                    "image_data": self.image_base64,
                    "resolution_mode": "base",
                    "ensemble_mode": False
                }
                
                response = requests.post(
                    f"{self.api_url}/ocr-fast",
                    json=payload,
                    timeout=30
                )
                
                results.put(response.status_code)
            except Exception as e:
                errors.put(str(e))
        
        # Starte 3 gleichzeitige Anfragen
        threads = []
        for _ in range(3):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Warte auf alle Threads
        for thread in threads:
            thread.join()
        
        # Prüfe Ergebnisse
        assert errors.empty(), f"Errors occurred: {list(errors.queue)}"
        
        # Alle Anfragen sollten erfolgreich sein
        status_codes = []
        while not results.empty():
            status_codes.append(results.get())
        
        assert all(code == 200 for code in status_codes)
    
    def test_large_image(self):
        """Test für großes Bild"""
        # Erstelle größeres Test-Bild
        large_image = np.ones((1000, 1000, 3), dtype=np.uint8) * 255
        large_image[100:200, 100:800] = 0  # Schwarzer Balken
        
        pil_image = Image.fromarray(large_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        large_image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        payload = {
            "image_data": large_image_base64,
            "resolution_mode": "base",
            "ensemble_mode": False
        }
        
        response = requests.post(
            f"{self.api_url}/ocr-fast",
            json=payload,
            timeout=60
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "processing_time_ms" in data
    
    def test_api_documentation(self):
        """Test für API-Dokumentation"""
        # Teste Swagger UI
        response = requests.get(f"{self.base_url}/docs", timeout=10)
        assert response.status_code == 200
        
        # Teste ReDoc
        response = requests.get(f"{self.base_url}/redoc", timeout=10)
        assert response.status_code == 200
        
        # Teste OpenAPI JSON
        response = requests.get(f"{self.base_url}/openapi.json", timeout=10)
        assert response.status_code == 200
        
        openapi_data = response.json()
        assert "info" in openapi_data
        assert "paths" in openapi_data
        assert "/api/v1/ocr" in openapi_data["paths"]
        assert "/api/v1/ocr-fast" in openapi_data["paths"]
        assert "/api/v1/health" in openapi_data["paths"]


class TestErrorHandling:
    """Tests für Error Handling"""
    
    def setup_method(self):
        """Setup für jeden Test"""
        self.api_url = "http://localhost:8000/api/v1"
    
    def test_server_not_running(self):
        """Test für nicht laufenden Server"""
        try:
            response = requests.get("http://localhost:9999/health", timeout=5)
            assert False, "Should have raised connection error"
        except requests.exceptions.ConnectionError:
            pass  # Erwartetes Verhalten
    
    def test_timeout_handling(self):
        """Test für Timeout-Behandlung"""
        # Erstelle sehr großes Bild für Timeout-Test
        huge_image = np.ones((2000, 2000, 3), dtype=np.uint8) * 255
        
        pil_image = Image.fromarray(huge_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        huge_image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        payload = {
            "image_data": huge_image_base64,
            "resolution_mode": "large",
            "ensemble_mode": True
        }
        
        try:
            response = requests.post(
                f"{self.api_url}/ocr",
                json=payload,
                timeout=5  # Sehr kurzer Timeout
            )
            # Sollte entweder Timeout oder 200 sein
            assert response.status_code in [200, 408]
        except requests.exceptions.Timeout:
            pass  # Erwartetes Verhalten bei Timeout


# Fixtures für Integration-Tests
@pytest.fixture(scope="session")
def server_running():
    """Fixture um zu prüfen ob der Server läuft"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


@pytest.fixture
def test_image_base64():
    """Fixture für Base64-kodiertes Test-Bild"""
    image = np.ones((200, 200, 3), dtype=np.uint8) * 255
    image[50:70, 50:150] = 0  # Schwarzer Balken
    
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


# Skip-Tests wenn Server nicht läuft
def pytest_configure(config):
    """Konfiguration für pytest"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code != 200:
            pytest.skip("Server not running or not healthy")
    except requests.exceptions.ConnectionError:
        pytest.skip("Server not running")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
