#!/usr/bin/env python3
"""
Beispiel-Skripte für DeepSeek-OCR API

Dieses Skript demonstriert die Verwendung der DeepSeek-OCR API
mit verschiedenen Beispielen und Anwendungsfällen.
"""

import requests
import base64
import io
import json
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
from typing import List, Dict, Any


class DeepSeekOCRClient:
    """Client-Klasse für DeepSeek-OCR API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api/v1"
    
    def create_test_image(self, text: str = "12345678-9", size: tuple = (400, 200)) -> str:
        """
        Erstellt ein Test-Bild mit Text
        
        Args:
            text: Text der ins Bild eingefügt werden soll
            size: Bildgröße (width, height)
            
        Returns:
            Base64-kodiertes Bild
        """
        # Erstelle weißes Bild
        image = Image.new('RGB', size, color='white')
        draw = ImageDraw.Draw(image)
        
        # Versuche eine Schriftart zu laden
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
            except:
                font = ImageFont.load_default()
        
        # Berechne Text-Position (zentriert)
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (size[0] - text_width) // 2
        y = (size[1] - text_height) // 2
        
        # Zeichne Text
        draw.text((x, y), text, fill='black', font=font)
        
        # Konvertiere zu Base64
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode()
    
    def load_image_from_file(self, file_path: str) -> str:
        """
        Lädt ein Bild von einer Datei und konvertiert es zu Base64
        
        Args:
            file_path: Pfad zur Bilddatei
            
        Returns:
            Base64-kodiertes Bild
        """
        with open(file_path, 'rb') as f:
            image_data = f.read()
        return base64.b64encode(image_data).decode()
    
    def ocr_ensemble(self, image_data: str, resolution_mode: str = "base") -> Dict[str, Any]:
        """
        Führt OCR im Ensemble-Modus durch
        
        Args:
            image_data: Base64-kodiertes Bild
            resolution_mode: Auflösungsmodus
            
        Returns:
            OCR-Ergebnis
        """
        payload = {
            "image_data": image_data,
            "resolution_mode": resolution_mode,
            "ensemble_mode": True
        }
        
        response = requests.post(
            f"{self.api_url}/ocr",
            json=payload,
            timeout=60
        )
        
        if response.status_code != 200:
            raise Exception(f"OCR request failed: {response.status_code} - {response.text}")
        
        return response.json()
    
    def ocr_fast(self, image_data: str, resolution_mode: str = "base") -> Dict[str, Any]:
        """
        Führt OCR im Fast-Modus durch
        
        Args:
            image_data: Base64-kodiertes Bild
            resolution_mode: Auflösungsmodus
            
        Returns:
            OCR-Ergebnis
        """
        payload = {
            "image_data": image_data,
            "resolution_mode": resolution_mode,
            "ensemble_mode": False
        }
        
        response = requests.post(
            f"{self.api_url}/ocr-fast",
            json=payload,
            timeout=30
        )
        
        if response.status_code != 200:
            raise Exception(f"OCR request failed: {response.status_code} - {response.text}")
        
        return response.json()
    
    def get_health(self) -> Dict[str, Any]:
        """Holt Health-Status der API"""
        response = requests.get(f"{self.api_url}/health", timeout=10)
        
        if response.status_code != 200:
            raise Exception(f"Health check failed: {response.status_code} - {response.text}")
        
        return response.json()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Holt Performance-Metriken der API"""
        response = requests.get(f"{self.api_url}/metrics", timeout=10)
        
        if response.status_code != 200:
            raise Exception(f"Metrics request failed: {response.status_code} - {response.text}")
        
        return response.json()


def example_basic_usage():
    """Beispiel für grundlegende Verwendung"""
    print("=== Grundlegende Verwendung ===")
    
    client = DeepSeekOCRClient()
    
    # Prüfe Server-Status
    try:
        health = client.get_health()
        print(f"Server Status: {health['status']}")
        print(f"Model Loaded: {health['model_loaded']}")
        print(f"GPU Available: {health['gpu_available']}")
    except Exception as e:
        print(f"Server nicht erreichbar: {e}")
        return
    
    # Erstelle Test-Bild
    test_image = client.create_test_image("12345678-9")
    
    # OCR im Fast-Modus
    print("\n--- Fast-Modus ---")
    start_time = time.time()
    result_fast = client.ocr_fast(test_image, "base")
    fast_time = time.time() - start_time
    
    print(f"Erkannte Nummern: {result_fast['numbers']}")
    print(f"Confidence Scores: {result_fast['confidence_scores']}")
    print(f"Consensus Strength: {result_fast['consensus_strength']:.1f}%")
    print(f"Verarbeitungszeit: {result_fast['processing_time_ms']:.1f}ms")
    print(f"API-Zeit: {fast_time:.1f}s")
    
    # OCR im Ensemble-Modus
    print("\n--- Ensemble-Modus ---")
    start_time = time.time()
    result_ensemble = client.ocr_ensemble(test_image, "base")
    ensemble_time = time.time() - start_time
    
    print(f"Erkannte Nummern: {result_ensemble['numbers']}")
    print(f"Confidence Scores: {result_ensemble['confidence_scores']}")
    print(f"Consensus Strength: {result_ensemble['consensus_strength']:.1f}%")
    print(f"Verarbeitungszeit: {result_ensemble['processing_time_ms']:.1f}ms")
    print(f"API-Zeit: {ensemble_time:.1f}s")
    print(f"Varianten verarbeitet: {result_ensemble['total_variants_processed']}")


def example_performance_comparison():
    """Beispiel für Performance-Vergleich"""
    print("\n=== Performance-Vergleich ===")
    
    client = DeepSeekOCRClient()
    
    # Teste verschiedene Resolution-Modi
    modes = ["tiny", "small", "base", "large"]
    test_image = client.create_test_image("87654321-0")
    
    results = {}
    
    for mode in modes:
        print(f"\n--- Resolution-Modus: {mode} ---")
        
        try:
            start_time = time.time()
            result = client.ocr_fast(test_image, mode)
            api_time = time.time() - start_time
            
            results[mode] = {
                "processing_time_ms": result["processing_time_ms"],
                "api_time": api_time,
                "numbers": result["numbers"],
                "consensus_strength": result["consensus_strength"]
            }
            
            print(f"Verarbeitungszeit: {result['processing_time_ms']:.1f}ms")
            print(f"API-Zeit: {api_time:.1f}s")
            print(f"Erkannte Nummern: {result['numbers']}")
            print(f"Consensus Strength: {result['consensus_strength']:.1f}%")
            
        except Exception as e:
            print(f"Fehler bei Mode {mode}: {e}")
    
    # Zusammenfassung
    print("\n--- Zusammenfassung ---")
    for mode, data in results.items():
        print(f"{mode:6}: {data['processing_time_ms']:6.1f}ms, "
              f"Consensus: {data['consensus_strength']:5.1f}%, "
              f"Numbers: {data['numbers']}")


def example_batch_processing():
    """Beispiel für Batch-Verarbeitung"""
    print("\n=== Batch-Verarbeitung ===")
    
    client = DeepSeekOCRClient()
    
    # Erstelle mehrere Test-Bilder
    test_texts = ["12345678-9", "87654321-0", "11111111-1", "99999999-9"]
    test_images = [client.create_test_image(text) for text in test_texts]
    
    print(f"Verarbeite {len(test_images)} Bilder...")
    
    # Verarbeite alle Bilder
    results = []
    total_start_time = time.time()
    
    for i, image_data in enumerate(test_images):
        print(f"\nBild {i+1}/{len(test_images)}: {test_texts[i]}")
        
        try:
            start_time = time.time()
            result = client.ocr_fast(image_data, "base")
            processing_time = time.time() - start_time
            
            results.append({
                "expected": test_texts[i],
                "detected": result["numbers"],
                "confidence": result["confidence_scores"],
                "processing_time": processing_time
            })
            
            print(f"  Erwartet: {test_texts[i]}")
            print(f"  Erkannt:  {result['numbers']}")
            print(f"  Confidence: {result['confidence_scores']}")
            print(f"  Zeit: {processing_time:.2f}s")
            
        except Exception as e:
            print(f"  Fehler: {e}")
            results.append({
                "expected": test_texts[i],
                "detected": [],
                "confidence": {},
                "processing_time": 0,
                "error": str(e)
            })
    
    total_time = time.time() - total_start_time
    
    # Zusammenfassung
    print(f"\n--- Batch-Zusammenfassung ---")
    print(f"Gesamtzeit: {total_time:.2f}s")
    print(f"Durchschnitt pro Bild: {total_time/len(test_images):.2f}s")
    
    successful = sum(1 for r in results if not r.get("error"))
    print(f"Erfolgreich: {successful}/{len(results)}")
    
    for result in results:
        if not result.get("error"):
            expected = result["expected"]
            detected = result["detected"]
            if expected in detected:
                print(f"✓ {expected}")
            else:
                print(f"✗ {expected} -> {detected}")


def example_error_handling():
    """Beispiel für Error Handling"""
    print("\n=== Error Handling ===")
    
    client = DeepSeekOCRClient()
    
    # Test 1: Ungültige Bilddaten
    print("--- Test 1: Ungültige Bilddaten ---")
    try:
        result = client.ocr_fast("invalid_base64_data")
        print("Unerwartet erfolgreich")
    except Exception as e:
        print(f"Erwarteter Fehler: {e}")
    
    # Test 2: Sehr großes Bild
    print("\n--- Test 2: Großes Bild ---")
    try:
        # Erstelle sehr großes Bild
        large_image = np.ones((2000, 2000, 3), dtype=np.uint8) * 255
        pil_image = Image.fromarray(large_image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='PNG')
        large_image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        result = client.ocr_fast(large_image_base64, "base")
        print(f"Großes Bild verarbeitet: {result['processing_time_ms']:.1f}ms")
    except Exception as e:
        print(f"Fehler bei großem Bild: {e}")
    
    # Test 3: Ungültiger Resolution-Mode
    print("\n--- Test 3: Ungültiger Resolution-Mode ---")
    try:
        test_image = client.create_test_image("12345678-9")
        result = client.ocr_fast(test_image, "invalid_mode")
        print("Unerwartet erfolgreich mit ungültigem Mode")
    except Exception as e:
        print(f"Erwarteter Fehler: {e}")


def example_monitoring():
    """Beispiel für Monitoring und Metriken"""
    print("\n=== Monitoring und Metriken ===")
    
    client = DeepSeekOCRClient()
    
    # Health Check
    print("--- Health Check ---")
    try:
        health = client.get_health()
        print(f"Status: {health['status']}")
        print(f"Model Loaded: {health['model_loaded']}")
        print(f"GPU Available: {health['gpu_available']}")
        print(f"Uptime: {health['uptime_seconds']:.1f}s")
        
        if 'memory_usage' in health:
            memory = health['memory_usage']
            print(f"Memory: {memory.get('used', 'N/A')} / {memory.get('total', 'N/A')}")
    
    except Exception as e:
        print(f"Health Check Fehler: {e}")
    
    # Metriken
    print("\n--- Performance Metriken ---")
    try:
        metrics = client.get_metrics()
        
        if 'performance_metrics' in metrics:
            perf = metrics['performance_metrics']
            print(f"Total Requests: {perf.get('total_requests', 'N/A')}")
            print(f"Successful: {perf.get('requests_successful', 'N/A')}")
            print(f"Failed: {perf.get('requests_failed', 'N/A')}")
            print(f"Average Processing Time: {perf.get('average_processing_time', 'N/A'):.3f}s")
            print(f"Requests per Second: {perf.get('requests_per_second', 'N/A'):.2f}")
        
        if 'system_info' in metrics:
            sys_info = metrics['system_info']
            print(f"PyTorch Version: {sys_info.get('pytorch_version', 'N/A')}")
            print(f"CUDA Available: {sys_info.get('cuda_available', 'N/A')}")
            print(f"CUDA Version: {sys_info.get('cuda_version', 'N/A')}")
    
    except Exception as e:
        print(f"Metriken Fehler: {e}")


def example_file_processing():
    """Beispiel für Datei-Verarbeitung"""
    print("\n=== Datei-Verarbeitung ===")
    
    client = DeepSeekOCRClient()
    
    # Prüfe ob Test-Dateien existieren
    test_files = [
        "test_document.png",
        "test_document.jpg",
        "sample_invoice.pdf"
    ]
    
    for file_path in test_files:
        if os.path.exists(file_path):
            print(f"\n--- Verarbeite Datei: {file_path} ---")
            
            try:
                # Lade Bild
                image_data = client.load_image_from_file(file_path)
                
                # OCR-Verarbeitung
                start_time = time.time()
                result = client.ocr_ensemble(image_data, "base")
                processing_time = time.time() - start_time
                
                print(f"Erkannte Nummern: {result['numbers']}")
                print(f"Confidence Scores: {result['confidence_scores']}")
                print(f"Consensus Strength: {result['consensus_strength']:.1f}%")
                print(f"Verarbeitungszeit: {result['processing_time_ms']:.1f}ms")
                print(f"API-Zeit: {processing_time:.1f}s")
                print(f"Varianten verarbeitet: {result['total_variants_processed']}")
                
                # Speichere Ergebnis
                result_file = f"{file_path}_result.json"
                with open(result_file, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"Ergebnis gespeichert: {result_file}")
                
            except Exception as e:
                print(f"Fehler bei Verarbeitung von {file_path}: {e}")
        else:
            print(f"Datei nicht gefunden: {file_path}")


def main():
    """Hauptfunktion mit allen Beispielen"""
    print("DeepSeek-OCR API Beispiele")
    print("=" * 50)
    
    try:
        # Führe alle Beispiele aus
        example_basic_usage()
        example_performance_comparison()
        example_batch_processing()
        example_error_handling()
        example_monitoring()
        example_file_processing()
        
        print("\n" + "=" * 50)
        print("Alle Beispiele erfolgreich ausgeführt!")
        
    except KeyboardInterrupt:
        print("\nBeispiele durch Benutzer abgebrochen.")
    except Exception as e:
        print(f"\nUnerwarteter Fehler: {e}")


if __name__ == "__main__":
    main()
