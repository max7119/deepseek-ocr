import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import re


logger = logging.getLogger(__name__)


class GroundingProcessor:
    """Processor für räumliche Lokalisierung von Text mit DeepSeek Grounding"""
    
    def __init__(self):
        self.grounding_pattern = re.compile(r'<\|grounding\|>(.*?)<\|/grounding\|>', re.DOTALL)
        self.ref_pattern = re.compile(r'<\|ref\|>(.*?)<\|/ref\|>')
    
    def extract_with_grounding(self, image: np.ndarray, ocr_text: str, 
                             query: str = "Extract all 8-digit numbers") -> List[Dict[str, Any]]:
        """
        Extrahiert Text mit räumlicher Referenzierung
        
        Args:
            image: Eingabebild
            ocr_text: OCR-Text mit Grounding-Tags
            query: Suchanfrage für Grounding
            
        Returns:
            Liste von Grounding-Boxen
        """
        grounding_boxes = []
        
        try:
            # Extrahiere Grounding-Tags aus dem OCR-Text
            grounding_matches = self.grounding_pattern.findall(ocr_text)
            
            for match in grounding_matches:
                # Suche nach Referenz-Tags
                ref_matches = self.ref_pattern.findall(match)
                
                for ref_text in ref_matches:
                    # Extrahiere Koordinaten aus dem Text
                    coords = self._extract_coordinates(ref_text)
                    
                    if coords:
                        grounding_boxes.append({
                            'text': ref_text.strip(),
                            'bbox': coords,
                            'confidence': self._calculate_grounding_confidence(ref_text)
                        })
            
            logger.info(f"Extracted {len(grounding_boxes)} grounding boxes")
            
        except Exception as e:
            logger.error(f"Error in grounding extraction: {e}")
        
        return grounding_boxes
    
    def _extract_coordinates(self, text: str) -> Optional[List[int]]:
        """
        Extrahiert Koordinaten aus Grounding-Text
        
        Args:
            text: Text mit potentiellen Koordinaten
            
        Returns:
            Liste [x, y, width, height] oder None
        """
        # Suche nach Koordinaten-Patterns
        coord_patterns = [
            r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]',  # [x, y, w, h]
            r'\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)',  # (x, y, w, h)
            r'(\d+),\s*(\d+),\s*(\d+),\s*(\d+)',      # x, y, w, h
        ]
        
        for pattern in coord_patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    coords = [int(match.group(i)) for i in range(1, 5)]
                    # Validiere Koordinaten
                    if all(coord >= 0 for coord in coords):
                        return coords
                except ValueError:
                    continue
        
        return None
    
    def _calculate_grounding_confidence(self, text: str) -> float:
        """
        Berechnet Confidence-Score für Grounding-Ergebnis
        
        Args:
            text: Grounding-Text
            
        Returns:
            Confidence-Score (0-100)
        """
        confidence = 50.0  # Basis-Confidence
        
        # Bonus für klare Koordinaten
        if self._extract_coordinates(text):
            confidence += 30.0
        
        # Bonus für numerischen Inhalt
        if re.search(r'\d{8}', text):
            confidence += 20.0
        
        return min(100.0, confidence)
    
    def create_grounding_prompts(self) -> List[str]:
        """
        Erstellt spezialisierte Prompts für Grounding-basierte Nummernextraktion
        
        Returns:
            Liste von Grounding-Prompts
        """
        prompts = [
            "Extract all 8-digit numbers with following digit from this document. Use <|grounding|> tags to mark locations: <|grounding|><|ref|>NUMBER<|/ref|><|/grounding|>",
            
            "Identify document numbers in format XXXXXXXX-X. Provide spatial coordinates: <|grounding|><|ref|>DOCUMENT_NUMBER<|/ref|><|/grounding|>",
            
            "OCR with focus on numerical sequences. Mark 8-digit numbers with bounding boxes: <|grounding|><|ref|>NUMERIC_SEQUENCE<|/ref|><|/grounding|>",
            
            "Find all 8-digit numbers and provide their exact locations in the image: <|grounding|><|ref|>LOCATED_NUMBER<|/ref|><|/grounding|>",
            
            "Extract numbers with spatial awareness. Use grounding tags for precise localization: <|grounding|><|ref|>SPATIAL_NUMBER<|/ref|><|/grounding|>"
        ]
        
        return prompts
    
    def validate_grounding_result(self, grounding_boxes: List[Dict[str, Any]], 
                                image_shape: Tuple[int, int, int]) -> List[Dict[str, Any]]:
        """
        Validiert und filtert Grounding-Ergebnisse
        
        Args:
            grounding_boxes: Liste der Grounding-Boxen
            image_shape: Bilddimensionen (height, width, channels)
            
        Returns:
            Validierte Liste von Grounding-Boxen
        """
        validated_boxes = []
        height, width = image_shape[:2]
        
        for box in grounding_boxes:
            bbox = box.get('bbox')
            if not bbox or len(bbox) != 4:
                continue
            
            x, y, w, h = bbox
            
            # Validiere Koordinaten
            if (0 <= x < width and 0 <= y < height and 
                w > 0 and h > 0 and 
                x + w <= width and y + h <= height):
                
                # Prüfe auf sinnvolle Größe (mindestens 10x10 Pixel)
                if w >= 10 and h >= 10:
                    validated_boxes.append(box)
        
        logger.info(f"Validated {len(validated_boxes)} out of {len(grounding_boxes)} grounding boxes")
        return validated_boxes
