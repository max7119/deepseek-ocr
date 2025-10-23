import re
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import Counter


logger = logging.getLogger(__name__)


class NumberExtractor:
    """Utility class for extracting 8-digit numbers with following digit"""
    
    def __init__(self):
        # Pattern für 8-stellige Nummern mit Folgeziffer (XXXXXXX-X)
        self.pattern_8digit_with_dash = re.compile(r'\b\d{8}-\d\b')
        
        # Pattern für 8-stellige Nummern mit Leerzeichen (XXXXXXXX X)
        self.pattern_8digit_with_space = re.compile(r'\b\d{8}\s+\d\b')
        
        # Pattern für 8-stellige Nummern ohne Trennung (XXXXXXXXX)
        self.pattern_9digit = re.compile(r'\b\d{9}\b')
        
        # Pattern für 8-stellige Nummern allein (XXXXXXXX)
        self.pattern_8digit_only = re.compile(r'\b\d{8}\b')
        
        # Kombiniertes Pattern für alle Varianten
        self.combined_patterns = [
            self.pattern_8digit_with_dash,
            self.pattern_8digit_with_space,
            self.pattern_9digit,
            self.pattern_8digit_only
        ]
    
    def extract_numbers(self, text: str) -> List[str]:
        """
        Extrahiert alle 8-stelligen Nummern aus dem Text
        
        Args:
            text: Eingabetext für die Nummernextraktion
            
        Returns:
            Liste der gefundenen Nummern im Format XXXXXXXX-X
        """
        if not text or not isinstance(text, str):
            return []
        
        numbers = []
        
        # Suche nach verschiedenen Nummernformaten
        for pattern in self.combined_patterns:
            matches = pattern.findall(text)
            for match in matches:
                normalized = self._normalize_number(match)
                if normalized and normalized not in numbers:
                    numbers.append(normalized)
        
        logger.info(f"Extracted {len(numbers)} numbers from text: {numbers}")
        return numbers
    
    def _normalize_number(self, number: str) -> Optional[str]:
        """
        Normalisiert eine gefundene Nummer zum Standardformat XXXXXXXX-X
        
        Args:
            number: Rohe Nummer aus dem Text
            
        Returns:
            Normalisierte Nummer oder None wenn ungültig
        """
        # Entferne Leerzeichen und andere Trennzeichen
        cleaned = re.sub(r'[\s\-\.]', '', number)
        
        # Prüfe auf 8-stellige Nummer
        if len(cleaned) == 8:
            return f"{cleaned}-0"  # Standardformat mit 0 als Folgeziffer
        
        # Prüfe auf 9-stellige Nummer (8 + 1 Folgeziffer)
        elif len(cleaned) == 9:
            return f"{cleaned[:8]}-{cleaned[8]}"
        
        # Prüfe auf 10-stellige Nummer mit Trennzeichen
        elif len(cleaned) == 9 and '-' in number:
            parts = number.split('-')
            if len(parts) == 2 and len(parts[0]) == 8 and len(parts[1]) == 1:
                return f"{parts[0]}-{parts[1]}"
        
        return None
    
    def calculate_confidence(self, numbers: List[str], raw_text: str) -> Dict[str, float]:
        """
        Berechnet Confidence-Scores für gefundene Nummern
        
        Args:
            numbers: Liste der gefundenen Nummern
            raw_text: Ursprünglicher Text
            
        Returns:
            Dictionary mit Confidence-Scores für jede Nummer
        """
        if not numbers:
            return {}
        
        confidence_scores = {}
        
        for number in numbers:
            # Basis-Confidence basierend auf Pattern-Matching
            base_confidence = 70.0
            
            # Bonus für klare Formatierung
            if '-' in number:
                base_confidence += 10.0
            
            # Bonus für häufige Wiederholung
            count = raw_text.count(number.replace('-', ''))
            if count > 1:
                base_confidence += min(20.0, count * 5.0)
            
            # Bonus für Position im Text (Anfang/Mitte bevorzugt)
            text_positions = []
            for pattern in self.combined_patterns:
                for match in pattern.finditer(raw_text):
                    normalized = self._normalize_number(match.group())
                    if normalized == number:
                        text_positions.append(match.start())
            
            if text_positions:
                avg_position = sum(text_positions) / len(text_positions)
                position_ratio = avg_position / len(raw_text)
                if position_ratio < 0.3:  # Frühe Position
                    base_confidence += 10.0
            
            confidence_scores[number] = min(100.0, base_confidence)
        
        return confidence_scores
    
    def find_consensus(self, all_numbers: List[List[str]]) -> Tuple[List[str], float]:
        """
        Findet Konsens zwischen verschiedenen OCR-Varianten
        
        Args:
            all_numbers: Liste von Nummernlisten aus verschiedenen Varianten
            
        Returns:
            Tuple (konsensierte_nummern, konsens_stärke)
        """
        if not all_numbers:
            return [], 0.0
        
        # Flache alle Nummern
        flat_numbers = []
        for number_list in all_numbers:
            flat_numbers.extend(number_list)
        
        if not flat_numbers:
            return [], 0.0
        
        # Zähle Häufigkeiten
        number_counts = Counter(flat_numbers)
        total_variants = len(all_numbers)
        
        # Finde häufigste Nummer
        most_common_number, most_common_count = number_counts.most_common(1)[0]
        
        # Berechne Konsens-Stärke
        consensus_strength = (most_common_count / total_variants) * 100
        
        # Filtere Nummern mit mindestens 20% Konsens
        consensus_threshold = 0.2
        consensus_numbers = [
            number for number, count in number_counts.items()
            if count / total_variants >= consensus_threshold
        ]
        
        # Sortiere nach Häufigkeit
        consensus_numbers.sort(key=lambda x: number_counts[x], reverse=True)
        
        logger.info(f"Consensus found: {consensus_numbers} with strength {consensus_strength:.1f}%")
        
        return consensus_numbers, consensus_strength
