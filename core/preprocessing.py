import cv2
import numpy as np
import logging
from typing import List, Tuple, Dict, Optional, Any
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import base64
import io


logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Umfassende Bildvorverarbeitung mit DeepSeek-Integration und OpenCV-Optimierungen"""
    
    def __init__(self):
        self.resolution_modes = {
            "tiny": (512, 512),      # 64 tokens
            "small": (640, 640),     # 100 tokens  
            "base": (768, 768),      # 256 tokens
            "large": (1024, 1024),  # 400 tokens
            "gundam": (1280, 1280)  # Dynamic tokens
        }
        
        # DeepSeek-spezifische Normalisierungsparameter
        self.deepseek_mean = np.array([0.485, 0.456, 0.406])
        self.deepseek_std = np.array([0.229, 0.224, 0.225])
    
    def decode_base64_image(self, image_data: str) -> np.ndarray:
        """
        Dekodiert Base64-kodiertes Bild zu numpy array
        
        Args:
            image_data: Base64-kodierte Bilddaten
            
        Returns:
            RGB-Bild als numpy array
        """
        try:
            # Entferne Data URL Prefix falls vorhanden
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            # Dekodiere Base64
            image_bytes = base64.b64decode(image_data)
            
            # Konvertiere zu PIL Image
            pil_image = Image.open(io.BytesIO(image_bytes))
            
            # Konvertiere zu RGB falls notwendig
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Konvertiere zu numpy array
            image_array = np.array(pil_image)
            
            logger.info(f"Successfully decoded image with shape: {image_array.shape}")
            return image_array
            
        except Exception as e:
            logger.error(f"Error decoding base64 image: {e}")
            raise ValueError(f"Invalid image data: {e}")
    
    def deepseek_preprocessing(self, image: np.ndarray, resolution_mode: str = "base") -> np.ndarray:
        """
        DeepSeek-native Preprocessing-Pipeline
        
        Args:
            image: Eingabebild als numpy array
            resolution_mode: Auflösungsmodus (tiny, small, base, large, gundam)
            
        Returns:
            Vorverarbeitetes Bild für DeepSeek-OCR
        """
        try:
            # 1. Automatisches Resizing für gewählten Resolution-Mode
            target_size = self.resolution_modes.get(resolution_mode, self.resolution_modes["base"])
            resized_image = self._resize_for_deepseek(image, target_size)
            
            # 2. Image Normalization gemäß DeepSeek-Spezifikationen
            normalized_image = self._deepseek_normalization(resized_image)
            
            # 3. Vision Transformer Patch-Extraktion Vorbereitung
            patch_ready_image = self._prepare_patch_extraction(normalized_image)
            
            logger.info(f"DeepSeek preprocessing completed for mode: {resolution_mode}")
            return patch_ready_image
            
        except Exception as e:
            logger.error(f"Error in DeepSeek preprocessing: {e}")
            raise
    
    def _resize_for_deepseek(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resizing mit Aspect-Ratio-Preservation für DeepSeek"""
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Berechne Skalierungsfaktor
        scale = min(target_w / w, target_h / h)
        
        # Neue Dimensionen
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize mit Interpolation
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Padding falls notwendig
        if new_w != target_w or new_h != target_h:
            # Erstelle schwarzes Canvas
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            # Zentriere das Bild
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            resized = canvas
        
        return resized
    
    def _deepseek_normalization(self, image: np.ndarray) -> np.ndarray:
        """DeepSeek-spezifische Normalisierung"""
        # Konvertiere zu Float
        normalized = image.astype(np.float32) / 255.0
        
        # DeepSeek Normalisierung
        normalized = (normalized - self.deepseek_mean) / self.deepseek_std
        
        return normalized
    
    def _prepare_patch_extraction(self, image: np.ndarray) -> np.ndarray:
        """Vorbereitung für Vision Transformer Patch-Extraktion"""
        # Stelle sicher, dass das Bild die richtige Größe hat
        h, w = image.shape[:2]
        
        # Pad auf Vielfache von 16 (Standard Patch-Größe)
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
        
        return image
    
    def create_opencv_variants(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Erstellt 10 OpenCV-Varianten für Ensemble-Verarbeitung
        
        Args:
            image: Eingabebild
            
        Returns:
            Liste von vorverarbeiteten Bildvarianten
        """
        variants = []
        
        try:
            # Original
            variants.append(image.copy())
            
            # 1. Adaptive Threshold
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            variants.append(cv2.cvtColor(adaptive_thresh, cv2.COLOR_GRAY2RGB))
            
            # 2. OTSU Threshold
            _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(cv2.cvtColor(otsu_thresh, cv2.COLOR_GRAY2RGB))
            
            # 3. CLAHE für Kontrastverbesserung
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            clahe_gray = clahe.apply(gray)
            variants.append(cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2RGB))
            
            # 4. Morphologische Operationen
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            variants.append(cv2.cvtColor(morph, cv2.COLOR_GRAY2RGB))
            
            # 5. Gaussian Blur + Threshold
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, blur_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(cv2.cvtColor(blur_thresh, cv2.COLOR_GRAY2RGB))
            
            # 6. Deskewing bei rotierten Dokumenten
            deskewed = self._deskew_image(image)
            variants.append(deskewed)
            
            # 7. Edge Detection
            edges = cv2.Canny(gray, 50, 150)
            variants.append(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))
            
            # 8. Bilateral Filter für Rauschunterdrückung
            bilateral = cv2.bilateralFilter(image, 9, 75, 75)
            variants.append(bilateral)
            
            # 9. Histogram Equalization
            hist_eq = cv2.equalizeHist(gray)
            variants.append(cv2.cvtColor(hist_eq, cv2.COLOR_GRAY2RGB))
            
            # 10. Gamma Correction
            gamma_corrected = self._gamma_correction(image, gamma=1.5)
            variants.append(gamma_corrected)
            
            logger.info(f"Created {len(variants)} OpenCV preprocessing variants")
            
        except Exception as e:
            logger.error(f"Error creating OpenCV variants: {e}")
            variants = [image.copy()]  # Fallback auf Original
        
        return variants
    
    def create_pil_variants(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Erstellt 5 PIL-Varianten für Ensemble-Verarbeitung
        
        Args:
            image: Eingabebild
            
        Returns:
            Liste von PIL-verarbeiteten Bildvarianten
        """
        variants = []
        
        try:
            # Konvertiere zu PIL
            pil_image = Image.fromarray(image)
            
            # 1. Original
            variants.append(image.copy())
            
            # 2. Kontrast-Verbesserung
            enhancer = ImageEnhance.Contrast(pil_image)
            contrast_img = enhancer.enhance(1.5)
            variants.append(np.array(contrast_img))
            
            # 3. Helligkeits-Anpassung
            enhancer = ImageEnhance.Brightness(pil_image)
            brightness_img = enhancer.enhance(1.2)
            variants.append(np.array(brightness_img))
            
            # 4. Schärfung
            enhancer = ImageEnhance.Sharpness(pil_image)
            sharp_img = enhancer.enhance(2.0)
            variants.append(np.array(sharp_img))
            
            # 5. Auto-Kontrast
            auto_contrast_img = ImageOps.autocontrast(pil_image)
            variants.append(np.array(auto_contrast_img))
            
            logger.info(f"Created {len(variants)} PIL preprocessing variants")
            
        except Exception as e:
            logger.error(f"Error creating PIL variants: {e}")
            variants = [image.copy()]  # Fallback auf Original
        
        return variants
    
    def extract_roi_regions(self, image: np.ndarray, max_regions: int = 5) -> List[np.ndarray]:
        """
        Extrahiert interessante Regionen (ROI) für fokussierte Verarbeitung
        
        Args:
            image: Eingabebild
            max_regions: Maximale Anzahl von ROI-Regionen
            
        Returns:
            Liste von ROI-Bildern
        """
        roi_regions = []
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # 1. Contour-basierte ROI-Extraktion
            contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Sortiere nach Fläche
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            for i, contour in enumerate(contours[:max_regions]):
                # Berechne Bounding Box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filtere zu kleine Regionen
                if w > 50 and h > 20:
                    roi = image[y:y+h, x:x+w]
                    roi_regions.append(roi)
            
            # 2. Text-basierte ROI-Extraktion mit EAST Detector
            try:
                text_regions = self._extract_text_regions(gray)
                roi_regions.extend(text_regions[:max_regions-len(roi_regions)])
            except Exception as e:
                logger.warning(f"EAST text detection failed: {e}")
            
            logger.info(f"Extracted {len(roi_regions)} ROI regions")
            
        except Exception as e:
            logger.error(f"Error extracting ROI regions: {e}")
            roi_regions = [image.copy()]  # Fallback auf ganzes Bild
        
        return roi_regions
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Korrektur von Bildrotation"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Finde Kanten
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            
            # Hough Line Transform
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None:
                # Berechne durchschnittlichen Winkel
                angles = []
                for line in lines:
                    rho, theta = line[0]
                    angle = theta - np.pi/2
                    angles.append(angle)
                
                if angles:
                    avg_angle = np.median(angles)
                    
                    # Rotiere Bild wenn Winkel signifikant ist
                    if abs(avg_angle) > 0.1:
                        h, w = image.shape[:2]
                        center = (w // 2, h // 2)
                        rotation_matrix = cv2.getRotationMatrix2D(center, np.degrees(avg_angle), 1.0)
                        rotated = cv2.warpAffine(image, rotation_matrix, (w, h), 
                                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        return rotated
            
            return image
            
        except Exception as e:
            logger.warning(f"Deskewing failed: {e}")
            return image
    
    def _gamma_correction(self, image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """Gamma-Korrektur für Helligkeitsanpassung"""
        try:
            # Erstelle Lookup Table
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
            
            # Wende Gamma-Korrektur an
            gamma_corrected = cv2.LUT(image, table)
            return gamma_corrected
            
        except Exception as e:
            logger.warning(f"Gamma correction failed: {e}")
            return image
    
    def _extract_text_regions(self, gray_image: np.ndarray) -> List[np.ndarray]:
        """Extrahiert Text-Regionen mit EAST Detector"""
        # Vereinfachte Text-Region-Extraktion ohne EAST
        # (EAST würde zusätzliche Dependencies erfordern)
        
        text_regions = []
        
        try:
            # Verwende Morphologie für Text-Erkennung
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            
            # Gradient für Text-Kanten
            grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
            gradient = np.sqrt(grad_x**2 + grad_y**2)
            
            # Threshold für Text-Regionen
            _, text_mask = cv2.threshold(gradient.astype(np.uint8), 50, 255, cv2.THRESH_BINARY)
            
            # Morphologie für Text-Bereiche
            text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel)
            
            # Finde Konturen
            contours, _ = cv2.findContours(text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filtere Text-ähnliche Regionen
                aspect_ratio = w / h
                if 0.1 < aspect_ratio < 10 and w > 30 and h > 10:
                    roi = gray_image[y:y+h, x:x+w]
                    text_regions.append(cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB))
            
        except Exception as e:
            logger.warning(f"Text region extraction failed: {e}")
        
        return text_regions
