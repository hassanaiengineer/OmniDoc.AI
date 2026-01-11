"""
OCR Service for OmniDoc AI
Enhanced column-aware OCR with layout preservation
"""

import re
import fitz
import cv2
import numpy as np
from PIL import Image
from pdf2image import convert_from_bytes
import pytesseract
from typing import Dict, Any, Tuple, List
import time
import io


class OCRService:
    """
    Enterprise-grade OCR service with:
    - Column-aware extraction
    - Layout preservation
    - OCR fallback
    - Confidence scoring
    """

    def __init__(self):
        self.supported_formats = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
        self.default_dpi = 300
        self.ocr_threshold = 400  # Characters threshold for OCR fallback

    def extract_text(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Main extraction method that routes to appropriate handler
        """
        start_time = time.time()
        
        ext = filename.lower().split('.')[-1] if '.' in filename else ''
        
        if ext == 'pdf':
            result = self._extract_from_pdf(file_bytes)
        elif ext in ['png', 'jpg', 'jpeg', 'tiff', 'bmp']:
            result = self._extract_from_image(file_bytes)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        
        result['processing_time'] = time.time() - start_time
        return result

    def _extract_from_pdf(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """
        Extract text from PDF with column-aware processing
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        full_text = ""
        page_data = []
        total_confidence = 0
        
        for page_index, page in enumerate(doc):
            page_result = self._process_page(page, page_index, pdf_bytes)
            full_text += page_result['text']
            page_data.append({
                'page': page_index + 1,
                'confidence': page_result['confidence'],
                'method': page_result['method'],
                'has_columns': page_result['has_columns']
            })
            total_confidence += page_result['confidence']

        # OCR fallback if text is too short
        if len(full_text.strip()) < self.ocr_threshold:
            full_text, page_data = self._ocr_fallback(pdf_bytes)
            avg_confidence = sum(p['confidence'] for p in page_data) / len(page_data) if page_data else 0.5
        else:
            avg_confidence = total_confidence / len(doc) if len(doc) > 0 else 0

        # Clean and format text
        full_text = self._clean_text(full_text)

        return {
            'text': full_text,
            'page_count': len(doc),
            'confidence_score': round(avg_confidence, 2),
            'metadata': {
                'pages': page_data,
                'extraction_method': 'hybrid',
                'total_characters': len(full_text),
                'total_words': len(full_text.split())
            }
        }

    def _process_page(self, page, page_index: int, pdf_bytes: bytes) -> Dict[str, Any]:
        """
        Process a single page with column detection
        """
        # Convert page to image for analysis
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)

        # Detect column structure
        has_columns, mid_point = self._detect_columns(img_cv)
        
        if has_columns:
            # Extract from left and right columns
            left_rect = fitz.Rect(0, 0, mid_point, page.rect.height)
            right_rect = fitz.Rect(mid_point, 0, page.rect.width, page.rect.height)
            
            left_text = self._extract_column_text(page, left_rect)
            right_text = self._extract_column_text(page, right_rect)
            page_text = f"{left_text}\n\n{right_text}"
        else:
            # Single column extraction
            page_text = self._extract_column_text(page, page.rect)

        # Calculate confidence based on text quality
        confidence = self._calculate_confidence(page_text)

        return {
            'text': f"\n\n--- Page {page_index + 1} ---\n{page_text}",
            'confidence': confidence,
            'method': 'native',
            'has_columns': has_columns
        }

    def _detect_columns(self, img_cv: np.ndarray) -> Tuple[bool, int]:
        """
        Detect if page has multiple columns
        """
        # Project text density horizontally
        projection = np.sum(img_cv < 200, axis=0)
        threshold = np.max(projection) * 0.15
        
        # Find potential column gap
        mid = np.argmax(projection < threshold)
        width = img_cv.shape[1]
        
        # Check if mid point is reasonable (between 30-70% of width)
        if mid == 0 or mid == width - 1:
            return False, width // 2
        
        if 0.3 * width < mid < 0.7 * width:
            return True, mid
        
        return False, width // 2

    def _extract_column_text(self, page, rect: fitz.Rect) -> str:
        """
        Extract text from a specific region with layout preservation
        """
        blocks = page.get_text("blocks", clip=rect)
        
        # Sort blocks by vertical position
        items = [(b[1], b[4].strip()) for b in blocks if len(b) >= 5 and b[4].strip()]
        items.sort(key=lambda x: x[0])
        
        # Join text preserving structure
        return "\n".join([text for _, text in items])

    def _ocr_fallback(self, pdf_bytes: bytes) -> Tuple[str, List[Dict]]:
        """
        OCR fallback for scanned documents
        """
        images = convert_from_bytes(pdf_bytes, dpi=self.default_dpi)
        full_text = ""
        page_data = []
        
        for i, img in enumerate(images, 1):
            # Preprocess image
            img_processed = self._preprocess_for_ocr(img)
            
            # Extract text with OCR
            text = pytesseract.image_to_string(img_processed, lang='eng')
            
            # Get OCR confidence
            data = pytesseract.image_to_data(img_processed, output_type=pytesseract.Output.DICT)
            confidences = [int(c) for c in data['conf'] if str(c).isdigit() and int(c) > 0]
            avg_conf = sum(confidences) / len(confidences) if confidences else 50
            
            full_text += f"\n\n--- Page {i} ---\n{text.strip()}\n"
            page_data.append({
                'page': i,
                'confidence': round(avg_conf / 100, 2),
                'method': 'ocr',
                'has_columns': False
            })
        
        return full_text, page_data

    def _preprocess_for_ocr(self, img: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR results
        """
        # Convert to numpy array
        img_np = np.array(img)
        
        # Convert to grayscale
        if len(img_np.shape) == 3:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_np
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Binarize
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Deskew
        deskewed = self._deskew(binary)
        
        return Image.fromarray(deskewed)

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Deskew image for better OCR
        """
        coords = np.column_stack(np.where(image < 128))
        if len(coords) == 0:
            return image
            
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90
            
        if abs(angle) < 0.5:
            return image
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), 
                                  flags=cv2.INTER_CUBIC, 
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def _calculate_confidence(self, text: str) -> float:
        """
        Calculate confidence score based on text quality
        """
        if not text.strip():
            return 0.0
        
        # Check for common OCR issues
        total_chars = len(text)
        if total_chars == 0:
            return 0.0
        
        # Count problematic patterns
        issues = 0
        issues += len(re.findall(r'[^\x00-\x7F]', text))  # Non-ASCII
        issues += len(re.findall(r'\s{3,}', text))  # Excessive spaces
        issues += len(re.findall(r'[|l1]{3,}', text))  # Likely OCR errors
        
        # Calculate confidence
        confidence = max(0.0, 1.0 - (issues / total_chars))
        
        # Bonus for well-structured text
        if re.search(r'\n\n', text):  # Has paragraphs
            confidence = min(1.0, confidence + 0.1)
        if re.search(r'^[A-Z][a-z]+', text, re.MULTILINE):  # Proper sentences
            confidence = min(1.0, confidence + 0.05)
        
        return round(confidence, 2)

    def _clean_text(self, text: str) -> str:
        """
        Basic text cleaning
        """
        # Normalize whitespace
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\t', ' ', text)
        
        # Clean spacing and headings
        text = re.sub(r"(?<=\n)([A-Z][A-Z\s/&]{3,})(?=\n)", r"\n\1\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        
        return text.strip()

    def _extract_from_image(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Extract text from image file
        """
        img = Image.open(io.BytesIO(image_bytes))
        img_processed = self._preprocess_for_ocr(img)
        
        # Extract text
        text = pytesseract.image_to_string(img_processed, lang='eng')
        
        # Get confidence
        data = pytesseract.image_to_data(img_processed, output_type=pytesseract.Output.DICT)
        confidences = [int(c) for c in data['conf'] if str(c).isdigit() and int(c) > 0]
        avg_conf = sum(confidences) / len(confidences) if confidences else 50
        
        return {
            'text': text.strip(),
            'page_count': 1,
            'confidence_score': round(avg_conf / 100, 2),
            'metadata': {
                'extraction_method': 'ocr',
                'total_characters': len(text),
                'total_words': len(text.split())
            }
        }


# Singleton instance
ocr_service = OCRService()
