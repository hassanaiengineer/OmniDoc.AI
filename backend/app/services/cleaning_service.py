"""
Text Cleaning Service for OmniDoc AI
Simple NLP preprocessing and advanced Gemini-powered cleaning
"""

import re
import unicodedata
from typing import List, Dict, Any, Optional
import string


class TextCleaningService:
    """
    Text cleaning service with two modes:
    1. Simple: NLP preprocessing techniques
    2. Advanced: Gemini 2.0 Flash powered cleaning
    """

    def __init__(self):
        self.improvements_log = []

    def simple_clean(self, text: str, preserve_structure: bool = True) -> Dict[str, Any]:
        """
        Apply NLP preprocessing techniques for basic cleaning
        """
        self.improvements_log = []
        original_text = text
        
        # Step 1: Unicode normalization
        text = self._normalize_unicode(text)
        
        # Step 2: Fix common OCR errors
        text = self._fix_ocr_errors(text)
        
        # Step 3: Clean whitespace
        text = self._clean_whitespace(text, preserve_structure)
        
        # Step 4: Fix punctuation
        text = self._fix_punctuation(text)
        
        # Step 5: Merge broken words
        text = self._merge_broken_words(text)
        
        # Step 6: Fix line breaks
        text = self._fix_line_breaks(text, preserve_structure)
        
        # Step 7: Remove noise
        text = self._remove_noise(text)
        
        # Step 8: Normalize spacing
        text = self._normalize_spacing(text)

        return {
            'cleaned_text': text.strip(),
            'improvements': self.improvements_log,
            'stats': {
                'original_length': len(original_text),
                'cleaned_length': len(text),
                'reduction_percent': round((1 - len(text) / max(len(original_text), 1)) * 100, 2)
            }
        }

    def _normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters
        """
        original = text
        # Normalize to NFC form
        text = unicodedata.normalize('NFC', text)
        
        # Replace common problematic characters
        replacements = {
            '\u2018': "'",  # Left single quote
            '\u2019': "'",  # Right single quote
            '\u201c': '"',  # Left double quote
            '\u201d': '"',  # Right double quote
            '\u2013': '-',  # En dash
            '\u2014': '-',  # Em dash
            '\u2026': '...',  # Ellipsis
            '\u00a0': ' ',  # Non-breaking space
            '\ufeff': '',  # BOM
            '\u200b': '',  # Zero-width space
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        if text != original:
            self.improvements_log.append("Normalized Unicode characters")
        
        return text

    def _fix_ocr_errors(self, text: str) -> str:
        """
        Fix common OCR recognition errors
        """
        original = text
        
        # Common OCR substitutions
        ocr_fixes = [
            (r'\brn\b', 'm'),  # rn -> m
            (r'(?<=[a-z])0(?=[a-z])', 'o'),  # 0 -> o in words
            (r'(?<=[a-z])1(?=[a-z])', 'l'),  # 1 -> l in words
            (r'(?<=[A-Z])0(?=[A-Z])', 'O'),  # 0 -> O in uppercase
            (r'\bl\b', 'I'),  # standalone l -> I
            (r'(?<=[a-z])vv(?=[a-z])', 'w'),  # vv -> w
            (r'(?<=[a-z])ii(?=[a-z])', 'u'),  # ii -> u (sometimes)
            (r'\bI-I', 'H'),  # I-I -> H
            (r'(?<=\s)I-(?=\s)', '-'),  # standalone I- -> -
        ]
        
        for pattern, replacement in ocr_fixes:
            text = re.sub(pattern, replacement, text)
        
        if text != original:
            self.improvements_log.append("Fixed common OCR recognition errors")
        
        return text

    def _clean_whitespace(self, text: str, preserve_structure: bool) -> str:
        """
        Clean excessive whitespace
        """
        original = text
        
        # Remove trailing whitespace from lines
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        
        # Normalize spaces (but not newlines yet)
        text = re.sub(r'[ \t]+', ' ', text)
        
        if text != original:
            self.improvements_log.append("Cleaned excessive whitespace")
        
        return text

    def _fix_punctuation(self, text: str) -> str:
        """
        Fix punctuation issues
        """
        original = text
        
        # Remove space before punctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        
        # Add space after punctuation if missing
        text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
        
        # Fix multiple punctuation
        text = re.sub(r'\.{4,}', '...', text)
        text = re.sub(r',{2,}', ',', text)
        
        # Fix quotes
        text = re.sub(r'"{2,}', '"', text)
        text = re.sub(r"'{2,}", "'", text)
        
        if text != original:
            self.improvements_log.append("Fixed punctuation issues")
        
        return text

    def _merge_broken_words(self, text: str) -> str:
        """
        Merge words broken across lines
        """
        original = text
        
        # Fix hyphenated line breaks
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
        
        # Fix words split by newline without hyphen (careful with this)
        # Only merge if the line ends mid-word (lowercase letter)
        text = re.sub(r'([a-z])\n([a-z])', r'\1\2', text)
        
        if text != original:
            self.improvements_log.append("Merged broken words across lines")
        
        return text

    def _fix_line_breaks(self, text: str, preserve_structure: bool) -> str:
        """
        Fix line break issues
        """
        original = text
        
        if preserve_structure:
            # Just clean up excessive line breaks
            text = re.sub(r'\n{4,}', '\n\n\n', text)
        else:
            # More aggressive: merge single line breaks within paragraphs
            lines = text.split('\n')
            result = []
            current_para = []
            
            for line in lines:
                line = line.strip()
                if not line:
                    if current_para:
                        result.append(' '.join(current_para))
                        current_para = []
                    result.append('')
                else:
                    current_para.append(line)
            
            if current_para:
                result.append(' '.join(current_para))
            
            text = '\n\n'.join([p for p in result if p])
        
        if text != original:
            self.improvements_log.append("Fixed line break formatting")
        
        return text

    def _remove_noise(self, text: str) -> str:
        """
        Remove OCR noise and artifacts
        """
        original = text
        
        # Remove isolated single characters (likely noise)
        text = re.sub(r'(?<=\s)[^\w\s](?=\s)', '', text)
        
        # Remove lines that are just punctuation or symbols
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            stripped = line.strip()
            # Keep line if it has actual content
            if not stripped:
                cleaned_lines.append(line)
            elif re.search(r'[a-zA-Z0-9]', stripped):
                cleaned_lines.append(line)
            elif len(stripped) > 10:  # Keep longer lines even without alphanumeric
                cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        if text != original:
            self.improvements_log.append("Removed OCR noise and artifacts")
        
        return text

    def _normalize_spacing(self, text: str) -> str:
        """
        Final spacing normalization
        """
        original = text
        
        # Normalize multiple spaces to single
        text = re.sub(r' +', ' ', text)
        
        # Normalize multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove leading/trailing whitespace from each line
        text = '\n'.join(line.strip() for line in text.split('\n'))
        
        if text != original:
            self.improvements_log.append("Normalized spacing")
        
        return text

    def convert_to_markdown(self, text: str) -> str:
        """
        Convert cleaned text to Markdown format
        """
        lines = text.split('\n')
        result = []
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                result.append('')
                continue
            
            # Detect headings (all caps lines)
            if stripped.isupper() and len(stripped) > 3 and len(stripped) < 100:
                result.append(f"\n## {stripped.title()}\n")
            # Detect bullet points
            elif stripped.startswith(('•', '-', '*', '►', '▪')):
                result.append(f"- {stripped[1:].strip()}")
            # Detect numbered lists
            elif re.match(r'^\d+[\.\)]\s', stripped):
                result.append(stripped)
            else:
                result.append(stripped)
        
        return '\n'.join(result)

    def convert_to_json_sections(self, text: str) -> Dict[str, Any]:
        """
        Convert cleaned text to structured JSON sections
        """
        sections = []
        current_section = {'title': 'Introduction', 'content': []}
        
        for line in text.split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            
            # Detect section headers
            if stripped.isupper() and len(stripped) > 3 and len(stripped) < 100:
                if current_section['content']:
                    sections.append(current_section)
                current_section = {'title': stripped.title(), 'content': []}
            else:
                current_section['content'].append(stripped)
        
        if current_section['content']:
            sections.append(current_section)
        
        return {
            'sections': sections,
            'total_sections': len(sections),
            'total_paragraphs': sum(len(s['content']) for s in sections)
        }


# Singleton instance
cleaning_service = TextCleaningService()
