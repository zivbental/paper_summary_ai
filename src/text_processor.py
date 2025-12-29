"""Text cleaning and preprocessing utilities."""

import re
from typing import Optional


class TextProcessor:
    """Clean and normalize extracted text for LLM processing."""
    
    def __init__(self):
        """Initialize the text processor."""
        pass
    
    def clean_text(self, text: str) -> str:
        """
        Remove extra whitespace, fix encoding issues, and clean text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Fix common encoding issues
        text = text.replace('\ufeff', '')  # Remove BOM
        text = text.replace('\x00', '')  # Remove null bytes
        
        # Normalize line breaks
        text = text.replace('\r\n', '\n')
        text = text.replace('\r', '\n')
        
        # Remove excessive whitespace
        text = self.normalize_whitespace(text)
        
        # Remove excessive blank lines (more than 2 consecutive)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def normalize_whitespace(self, text: str) -> str:
        """
        Standardize spacing in text.
        
        Args:
            text: Text to normalize
            
        Returns:
            Text with normalized whitespace
        """
        if not text:
            return ""
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Ensure single space after periods (unless followed by capital letter or number)
        text = re.sub(r'\. +', '. ', text)
        text = re.sub(r'\.([A-Z0-9])', r'. \1', text)
        
        # Normalize tabs to spaces
        text = text.replace('\t', ' ')
        
        return text
    
    def detect_language(self, text: str) -> str:
        """
        Simple language detection (basic implementation).
        
        Args:
            text: Text to analyze
            
        Returns:
            Detected language code (default: 'en')
        """
        # Simple heuristic: check for common English words
        # This is a basic implementation; could be enhanced with langdetect library
        if not text:
            return 'en'
        
        sample = text[:1000].lower()
        english_indicators = ['the', 'and', 'is', 'are', 'was', 'were', 'this', 'that']
        english_count = sum(1 for word in english_indicators if word in sample)
        
        # If we find many English indicators, assume English
        if english_count >= 3:
            return 'en'
        
        # Default to English
        return 'en'
    
    def remove_special_characters(self, text: str, preserve_punctuation: bool = True) -> str:
        """
        Remove special characters while optionally preserving punctuation.
        
        Args:
            text: Text to clean
            preserve_punctuation: If True, keep standard punctuation
            
        Returns:
            Cleaned text
        """
        if preserve_punctuation:
            # Keep alphanumeric, spaces, and common punctuation
            text = re.sub(r'[^\w\s.,;:!?()\[\]{}\-"\']', ' ', text)
        else:
            # Keep only alphanumeric and spaces
            text = re.sub(r'[^\w\s]', ' ', text)
        
        return self.normalize_whitespace(text)
    
    def extract_sentences(self, text: str) -> list:
        """
        Split text into sentences.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting (could be enhanced with nltk)
        sentences = re.split(r'[.!?]+\s+', text)
        return [s.strip() for s in sentences if s.strip()]

