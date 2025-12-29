"""PDF text extraction module using PyMuPDF."""

import fitz  # PyMuPDF
from typing import Dict, Optional
from pathlib import Path


class PDFExtractor:
    """Extract text from PDF files with structure preservation."""
    
    def __init__(self):
        """Initialize the PDF extractor."""
        pass
    
    def extract_text(self, pdf_path: str) -> str:
        """
        Extract all text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as a single string
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF extraction fails
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            text_parts = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                text_parts.append(text)
            
            doc.close()
            return "\n".join(text_parts)
        
        except Exception as e:
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    def extract_with_structure(self, pdf_path: str) -> Dict:
        """
        Extract text from PDF with page numbers and basic structure.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with extracted text, page info, and metadata
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            pages = []
            full_text = []
            
            # Extract metadata
            metadata = doc.metadata
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                pages.append({
                    "page_number": page_num + 1,
                    "text": text,
                    "char_count": len(text)
                })
                full_text.append(text)
            
            doc.close()
            
            return {
                "full_text": "\n".join(full_text),
                "pages": pages,
                "total_pages": len(pages),
                "metadata": metadata,
                "total_chars": sum(p["char_count"] for p in pages)
            }
        
        except Exception as e:
            raise Exception(f"Failed to extract structured text from PDF: {str(e)}")
    
    def get_metadata(self, pdf_path: str) -> Dict[str, Optional[str]]:
        """
        Extract metadata from PDF (title, authors, etc.).
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with PDF metadata
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            metadata = doc.metadata
            doc.close()
            return metadata
        
        except Exception as e:
            raise Exception(f"Failed to extract metadata from PDF: {str(e)}")

