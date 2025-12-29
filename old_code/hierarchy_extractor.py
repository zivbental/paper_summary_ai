#!/usr/bin/env python3
"""
Hierarchical PDF Structure Extractor

Uses Docling to extract layout-aware hierarchical structure (H1, H2, H3) from PDFs.
"""

import os
import re
from typing import Optional
from document_structure import DocumentStructure, DocumentNode, NodeType


def extract_hierarchy(pdf_path: str, config: Optional[dict] = None) -> DocumentStructure:
    """
    Extract hierarchical structure from PDF using Docling.
    
    Args:
        pdf_path: Path to the PDF file
        config: Optional configuration dictionary
        
    Returns:
        DocumentStructure object with hierarchical nodes
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption
        
        # Initialize Docling converter
        converter_options = {}
        if config:
            pdf_opts = config.get('hierarchy', {}).get('pdf_options', {})
            if pdf_opts:
                converter_options['format_options'] = {
                    InputFormat.PDF: PdfFormatOption(**pdf_opts)
                }
        
        converter = DocumentConverter(**converter_options)
        
        # Convert PDF to document model
        result = converter.convert(pdf_path)
        doc = result.document
        
        # Build hierarchical structure
        structure = DocumentStructure()
        
        # Extract title (usually first H1 or title element)
        title = extract_title(doc)
        structure.title = title
        
        # Extract hierarchical nodes
        root_nodes = extract_nodes_from_doc(doc, config)
        for node in root_nodes:
            structure.add_root_node(node)
        
        # Calculate total content words
        structure.total_content_words = structure.get_total_content_words()
        
        return structure
        
    except ImportError as e:
        raise ImportError(f"Docling not properly installed: {e}. Please install: pip install docling")
    except RuntimeError as e:
        error_msg = str(e)
        if "filename does not exists" in error_msg or "pdf_resources" in error_msg:
            raise Exception(
                f"Docling resource files are missing or corrupted. "
                f"This may indicate an incomplete installation. "
                f"Try reinstalling: pip install --force-reinstall docling-parse\n"
                f"Original error: {e}"
            )
        raise Exception(f"Runtime error during PDF extraction: {e}")
    except Exception as e:
        error_msg = str(e)
        if "not valid" in error_msg.lower():
            raise Exception(
                f"PDF file appears to be invalid or corrupted: {pdf_path}\n"
                f"Please verify the PDF file can be opened in a PDF viewer.\n"
                f"Original error: {e}"
            )
        raise Exception(f"Failed to extract hierarchy from PDF: {e}")


def extract_title(doc) -> str:
    """Extract document title from Docling document model."""
    try:
        # Try to get title from metadata
        if hasattr(doc, 'meta') and doc.meta:
            if hasattr(doc.meta, 'title') and doc.meta.title:
                return doc.meta.title.strip()
        
        # Try to find title in first heading
        if hasattr(doc, 'items'):
            for item in doc.items:
                if hasattr(item, 'heading') and item.heading:
                    # First heading is often the title
                    title = str(item.heading).strip()
                    if title:
                        return title
        
        return ""
    except Exception:
        return ""


def extract_nodes_from_doc(doc, config: Optional[dict] = None) -> list[DocumentNode]:
    """
    Extract hierarchical nodes from Docling document model.
    
    Args:
        doc: Docling document model
        config: Optional configuration
        
    Returns:
        List of root-level DocumentNode objects
    """
    max_depth = -1
    min_node_size = 50
    if config:
        hierarchy_cfg = config.get('hierarchy', {})
        max_depth = hierarchy_cfg.get('max_depth', -1)
        min_node_size = hierarchy_cfg.get('min_node_size', 50)
    
    root_nodes = []
    current_h1: Optional[DocumentNode] = None
    current_h2: Optional[DocumentNode] = None
    current_h3: Optional[DocumentNode] = None
    
    try:
        if not hasattr(doc, 'items'):
            # Fallback: try to extract from text content
            return extract_fallback_structure(doc)
        
        for item in doc.items:
            # Check if item is a heading
            heading_level = get_heading_level(item)
            heading_text = get_heading_text(item)
            content_text = get_content_text(item)
            
            if heading_level == 1:
                # H1 - New top-level section
                if current_h1 and current_h1.content.strip():
                    root_nodes.append(current_h1)
                
                current_h1 = DocumentNode(
                    node_type=NodeType.H1,
                    title=heading_text,
                    content=content_text
                )
                current_h2 = None
                current_h3 = None
                
            elif heading_level == 2:
                # H2 - Subsection
                if current_h1 is None:
                    # No H1 found yet, create one
                    current_h1 = DocumentNode(
                        node_type=NodeType.H1,
                        title="Introduction",
                        content=""
                    )
                
                if current_h2 and current_h2.content.strip():
                    current_h1.add_child(current_h2)
                
                current_h2 = DocumentNode(
                    node_type=NodeType.H2,
                    title=heading_text,
                    content=content_text
                )
                current_h3 = None
                
            elif heading_level == 3:
                # H3 - Sub-subsection
                if current_h1 is None:
                    current_h1 = DocumentNode(
                        node_type=NodeType.H1,
                        title="Introduction",
                        content=""
                    )
                if current_h2 is None:
                    current_h2 = DocumentNode(
                        node_type=NodeType.H2,
                        title=heading_text.split()[0] if heading_text else "Subsection",
                        content=""
                    )
                
                if current_h3 and current_h3.content.strip():
                    current_h2.add_child(current_h3)
                
                current_h3 = DocumentNode(
                    node_type=NodeType.H3,
                    title=heading_text,
                    content=content_text
                )
                
            elif heading_level == 0 and content_text:
                # Body text - add to current node
                if current_h3:
                    current_h3.content += "\n\n" + content_text
                elif current_h2:
                    current_h2.content += "\n\n" + content_text
                elif current_h1:
                    current_h1.content += "\n\n" + content_text
        
        # Add final nodes
        if current_h3 and current_h3.content.strip():
            if current_h2:
                current_h2.add_child(current_h3)
        if current_h2 and current_h2.content.strip():
            if current_h1:
                current_h1.add_child(current_h2)
        if current_h1 and (current_h1.content.strip() or current_h1.children):
            root_nodes.append(current_h1)
        
        # Filter by min_node_size
        filtered_nodes = []
        for node in root_nodes:
            if node.count_words() >= min_node_size or node.children:
                filtered_nodes.append(node)
        
        return filtered_nodes
        
    except Exception as e:
        # Fallback to regex-based extraction
        print(f"Warning: Docling structure extraction failed ({e}), using fallback method")
        return extract_fallback_structure(doc)


def get_heading_level(item) -> int:
    """Determine heading level from Docling item (1, 2, 3, or 0 for body text)."""
    try:
        if hasattr(item, 'heading'):
            heading = item.heading
            if heading:
                # Check heading level from style or structure
                if hasattr(heading, 'level'):
                    return heading.level
                # Check if it's a heading type
                heading_str = str(heading).strip()
                if not heading_str:
                    return 0
                
                # Heuristic: check formatting hints
                if hasattr(item, 'heading_level'):
                    return item.heading_level
                
                # Try to infer from text patterns
                if re.match(r'^(\d+\.\s+[A-Z])', heading_str):
                    return 1
                elif re.match(r'^(\d+\.\d+\s+[A-Z])', heading_str):
                    return 2
                elif re.match(r'^(\d+\.\d+\.\d+\s+)', heading_str):
                    return 3
        
        return 0
    except Exception:
        return 0


def get_heading_text(item) -> str:
    """Extract heading text from Docling item."""
    try:
        if hasattr(item, 'heading') and item.heading:
            return str(item.heading).strip()
        return ""
    except Exception:
        return ""


def get_content_text(item) -> str:
    """Extract body content text from Docling item."""
    try:
        content_parts = []
        
        # Try various content attributes
        if hasattr(item, 'text') and item.text:
            content_parts.append(str(item.text))
        if hasattr(item, 'content') and item.content:
            content_parts.append(str(item.content))
        if hasattr(item, 'body') and item.body:
            content_parts.append(str(item.body))
        
        # Combine all content
        content = "\n".join(content_parts)
        return content.strip()
    except Exception:
        return ""


def extract_fallback_structure(doc) -> list[DocumentNode]:
    """
    Fallback method: extract structure using regex patterns if Docling structure extraction fails.
    
    Args:
        doc: Docling document model or text content
        
    Returns:
        List of DocumentNode objects
    """
    try:
        # Get text content
        if hasattr(doc, 'export_to_markdown'):
            text = doc.export_to_markdown()
        elif hasattr(doc, 'text'):
            text = str(doc.text)
        else:
            text = str(doc)
        
        # Pattern matching for headings
        # H1: Usually all caps, or numbered like "1. Introduction"
        # H2: Usually "1.1 Subsection" or bold text
        # H3: Usually "1.1.1 Sub-subsection"
        
        lines = text.split('\n')
        root_nodes = []
        current_h1: Optional[DocumentNode] = None
        current_h2: Optional[DocumentNode] = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for H1: "1. SECTION NAME" or all caps line
            h1_match = re.match(r'^(\d+\.\s+)([A-Z][^\n]{10,})$', line)
            if h1_match:
                if current_h1:
                    root_nodes.append(current_h1)
                current_h1 = DocumentNode(
                    node_type=NodeType.H1,
                    title=h1_match.group(2),
                    content=""
                )
                current_h2 = None
                continue
            
            # Check for H2: "1.1 Subsection"
            h2_match = re.match(r'^(\d+\.\d+\s+)([^\n]{5,})$', line)
            if h2_match:
                if current_h1 is None:
                    current_h1 = DocumentNode(
                        node_type=NodeType.H1,
                        title="Introduction",
                        content=""
                    )
                if current_h2:
                    current_h1.add_child(current_h2)
                current_h2 = DocumentNode(
                    node_type=NodeType.H2,
                    title=h2_match.group(2),
                    content=""
                )
                continue
            
            # Check for H3: "1.1.1 Sub-subsection"
            h3_match = re.match(r'^(\d+\.\d+\.\d+\s+)([^\n]{5,})$', line)
            if h3_match:
                if current_h1 is None:
                    current_h1 = DocumentNode(
                        node_type=NodeType.H1,
                        title="Introduction",
                        content=""
                    )
                if current_h2 is None:
                    current_h2 = DocumentNode(
                        node_type=NodeType.H2,
                        title="Subsection",
                        content=""
                    )
                current_h2.add_child(DocumentNode(
                    node_type=NodeType.H3,
                    title=h3_match.group(2),
                    content=""
                ))
                continue
            
            # Body text
            if current_h2:
                current_h2.content += "\n" + line
            elif current_h1:
                current_h1.content += "\n" + line
        
        # Add final nodes
        if current_h2:
            if current_h1:
                current_h1.add_child(current_h2)
        if current_h1:
            root_nodes.append(current_h1)
        
        return root_nodes if root_nodes else []
        
    except Exception as e:
        raise Exception(f"Fallback structure extraction failed: {e}")

