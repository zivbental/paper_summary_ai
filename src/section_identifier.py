"""Identify major sections of academic papers."""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict


@dataclass
class Section:
    """Represents a section of a paper."""
    name: str
    content: str
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None


class SectionIdentifier:
    """Identify major sections of academic papers."""
    
    # Common section headers with variations
    SECTION_PATTERNS = {
        'abstract': [
            r'^\s*(?:abstract|summary)\s*$',
            r'^\s*\d+\.?\s*(?:abstract|summary)\s*$',
        ],
        'introduction': [
            r'^\s*(?:introduction|intro)\s*$',
            r'^\s*\d+\.?\s*(?:introduction|intro)\s*$',
            r'^\s*(?:1\.?\s*)?introduction\s*$',
        ],
        'background': [
            r'^\s*(?:background|related\s+work|literature\s+review)\s*$',
            r'^\s*\d+\.?\s*(?:background|related\s+work|literature\s+review)\s*$',
        ],
        'methodology': [
            r'^\s*(?:methodology|methods|method|experimental\s+setup|materials\s+and\s+methods)\s*$',
            r'^\s*\d+\.?\s*(?:methodology|methods|method)\s*$',
        ],
        'results': [
            r'^\s*(?:results|findings|experimental\s+results)\s*$',
            r'^\s*\d+\.?\s*(?:results|findings)\s*$',
        ],
        'discussion': [
            r'^\s*(?:discussion|analysis)\s*$',
            r'^\s*\d+\.?\s*(?:discussion|analysis)\s*$',
        ],
        'conclusion': [
            r'^\s*(?:conclusion|conclusions|summary)\s*$',
            r'^\s*\d+\.?\s*(?:conclusion|conclusions)\s*$',
        ],
        'references': [
            r'^\s*(?:references|bibliography|works\s+cited)\s*$',
            r'^\s*\d+\.?\s*(?:references|bibliography)\s*$',
        ],
    }
    
    def __init__(self):
        """Initialize the section identifier."""
        # Compile regex patterns
        self.compiled_patterns = {}
        for section_name, patterns in self.SECTION_PATTERNS.items():
            self.compiled_patterns[section_name] = [
                re.compile(pattern, re.IGNORECASE | re.MULTILINE)
                for pattern in patterns
            ]
    
    def identify_sections(self, text: str, pages: Optional[List[Dict]] = None) -> List[Section]:
        """
        Parse paper structure and identify major sections.
        
        Args:
            text: Full text of the paper
            pages: Optional list of page dictionaries with page numbers
            
        Returns:
            List of Section objects
        """
        if not text:
            return []
        
        # Find section headers
        section_matches = self._find_section_headers(text)
        
        if not section_matches:
            # Fallback: split by pages or create default sections
            return self._create_default_sections(text, pages)
        
        # Extract sections based on found headers
        sections = self._extract_sections(text, section_matches, pages)
        
        return sections
    
    def _find_section_headers(self, text: str) -> List[Tuple[str, int, str]]:
        """
        Find section headers in text.
        
        Returns:
            List of tuples: (section_name, position, matched_text)
        """
        matches = []
        lines = text.split('\n')
        
        for line_num, line in enumerate(lines):
            line_stripped = line.strip()
            if not line_stripped or len(line_stripped) > 100:
                continue
            
            # Check if line matches any section pattern
            for section_name, patterns in self.compiled_patterns.items():
                for pattern in patterns:
                    if pattern.match(line_stripped):
                        # Calculate character position
                        char_pos = sum(len(lines[i]) + 1 for i in range(line_num))
                        matches.append((section_name, char_pos, line_stripped))
                        break
        
        # Sort by position
        matches.sort(key=lambda x: x[1])
        
        # Remove duplicates (keep first occurrence)
        seen = set()
        unique_matches = []
        for match in matches:
            section_name = match[0]
            if section_name not in seen:
                seen.add(section_name)
                unique_matches.append(match)
        
        return unique_matches
    
    def _extract_sections(self, text: str, matches: List[Tuple[str, int, str]], 
                         pages: Optional[List[Dict]] = None) -> List[Section]:
        """Extract section content based on header matches."""
        sections = []
        
        for i, (section_name, start_pos, header_text) in enumerate(matches):
            # Determine end position (start of next section or end of text)
            if i + 1 < len(matches):
                end_pos = matches[i + 1][1]
            else:
                end_pos = len(text)
            
            # Extract content
            content = text[start_pos:end_pos].strip()
            # Remove the header line from content
            content_lines = content.split('\n')
            if content_lines and content_lines[0].strip().lower() == header_text.lower():
                content = '\n'.join(content_lines[1:]).strip()
            
            # Determine page numbers if available
            start_page = None
            end_page = None
            if pages:
                start_page = self._char_to_page(start_pos, pages)
                end_page = self._char_to_page(end_pos, pages)
            
            section = Section(
                name=section_name,
                content=content,
                start_page=start_page,
                end_page=end_page,
                start_char=start_pos,
                end_char=end_pos
            )
            sections.append(section)
        
        return sections
    
    def _char_to_page(self, char_pos: int, pages: List[Dict]) -> Optional[int]:
        """Convert character position to page number."""
        current_pos = 0
        for page in pages:
            page_text = page.get('text', '')
            page_length = len(page_text) + 1  # +1 for newline
            if current_pos <= char_pos < current_pos + page_length:
                return page.get('page_number')
            current_pos += page_length
        return None
    
    def _create_default_sections(self, text: str, pages: Optional[List[Dict]] = None) -> List[Section]:
        """
        Create default sections if structure is unclear.
        Split text into logical sections based on length.
        """
        # Estimate sections based on text length
        text_length = len(text)
        num_sections = max(5, min(8, text_length // 5000))  # 5-8 sections
        
        # Try to find natural break points (double newlines, page breaks)
        break_points = []
        
        # Find double newlines as potential section breaks
        for match in re.finditer(r'\n\n+', text):
            break_points.append(match.start())
        
        # If we have pages, use page boundaries
        if pages:
            current_pos = 0
            for page in pages:
                page_text = page.get('text', '')
                page_length = len(page_text) + 1
                break_points.append(current_pos)
                current_pos += page_length
        
        break_points = sorted(set(break_points))
        
        # Default section names
        default_names = [
            'abstract',
            'introduction',
            'methodology',
            'results',
            'discussion',
            'conclusion'
        ]
        
        sections = []
        section_length = text_length // len(default_names)
        
        for i, name in enumerate(default_names):
            start_pos = i * section_length
            end_pos = (i + 1) * section_length if i + 1 < len(default_names) else text_length
            
            # Adjust to nearest break point if available
            if break_points:
                # Find closest break point
                closest_start = min(break_points, key=lambda x: abs(x - start_pos))
                if abs(closest_start - start_pos) < section_length // 4:
                    start_pos = closest_start
                
                if i + 1 < len(default_names):
                    closest_end = min(break_points, key=lambda x: abs(x - end_pos))
                    if abs(closest_end - end_pos) < section_length // 4:
                        end_pos = closest_end
            
            content = text[start_pos:end_pos].strip()
            
            # Determine page numbers
            start_page = None
            end_page = None
            if pages:
                start_page = self._char_to_page(start_pos, pages)
                end_page = self._char_to_page(end_pos, pages)
            
            section = Section(
                name=name,
                content=content,
                start_page=start_page,
                end_page=end_page,
                start_char=start_pos,
                end_char=end_pos
            )
            sections.append(section)
        
        return sections

