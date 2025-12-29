"""Audio-friendly text formatting for narration."""

import re
from typing import Optional
from src.config import SummaryConfig


class AudioFormatter:
    """Format text to be audio-friendly for narration."""
    
    def __init__(self, config: SummaryConfig):
        """
        Initialize the audio formatter.
        
        Args:
            config: SummaryConfig with audio formatting settings
        """
        self.config = config
    
    def format_for_audio(self, text: str) -> str:
        """
        Format text for audio narration.
        
        Args:
            text: Text to format
            
        Returns:
            Audio-friendly formatted text
        """
        if not self.config.audio_formatting_enabled:
            return text
        
        # Apply all formatting steps
        formatted = text
        
        # Remove audio-unfriendly elements
        formatted = self.remove_audio_unfriendly_elements(formatted)
        
        # Format numbers
        if self.config.number_format == "spoken":
            formatted = self.format_numbers(formatted, mode="spoken")
        
        # Format citations
        formatted = self.format_citations(formatted)
        
        # Add pause markers if enabled
        if self.config.pause_markers:
            formatted = self.add_pause_markers(formatted)
        
        # Ensure smooth transitions
        if self.config.section_transitions:
            formatted = self.format_section_transitions(formatted)
        
        # Final cleanup
        formatted = self.final_cleanup(formatted)
        
        return formatted
    
    def format_numbers(self, text: str, mode: str = "spoken") -> str:
        """
        Convert numbers to spoken form if needed.
        
        Args:
            text: Text containing numbers
            mode: "spoken" or "numeric"
            
        Returns:
            Text with formatted numbers
        """
        if mode != "spoken":
            return text
        
        # Dictionary for number words
        number_words = {
            '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
            '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
            '10': 'ten', '11': 'eleven', '12': 'twelve', '13': 'thirteen',
            '14': 'fourteen', '15': 'fifteen', '16': 'sixteen', '17': 'seventeen',
            '18': 'eighteen', '19': 'nineteen', '20': 'twenty'
        }
        
        # For now, keep numbers as-is but add context
        # Full number-to-words conversion is complex and context-dependent
        # This is a simplified version
        
        # Convert simple percentages to spoken form
        def replace_percentage(match):
            num = match.group(1)
            if num in number_words:
                return f"{number_words[num]} percent"
            return f"{num} percent"
        
        text = re.sub(r'(\d+)%', replace_percentage, text)
        
        # Add "approximately" or "about" for decimal numbers to make them audio-friendly
        text = re.sub(r'(\d+\.\d+)', r'approximately \1', text)
        
        return text
    
    def format_citations(self, text: str) -> str:
        """
        Format citations for audio narration.
        
        Args:
            text: Text with citations
            
        Returns:
            Text with audio-friendly citations
        """
        # Fix malformed citations like "as shown in DPM' study" or "as shown in GRAB5-HTapproximately 1.0' study"
        # These are likely model errors where it's trying to cite but formatting incorrectly
        
        # Fix patterns like "as shown in X' study" where X is not a proper name
        def fix_malformed_citation(match):
            content = match.group(1)
            # If it looks like a technical term, abbreviation, or number, remove the citation format
            if re.match(r'^[A-Z0-9\-\.\s]+$', content) and len(content) < 30:
                # Likely a technical term, not a citation - remove the citation wrapper
                return f"as mentioned in the study"
            # Otherwise, try to format it properly
            return f"as shown in {content}'s study"
        
        # Fix malformed citations: "as shown in [something]' study"
        # Use [^'] to match anything except single quote, properly escaped
        text = re.sub(r"as shown in ([^\']+)\'?\s*study", fix_malformed_citation, text, flags=re.IGNORECASE)
        
        # Convert (Author et al., 2023) to "as shown in Author and colleagues' 2023 study"
        def format_citation(match):
            authors = match.group(1).strip()
            year = match.group(2) if match.group(2) else ""
            
            # Skip if it looks like a technical term or abbreviation
            if re.match(r'^[A-Z0-9\-\.\s]+$', authors) and len(authors) < 30:
                return match.group(0)  # Keep original
            
            # Handle "et al."
            if "et al" in authors.lower():
                author_part = authors.replace("et al.", "").replace("et al", "").strip()
                if author_part and not re.match(r'^[A-Z0-9\-\.]+$', author_part):
                    year_text = f" {year}" if year else ""
                    return f"as shown in {author_part} and colleagues'{year_text} study"
                else:
                    year_text = f" {year}" if year else ""
                    return f"as shown in researchers'{year_text} study"
            else:
                # Single author
                year_text = f" {year}" if year else ""
                return f"as shown in {authors}'{year_text} study"
        
        # Pattern: (Author et al., 2023) or (Author, 2023)
        text = re.sub(r'\(([^,)]+)(?:,\s*)?(\d{4})?\)', format_citation, text)
        
        # Convert [1,2,3] style citations to "as referenced in previous studies"
        text = re.sub(r'\[[\d,\s]+\]', "as referenced in previous studies", text)
        
        # Clean up any remaining malformed patterns
        # Remove standalone apostrophes that don't make sense
        text = re.sub(r"(\w+)'\s*study", r"\1's study", text)
        
        return text
    
    def remove_audio_unfriendly_elements(self, text: str) -> str:
        """
        Remove complex formatting, LaTeX, and other audio-unfriendly elements.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        # Remove LaTeX commands (basic)
        text = re.sub(r'\\[a-zA-Z]+\{([^}]+)\}', r'\1', text)
        text = re.sub(r'\$([^$]+)\$', r'\1', text)  # Inline math
        text = re.sub(r'\$\$([^$]+)\$\$', r'\1', text)  # Display math
        
        # Remove special symbols that don't work well in audio
        replacements = {
            '→': 'to',
            '←': 'from',
            '±': 'plus or minus',
            '×': 'times',
            '÷': 'divided by',
            '≤': 'less than or equal to',
            '≥': 'greater than or equal to',
            '≠': 'not equal to',
            '≈': 'approximately',
            '∞': 'infinity',
            'α': 'alpha',
            'β': 'beta',
            'γ': 'gamma',
            'δ': 'delta',
            'θ': 'theta',
            'λ': 'lambda',
            'μ': 'mu',
            'σ': 'sigma',
            'π': 'pi',
        }
        
        for symbol, replacement in replacements.items():
            text = text.replace(symbol, replacement)
        
        # Remove URLs (keep domain if needed)
        text = re.sub(r'https?://[^\s]+', '[URL removed]', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '[email removed]', text)
        
        # Convert abbreviations to full words where appropriate
        abbreviations = {
            'e.g.': 'for example',
            'i.e.': 'that is',
            'etc.': 'and so on',
            'vs.': 'versus',
            'w/': 'with',
            'w/o': 'without',
        }
        
        for abbr, full in abbreviations.items():
            text = re.sub(r'\b' + re.escape(abbr) + r'\b', full, text, flags=re.IGNORECASE)
        
        return text
    
    def add_pause_markers(self, text: str) -> str:
        """
        Add markers for natural pauses in audio.
        
        Args:
            text: Text to add pause markers to
            
        Returns:
            Text with pause markers
        """
        # Add pause after periods (if not already present)
        text = re.sub(r'\.([A-Z])', r'. [PAUSE] \1', text)
        
        # Add pause after question marks and exclamation marks
        text = re.sub(r'([!?])([A-Z])', r'\1 [PAUSE] \2', text)
        
        # Add pause after colons (for lists or emphasis)
        text = re.sub(r':([A-Z])', r': [PAUSE] \1', text)
        
        # Remove excessive pauses
        text = re.sub(r'\[PAUSE\]\s*\[PAUSE\]+', '[PAUSE]', text)
        
        return text
    
    def format_section_transitions(self, text: str) -> str:
        """
        Ensure smooth transitions between sections.
        
        Args:
            text: Text to format
            
        Returns:
            Text with improved transitions
        """
        # Ensure proper paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Add transition phrases where needed (basic implementation)
        # This could be enhanced with more sophisticated logic
        
        return text
    
    def final_cleanup(self, text: str) -> str:
        """
        Final cleanup of formatted text.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Ensure proper spacing around pause markers
        text = re.sub(r'\s*\[PAUSE\]\s*', ' [PAUSE] ', text)
        
        # Remove trailing whitespace
        text = text.strip()
        
        return text

