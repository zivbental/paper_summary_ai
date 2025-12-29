"""Combine section summaries into final coherent review."""

from typing import Dict, List, Optional
from src.config import SummaryConfig
from src.deepseek_client import DeepSeekClient
from src.audio_formatter import AudioFormatter


class ReviewAssembler:
    """Combine section summaries into final coherent review."""
    
    def __init__(self, config: SummaryConfig):
        """
        Initialize the review assembler.
        
        Args:
            config: SummaryConfig object
        """
        self.config = config
        self.audio_formatter = AudioFormatter(config)
        
        # Initialize client for synthesis pass if needed
        if config.synthesis_pass:
            self.client = DeepSeekClient(
                api_key=config.api_key,
                base_url=config.base_url,
                model_name=config.model_name
            )
        else:
            self.client = None
    
    def assemble_review(self, section_summaries: Dict[str, str], paper_title: Optional[str] = None) -> str:
        """
        Assemble section summaries into final review.
        
        Args:
            section_summaries: Dictionary mapping section names to summaries
            paper_title: Optional paper title to include at the beginning
            
        Returns:
            Final assembled review text
        """
        # Create initial structure
        review = self.create_final_structure(section_summaries)
        
        # Add paper title at the beginning if provided
        if paper_title:
            review = f"PAPER TITLE: {paper_title}\n\n{review}"
        
        # Add transitions between sections
        if self.config.section_transitions:
            review = self.add_transitions(review, section_summaries)
        
        # Optional synthesis pass for coherence (disabled by default to preserve word count)
        # If enabled, this may reduce the total word count
        if self.config.synthesis_pass and self.client:
            review = self.synthesis_pass(review, section_summaries)
        
        # Format for audio
        review = self.audio_formatter.format_for_audio(review)
        
        # Remove all asterisks (*) from the text (model sometimes still generates them)
        review = self._remove_asterisks(review)
        
        # Add word count (without special symbols)
        word_count = len(review.split())
        review += f"\n\nWord count: {word_count}"
        
        return review
    
    def create_final_structure(self, section_summaries: Dict[str, str]) -> str:
        """
        Organize sections with headers.
        
        Args:
            section_summaries: Dictionary of section summaries
            
        Returns:
            Structured review text
        """
        # Define section order
        section_order = [
            'executive_summary',
            'abstract',
            'introduction',
            'background',
            'methodology',
            'results',
            'discussion',
            'critical_analysis',
            'conclusion'
        ]
        
        review_parts = []
        
        # Add sections in order (without headers for audio-friendly format)
        for section_name in section_order:
            if section_name in section_summaries and section_summaries[section_name]:
                content = section_summaries[section_name].strip()
                # Remove any markdown formatting that might have slipped through
                content = self._clean_markdown(content)
                review_parts.append(f"{content}\n")
        
        # Add any remaining sections not in the standard order
        for section_name, content in section_summaries.items():
            if section_name not in section_order and content:
                content = content.strip()
                content = self._clean_markdown(content)
                review_parts.append(f"{content}\n")
        
        return "\n\n".join(review_parts)
    
    def _format_section_header(self, section_name: str) -> str:
        """Format section name as a header."""
        # Convert snake_case to Title Case
        formatted = section_name.replace('_', ' ').title()
        
        # Special formatting for common sections
        formatting = {
            'Executive Summary': 'EXECUTIVE SUMMARY',
            'Abstract': 'ABSTRACT',
            'Introduction': 'INTRODUCTION',
            'Background': 'BACKGROUND',
            'Methodology': 'METHODOLOGY',
            'Results': 'RESULTS',
            'Discussion': 'DISCUSSION',
            'Critical Analysis': 'CRITICAL ANALYSIS',
            'Conclusion': 'CONCLUSION'
        }
        
        return formatting.get(formatted, formatted.upper())
    
    def _clean_markdown(self, text: str) -> str:
        """
        Minimal text normalization - preserves all content.
        
        This function only normalizes whitespace and does NOT remove any text content.
        
        Args:
            text: Text to normalize
            
        Returns:
            Text with normalized whitespace (all content preserved)
        """
        import re
        
        # Only normalize whitespace - preserve all content
        # Clean up multiple spaces (but preserve single spaces)
        text = re.sub(r' +', ' ', text)
        # Normalize multiple newlines to double newlines (paragraph breaks)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def _remove_asterisks(self, text: str) -> str:
        """
        Remove all asterisk symbols (*) from text.
        
        This is a post-processing step to remove asterisks that the model
        may still generate despite instructions to avoid them.
        
        Args:
            text: Text that may contain asterisks
            
        Returns:
            Text with all asterisks removed
        """
        # Remove all asterisk characters
        return text.replace('*', '')
    
    def add_transitions(self, review: str, section_summaries: Dict[str, str]) -> str:
        """
        Add connecting phrases between sections.
        
        Args:
            review: Current review text
            section_summaries: Dictionary of section summaries
            
        Returns:
            Review with improved transitions
        """
        # This is a basic implementation
        # More sophisticated versions could use LLM to generate transitions
        
        # Common transition phrases
        transitions = [
            "Moving forward,",
            "Building on this,",
            "In addition,",
            "Furthermore,",
            "Moreover,",
            "Additionally,",
            "It is also important to note that",
            "Another key aspect is",
            "Turning to the next section,",
            "Shifting focus to",
        ]
        
        # Split into sections and add transitions
        sections = review.split('\n\n')
        result = []
        
        for i, section in enumerate(sections):
            result.append(section)
            
            # Add transition before next section (if not last)
            if i < len(sections) - 1 and section.strip():
                # Check if next section starts a new major section
                next_section = sections[i + 1]
                if next_section and len(next_section.split('\n')[0]) < 50:
                    # Likely a header, add transition
                    result.append("")
        
        return '\n\n'.join(result)
    
    def synthesis_pass(self, review: str, section_summaries: Dict[str, str]) -> str:
        """
        Final synthesis pass to ensure coherence and consistency.
        
        Args:
            review: Current review text
            section_summaries: Dictionary of section summaries
            
        Returns:
            Synthesized and polished review
        """
        if not self.client:
            return review
        
        # Build synthesis prompt
        prompt = f"""Review and refine the following comprehensive paper summary to ensure:
1. Coherent flow between all sections
2. Consistent terminology throughout
3. Smooth transitions between sections
4. No repetition or redundancy
5. Natural language suitable for audio narration
6. Proper structure and organization

Current summary:
{review}

Please provide the refined, polished version that maintains all key information while improving coherence and flow:"""
        
        system_prompt = """You are an expert editor specializing in academic writing and audio narration. Your task is to refine summaries to ensure they flow naturally when read aloud while maintaining academic rigor."""
        
        try:
            synthesized = self.client.generate_summary(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=self.config.max_tokens_per_section * 2,  # Allow more tokens for synthesis
                temperature=self.config.temperature
            )
            return synthesized
        except Exception as e:
            # If synthesis fails, return original
            print(f"Warning: Synthesis pass failed: {e}. Using original review.")
            return review

