"""Section-by-section summarization with prompt engineering."""

from typing import Dict, Optional
from src.deepseek_client import DeepSeekClient
from src.section_identifier import Section
from src.config import SummaryConfig


class SectionSummarizer:
    """Generate detailed summaries for each section using DeepSeek."""
    
    def __init__(self, config: SummaryConfig):
        """
        Initialize the section summarizer.
        
        Args:
            config: SummaryConfig object with all settings
        """
        self.config = config
        self.client = DeepSeekClient(
            api_key=config.api_key,
            base_url=config.base_url,
            model_name=config.model_name
        )
    
    def summarize_section(self, section: Section, full_paper_context: str, 
                        section_config: Optional[Dict] = None) -> str:
        """
        Generate detailed summary for a section.
        
        Args:
            section: Section object to summarize
            full_paper_context: Full paper text for context
            section_config: Optional section-specific config override
            
        Returns:
            Generated section summary
        """
        # Get section-specific target words
        target_words = self._get_target_words(section.name, section_config)
        
        # Calculate max_tokens based on target words: 1.4 tokens per word + 20% buffer for safety
        estimated_tokens = int(target_words * 1.4 * 1.2)
        max_tokens = min(estimated_tokens, self.config.max_tokens_per_section)
        
        # Build prompts
        system_prompt = self.build_system_prompt()
        section_prompt = self.build_section_prompt(
            section=section,
            full_paper_context=full_paper_context,
            target_words=target_words
        )
        
        # Generate summary
        summary = self.client.generate_summary(
            prompt=section_prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=self.config.temperature
        )
        
        # Ensure word count is met through iterative refinement
        summary = self._ensure_word_count(
            text=summary,
            target_words=target_words,
            section=section,
            full_paper_context=full_paper_context,
            system_prompt=system_prompt
        )
        
        return summary
    
    def build_system_prompt(self) -> str:
        """
        Build system prompt based on configuration.
        
        Returns:
            System prompt string
        """
        base_prompt = """You are an expert academic reviewer generating FACTUAL summaries based EXCLUSIVELY on the provided research paper. Your summaries will be converted to audio narration, so write in clear, conversational language suitable for spoken delivery.

CRITICAL ACCURACY REQUIREMENTS:
- Base your summary ONLY on information explicitly stated in the provided paper
- Do NOT add general knowledge, speculation, or information not in the paper
- Do NOT use filler phrases, vague statements, or padding to reach word counts
- Include specific quantitative data, methodologies, and findings from the paper
- Cite specific results, figures, tables, and experimental outcomes mentioned in the paper
- If information is not in the paper, do NOT include it
- Every claim must be traceable to the provided paper content
- Avoid generic statements like "the study shows" - instead say "the study found a 15% increase" with specific numbers

CRITICAL FORMATTING REQUIREMENTS FOR AUDIO NARRATION:
- ALWAYS write complete sentences - NEVER cut off mid-sentence, even if approaching word limits
- Every sentence MUST end with proper punctuation: period (.), exclamation mark (!), or question mark (?)
- If you reach the word limit, complete the current sentence before stopping - it's better to slightly exceed than to leave sentences incomplete

ABSOLUTELY FORBIDDEN SYMBOLS AND FORMATTING:
- NEVER use asterisks (*) in ANY form - single asterisk, double asterisk (**), or any asterisk combination
- NEVER use bold formatting, markdown, or any special symbols
- FORBIDDEN symbols: *, **, #, [, ], {, }, |, ~, ^, _, `, and ALL other special formatting characters
- Use ONLY plain text words, letters, numbers, and standard punctuation: . , ! ? : ; - ( ) " '
- Write in continuous paragraphs with natural sentence flow using ONLY simple words
- Do NOT use section headers, markdown formatting, bullet points, or special markers
- Write as plain text prose suitable for direct audio narration - ONLY words and standard punctuation

Key requirements:
- Use natural, flowing language that sounds good when read aloud
- Maintain academic rigor while being accessible
- Include specific methodologies, quantitative results, and examples FROM THE PAPER
- Use smooth transitions between ideas
- Avoid complex formatting, LaTeX notation, or symbols that don't translate to audio
- Write complete sentences with proper punctuation for natural pauses
- Use full words instead of abbreviations where appropriate for clarity
"""
        
        # Add detail level guidance
        detail_guidance = {
            'high-level': "Focus on main concepts and high-level findings. Provide overview without excessive detail.",
            'balanced': "Balance high-level insights with specific details. Include key methodologies and quantitative results.",
            'detailed': "Provide comprehensive detail including specific methodologies, data points, examples, and case studies. Include quantitative results and statistical findings."
        }
        
        base_prompt += f"\nDetail level: {detail_guidance.get(self.config.detail_level, detail_guidance['balanced'])}"
        
        # Add focus guidance
        if self.config.focus == 'methodology':
            base_prompt += "\nFocus: Emphasize methodological approaches, experimental design, and analytical techniques."
        elif self.config.focus == 'results':
            base_prompt += "\nFocus: Emphasize findings, results, data, and outcomes. Include quantitative measures."
        elif self.config.focus == 'custom' and self.config.custom_focus_areas:
            areas = ', '.join(self.config.custom_focus_areas)
            base_prompt += f"\nFocus: Pay special attention to: {areas}"
        
        return base_prompt
    
    def build_section_prompt(self, section: Section, full_paper_context: str, 
                            target_words: int) -> str:
        """
        Build section-specific prompt.
        
        Args:
            section: Section to summarize
            full_paper_context: Full paper text
            target_words: Target word count for this section
            
        Returns:
            Formatted prompt string
        """
        # Section name formatting
        section_name_display = section.name.replace('_', ' ').title()
        
        # Calculate word count ranges
        min_words = int(target_words * 0.9)
        max_words = int(target_words * 1.1)
        
        prompt = f"""TASK: Generate a comprehensive, detailed summary of the {section_name_display} section from this research paper.

WORD COUNT REQUIREMENT (STRICT):
- Target: EXACTLY {target_words} words
- Minimum: {min_words} words (90% of target) - YOU MUST REACH AT LEAST THIS
- Maximum: {max_words} words (110% of target)
- Do NOT stop generating until you reach at least {min_words} words
- Count your words as you write to ensure you meet the requirement

SENTENCE COMPLETION REQUIREMENT (CRITICAL):
- You MUST complete every sentence you start - never leave sentences incomplete
- If approaching the word limit, finish the current sentence even if it means slightly exceeding the limit
- Every sentence must end with a period (.), exclamation mark (!), or question mark (?)

ABSOLUTELY FORBIDDEN - DO NOT USE:
- NEVER use asterisks (*) in ANY format - single *, double **, or any asterisk combination
- NEVER use bold, markdown, or any formatting symbols
- NO section headers, NO markdown, NO bullet points, NO special markers
- Write as continuous, flowing prose using ONLY plain text words
- Use ONLY: letters, numbers, spaces, and standard punctuation (. , ! ? : ; - ( ) " ')
- FORBIDDEN: *, **, #, [, ], {{, }}, |, ~, ^, _, `, and ALL other special symbols

PLAN-AND-WRITE APPROACH:
Step 1: First, create a brief outline (2-3 sentences) of the key points you will cover from this section
Step 2: Then write the full detailed summary, ensuring you reach the target word count of {target_words} words

FACTUAL ACCURACY REQUIREMENTS:
- Base content ONLY on the provided section text and paper context below
- Include specific data points, numbers, percentages, and findings from the paper
- Avoid vague statements like "the study shows" - instead say "the study found a 15% increase" with specific numbers
- Do NOT add general knowledge, speculation, or information not in the paper
- Do NOT use filler phrases or padding - only factual content from the paper
- Every claim must be traceable to the provided paper content
- Include specific methodologies, experimental details, and quantitative results mentioned in the paper

ABSOLUTE FORMATTING RESTRICTIONS - STRICTLY ENFORCED:
- NEVER use asterisks (*) in ANY form - this is CRITICAL for audio generation
- NEVER use bold (**), markdown (#), or ANY special formatting symbols
- FORBIDDEN symbols: *, **, #, [, ], {{, }}, |, ~, ^, _, `, and ALL other special characters
- NO section headers, NO bullet points, NO lists with special characters
- Write in plain text paragraphs using ONLY simple words
- ALLOWED: letters, numbers, spaces, and standard punctuation: . , ! ? : ; - ( ) " '
- Your output must be 100% plain text - if you use ANY special symbol, the audio will fail

Detail level: {self.config.detail_level}

"""
        
        # Include full paper context if configured
        if self.config.include_full_context:
            prompt += f"""Full paper context (for reference and to maintain coherence - use ONLY information from here):
{full_paper_context[:50000]}

"""
        
        prompt += f"""Section to summarize ({section_name_display}):
{section.content}

"""
        
        prompt += """ADDITIONAL REQUIREMENTS:
- Write for audio narration: use clear, natural language that flows when spoken
- Include specific methodologies, quantitative results, and examples FROM THE PAPER
- Maintain academic rigor while being accessible
- Use smooth transitions and connecting phrases
- Avoid complex mathematical notation (describe it in words)
- Format citations for audio (e.g., "as shown in Smith and colleagues' 2023 study")
- Include key data points, figures, tables, and findings mentioned in the paper
- Use examples and case studies from the paper to illustrate points
- Ensure the summary is self-contained but flows with the overall paper review

Now generate the summary following the Plan-and-Write approach. First provide a brief outline, then write the full summary of {target_words} words:"""
        
        return prompt
    
    def _get_target_words(self, section_name: str, 
                          section_config: Optional[Dict] = None) -> int:
        """
        Get target word count for a section.
        
        Args:
            section_name: Name of the section
            section_config: Optional section config override
            
        Returns:
            Target word count
        """
        # Check section config override first
        if section_config and 'target_words' in section_config:
            return section_config['target_words']
        
        # Check config sections
        if section_name in self.config.sections:
            section_cfg = self.config.sections[section_name]
            if section_cfg.enabled:
                return section_cfg.target_words
        
        # Default based on section name
        defaults = {
            'abstract': 300,
            'executive_summary': 500,
            'introduction': 800,
            'background': 1000,
            'methodology': 1500,
            'results': 2000,
            'discussion': 1500,
            'critical_analysis': 1000,
            'conclusion': 700,
            'references': 0  # Skip references
        }
        
        return defaults.get(section_name, 500)
    
    def _ensure_word_count(self, text: str, target_words: int, 
                          section: Section, full_paper_context: str,
                          system_prompt: str) -> str:
        """
        Ensure generated text meets target word count through iterative refinement.
        
        Args:
            text: Generated summary text
            target_words: Target word count
            section: Section object
            full_paper_context: Full paper text
            system_prompt: System prompt to use for continuation
            
        Returns:
            Text that meets minimum word count requirement
        """
        current_words = len(text.split())
        min_words = int(target_words * 0.9)
        
        # If we're below minimum, generate continuation
        if current_words < min_words:
            section_name_display = section.name.replace('_', ' ').title()
            words_needed = target_words - current_words
            
            continuation_prompt = f"""The previous summary for the {section_name_display} section was only {current_words} words, but it needs to be {target_words} words total.

Previous summary:
{text}

CRITICAL REQUIREMENTS:
- Continue and expand this summary using ONLY information from the provided paper
- Add {words_needed} more words to reach the target of {target_words} words
- Include more specific details, data points, quantitative results, and findings from the paper
- Do NOT add filler content, general knowledge, or speculation
- Every addition must be factual content from the paper
- Focus on adding specific methodologies, experimental details, figures, tables, and quantitative results mentioned in the paper
- ALWAYS complete every sentence - never leave sentences incomplete
- Every sentence must end with proper punctuation (. ! ?)
- ABSOLUTELY FORBIDDEN: asterisks (*), bold (**), markdown (#), or ANY special symbols
- Use ONLY plain text words, letters, numbers, and standard punctuation: . , ! ? : ; - ( ) " '
- NEVER use *, **, #, [, ], {{, }}, |, ~, ^, _, `, or any other special formatting characters

Full paper context (for reference):
{full_paper_context[:50000]}

Section content:
{section.content}

Continue the summary now, adding the remaining {words_needed} words:"""
            
            # Calculate tokens for continuation
            estimated_tokens = int(words_needed * 1.4 * 1.2)
            max_tokens = min(estimated_tokens, self.config.max_tokens_per_section)
            
            try:
                continuation = self.client.generate_summary(
                    prompt=continuation_prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=self.config.temperature
                )
                
                # Combine and check again (recursive if still too short)
                combined = text + " " + continuation
                final_words = len(combined.split())
                
                if final_words < min_words:
                    # One more iteration if still too short
                    return self._ensure_word_count(
                        combined, target_words, section, 
                        full_paper_context, system_prompt
                    )
                
                return combined
            except Exception as e:
                # If continuation fails, return original (better than nothing)
                return text
        
        return text
    
    def should_summarize_section(self, section_name: str) -> bool:
        """
        Check if a section should be summarized.
        
        Args:
            section_name: Name of the section
            
        Returns:
            True if section should be summarized
        """
        # Skip references
        if section_name.lower() in ['references', 'bibliography', 'works cited']:
            return False
        
        # Check config
        if section_name in self.config.sections:
            return self.config.sections[section_name].enabled
        
        return True

