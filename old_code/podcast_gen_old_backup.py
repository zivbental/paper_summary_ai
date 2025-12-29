#!/usr/bin/env python3
"""
PDF Audio Review Generator

This script extracts text from a PDF file, generates a detailed comprehensive review using DeepInfra DeepSeek-V3.2-Exp,
and converts it to a long-form audio file using DeepInfra Kokoro-82M. All API calls use DeepInfra for cost efficiency.
"""

import os
import sys
import json
import argparse
import re
import copy
import numpy as np
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader
# Note: KPipeline import removed - we use KPipeline's chunking logic directly without loading the full model
# (KPipeline requires local model and espeak-ng, which we don't need for DeepInfra API usage)

# Load environment variables
load_dotenv()

# ============================================================================
# PROMPT LOADING
# ============================================================================

# Cache for loaded prompts
_loaded_prompts = None

def load_prompts(prompts_path: str = "prompts.json") -> dict:
    """
    Load prompts from JSON file. Caches the result for subsequent calls.
    
    Args:
        prompts_path: Path to the prompts JSON file
        
    Returns:
        Dictionary containing all prompts
        
    Raises:
        FileNotFoundError: If prompts file doesn't exist
        json.JSONDecodeError: If JSON file is invalid
    """
    global _loaded_prompts
    
    if _loaded_prompts is not None:
        return _loaded_prompts
    
    if not os.path.exists(prompts_path):
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")
    
    with open(prompts_path, 'r', encoding='utf-8') as f:
        _loaded_prompts = json.load(f)
    
    return _loaded_prompts

# ============================================================================
# CONFIGURATION - Set your PDF path and options here
# ============================================================================
PDF_PATH = r"C:\Users\zivbe\Downloads\elife-04577-v1.pdf"  # Put your PDF file path here, e.g., r"C:\path\to\paper.pdf" or "paper.pdf"
OUTPUT_FILE = "summary_audio.mp3"  # Output audio file name (detailed review)
VOICE = "af_heart"  # Voice for Kokoro-82M (options: af_heart, af_sky, af_nicole)
# ============================================================================


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text as a string
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        Exception: If PDF extraction fails
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        reader = PdfReader(pdf_path)
        text = ""
        
        # Extract text from all pages
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num} ---\n{page_text}\n"
            except Exception as e:
                print(f"Warning: Could not extract text from page {page_num}: {e}")
                continue
        
        if not text.strip():
            raise ValueError("No text could be extracted from the PDF. The file may be encrypted or contain only images.")
        
        return text
    except Exception as e:
        raise Exception(f"Failed to extract text from PDF: {e}")


def compress_pdf_text(text: str) -> str:
    """
    Compress PDF text by removing unnecessary formatting to reduce token count.
    
    Args:
        text: The extracted text from the PDF
        
    Returns:
        Compressed text with same content but fewer tokens
    """
    try:
        # Remove page markers
        text = re.sub(r'--- Page \d+ ---', '', text)
        
        # Remove excessive whitespace
        # Replace multiple newlines with single newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Remove leading/trailing whitespace from each line
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)
        
        # Remove more than 2 consecutive empty lines
        text = re.sub(r'\n\n\n+', '\n\n', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    except Exception as e:
        print(f"Warning: Text compression failed: {e}")
        return text  # Return original if compression fails


def parse_pdf_into_sections(text: str) -> dict:
    """
    Parse PDF text into sections: Introduction, Methods, Results, Discussion, Conclusion.
    
    Args:
        text: The extracted text from the PDF
        
    Returns:
        Dictionary with section names as keys and section text as values
    """
    sections = {
        "introduction": "",
        "methods": "",
        "results": "",
        "discussion": "",
        "conclusion": ""
    }
    
    try:
        # Define section header patterns (case-insensitive)
        section_patterns = {
            "introduction": r'(?:^|\n)\s*(?:Introduction|Background|Overview)\s*(?:\n|$)',
            "methods": r'(?:^|\n)\s*(?:Methods?|Methodology|Materials\s+and\s+Methods|Experimental\s+(?:Methods|Design|Procedures?))\s*(?:\n|$)',
            "results": r'(?:^|\n)\s*(?:Results?|Findings?|Data)\s*(?:\n|$)',
            "discussion": r'(?:^|\n)\s*(?:Discussion|Interpretation|Analysis)\s*(?:\n|$)',
            "conclusion": r'(?:^|\n)\s*(?:Conclusion|Conclusions|Summary|Final\s+Remarks)\s*(?:\n|$)'
        }
        
        # Find all section headers
        section_positions = []
        for section_name, pattern in section_patterns.items():
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            if matches:
                for match in matches:
                    section_positions.append((match.start(), section_name))
        
        # Sort by position
        section_positions.sort(key=lambda x: x[0])
        
        # Extract sections
        if section_positions:
            for i, (pos, section_name) in enumerate(section_positions):
                # Get text from this section to next section (or end)
                start_pos = pos
                if i + 1 < len(section_positions):
                    end_pos = section_positions[i + 1][0]
                else:
                    end_pos = len(text)
                
                section_text = text[start_pos:end_pos].strip()
                
                # Remove the header line
                section_text = re.sub(r'^.*?(?:Introduction|Methods?|Results?|Discussion|Conclusion|Background|Overview|Methodology|Findings?|Summary).*?\n', '', section_text, flags=re.IGNORECASE)
                
                if section_text:
                    sections[section_name] = section_text
        
        # If no sections found, return full text for all
        if not any(sections.values()):
            for key in sections:
                sections[key] = text
        
        return sections
        
    except Exception as e:
        print(f"Warning: Section parsing failed: {e}")
        # Fallback: return full text for all sections
        for key in sections:
            sections[key] = text
        return sections


def extract_paper_title(text: str, client: OpenAI, config: dict = None) -> str:
    """
    Extract the paper title from the PDF text using DeepInfra DeepSeek-V3.2-Exp.
    
    Args:
        text: The extracted text from the PDF
        client: DeepInfra OpenAI-compatible client instance
        config: Pipeline configuration dictionary (optional, uses defaults if None)
        
    Returns:
        Extracted paper title (sanitized for filename use)
    """
    try:
        # Load prompts from JSON
        prompts = load_prompts()
        title_config = prompts["title_extraction"]
        
        # Get settings from config or use defaults
        if config:
            model_cfg = config.get('models', {}).get('title_extraction', {})
            step_cfg = next((s for s in config.get('pipeline', {}).get('steps', []) if s.get('name') == 'extract_title'), {})
            step_settings = step_cfg.get('settings', {})
            text_sample_chars = step_settings.get('text_sample_chars', 5000)
            model_name = model_cfg.get('model', "deepseek-ai/DeepSeek-V3.2-Exp")
            temperature = model_cfg.get('temperature', 0.3)
            max_tokens = model_cfg.get('max_tokens', 200)
        else:
            text_sample_chars = 5000
            model_name = "deepseek-ai/DeepSeek-V3.2-Exp"
            temperature = 0.3
            max_tokens = 200
        
        # Use a small chunk of text (usually title is near the beginning)
        text_sample = text[:text_sample_chars]
        
        prompt = title_config["user_prompt"].format(text=text_sample)
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": title_config["system_message"]},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        title = response.choices[0].message.content.strip()
        
        # Remove quotes if present
        title = title.strip('"\'')
        
        # Sanitize for filename: remove invalid characters, limit length
        # Replace invalid filename characters with underscores
        title = re.sub(r'[<>:"/\\|?*]', '_', title)
        # Remove leading/trailing spaces and dots
        title = title.strip(' .')
        # Limit length to 200 characters (reasonable filename length)
        if len(title) > 200:
            title = title[:200]
        
        return title
        
    except Exception as e:
        # Fallback to PDF filename if extraction fails
        print(f"  Warning: Could not extract paper title: {e}")
        return None


def generate_abstract_intro(text: str, paper_title: str, client: OpenAI, progress_callback=None, config: dict = None) -> str:
    """
    Generate a brief abstract/introduction (~100 words) for the systematic review.
    
    Args:
        text: The extracted text from the PDF
        paper_title: The title of the paper
        client: DeepInfra OpenAI-compatible client instance
        progress_callback: Optional callback function(message: str) called with progress updates
        config: Pipeline configuration dictionary (optional, uses defaults if None)
        
    Returns:
        Generated abstract/introduction text (~100 words)
    """
    def emit_progress(message):
        if progress_callback:
            progress_callback(message)
        print(message)
    
    try:
        # Load prompts from JSON
        prompts = load_prompts()
        abstract_config = prompts["abstract_intro"]
        
        # Get settings from config or use defaults
        if config:
            model_cfg = config.get('models', {}).get('abstract_generation', {})
            step_cfg = next((s for s in config.get('pipeline', {}).get('steps', []) if s.get('name') == 'generate_abstract'), {})
            step_settings = step_cfg.get('settings', {})
            text_sample_chars = step_settings.get('text_sample_chars', 3000)
            model_name = model_cfg.get('model', "deepseek-ai/DeepSeek-V3.2-Exp")
            temperature = model_cfg.get('temperature', 0.4)
            max_tokens = model_cfg.get('max_tokens', 500)
        else:
            text_sample_chars = 3000
            model_name = "deepseek-ai/DeepSeek-V3.2-Exp"
            temperature = 0.4
            max_tokens = 500
        
        # Use first N characters (increased to get better overview for description)
        # If config specifies a higher number, use it, but use at least 5000 chars for better description
        actual_text_sample_chars = max(text_sample_chars, 5000)
        text_sample = text[:actual_text_sample_chars]
        
        prompt = abstract_config["user_prompt"].format(
            paper_title=paper_title,
            text_sample=text_sample
        )
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": abstract_config["system_message"]},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        abstract_intro = response.choices[0].message.content.strip()
        return abstract_intro
        
    except Exception as e:
        emit_progress(f"  Warning: Could not generate abstract intro: {e}")
        return f"Welcome to this systematic review of {paper_title}. This paper presents important research in the field."


def generate_detailed_review_by_sections(text: str, client: OpenAI, section_focus: dict = None, progress_callback=None, include_abstract: bool = False, paper_title: str = None, config: dict = None) -> str:
    """
    Generate a detailed review by splitting into sections and generating each separately.
    This approach ensures much longer output (60+ minutes of audio).
    Uses cost optimizations: DeepSeek-V3.2-Exp, section-specific input, compression, parallel processing.
    
    Args:
        text: The extracted text from the PDF
        client: DeepInfra OpenAI-compatible client instance
        section_focus: Optional dict mapping section keys ("introduction", "methods", "results", "discussion", "conclusion")
                       to target word counts. If None, uses default word counts.
        progress_callback: Optional callback function(message: str) called with progress updates
        
    Returns:
        Generated detailed review text
        
    Raises:
        Exception: If API call fails
    """
    try:
        # Helper function to emit progress updates
        def emit_progress(message):
            if progress_callback:
                progress_callback(message)
            print(message)
        
        # Get settings from config or use defaults
        if config:
            compress_step = next((s for s in config.get('pipeline', {}).get('steps', []) if s.get('name') == 'compress_text'), {})
            compress_settings = compress_step.get('settings', {})
            max_chars = compress_settings.get('max_chars', 200000)
            review_step = next((s for s in config.get('pipeline', {}).get('steps', []) if s.get('name') == 'generate_review'), {})
            review_settings = review_step.get('settings', {})
            section_limit = review_settings.get('section_limit_chars', 50000)
            word_counts = config.get('sections', {}).get('word_counts', {})
            include_abstract = config.get('sections', {}).get('include_abstract', False) if include_abstract is None else include_abstract
            model_cfg = config.get('models', {}).get('text_generation', {})
            model_name = model_cfg.get('model', "deepseek-ai/DeepSeek-V3.2-Exp")
            temperature = model_cfg.get('temperature', 0.4)
            max_tokens = model_cfg.get('max_tokens', 16384)
            parallel_cfg = config.get('parallelization', {})
            enable_parallel = parallel_cfg.get('enabled', True)
            max_workers_sections = parallel_cfg.get('max_workers_sections', 5)
            max_workers_subsections = parallel_cfg.get('max_workers_subsections', 10)
            compression_buffer = config.get('text_processing', {}).get('compression_buffer', 0.2)
        else:
            max_chars = 200000
            section_limit = 50000
            word_counts = {
                "introduction": 2100,
                "methods": 1800,
                "results": 3200,
                "discussion": 2100,
                "conclusion": 1200
            }
            include_abstract = False if include_abstract is None else include_abstract
            model_name = "deepseek-ai/DeepSeek-V3.2-Exp"
            temperature = 0.4
            max_tokens = 16384
            enable_parallel = True
            max_workers_sections = 5
            max_workers_subsections = 10
            compression_buffer = 0.2
        
        # Compress input text to reduce tokens
        compressed_text = compress_pdf_text(text)
        text_chunk = compressed_text[:max_chars]
        
        original_size = len(text)
        compressed_size = len(text_chunk)
        compression_ratio = (1 - compressed_size / original_size) * 100 if original_size > 0 else 0
        emit_progress(f"  Input compressed: {original_size} → {compressed_size} chars ({compression_ratio:.1f}% reduction)")
        
        # Parse PDF into sections
        emit_progress("  Parsing PDF into sections...")
        sections_text = parse_pdf_into_sections(text_chunk)
        
        # Show which sections were found
        found_sections = [name for name, content in sections_text.items() if content and content != text_chunk]
        if found_sections:
            emit_progress(f"  Found sections: {', '.join(found_sections)}")
        else:
            emit_progress("  Warning: Could not parse sections, using full text for all")
        
        emit_progress("Generating detailed review using section-based approach with cost optimizations (this may take 3-6 minutes)...")
        emit_progress("  Using DeepSeek-V3.2-Exp for all sections (cost-efficient)")
        
        # Always generate intro with paper title and description (required)
        review_intro = ""
        if paper_title:
            emit_progress("  Generating introduction with paper title and description...")
            # Use more text for better description (first 10000 chars should contain abstract/intro)
            intro_text_sample = text_chunk[:10000] if len(text_chunk) > 10000 else text_chunk
            review_intro = generate_abstract_intro(intro_text_sample, paper_title, client, progress_callback, config)
            review_intro += "\n\n"  # Add spacing before main content
        else:
            # Fallback if title extraction failed
            emit_progress("  Warning: Could not extract paper title, skipping intro generation")
            review_intro = "Welcome to this audio review of a scientific paper.\n\n"
        
        # Use provided section_focus or config defaults
        if section_focus is None:
            section_focus = word_counts.copy()
        else:
            # Merge with config defaults for any missing sections
            for key in word_counts:
                if key not in section_focus:
                    section_focus[key] = word_counts[key]
        
        # Load prompts from JSON
        prompts = load_prompts()
        review_config = prompts["review_generation"]
        system_prompt = review_config["system_prompt"]
        
        # Helper function to generate a single section
        def generate_subsection(subsection_name, subsection_prompt, subsection_text, section_name, target_word_count_subsection=None):
            """Generate a single subsection of a section."""
            prompt = subsection_prompt.format(text=subsection_text)
            
            # Emit progress for subsection
            emit_progress(f"      Generating subsection: {subsection_name}")
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            subsection_content = response.choices[0].message.content.strip()
            
            if not subsection_content:
                raise Exception(f"{section_name} - {subsection_name} subsection was empty")
            
            word_count = len(subsection_content.split())
            
            # Trim if significantly over target (more than 50% over) - only if target was provided
            if target_word_count_subsection is not None:
                max_allowed_words = int(target_word_count_subsection * 1.5)
                if word_count > max_allowed_words:
                    original_word_count = word_count
                    words_to_keep = subsection_content.split()[:max_allowed_words]
                    # Find last complete sentence to cut at a natural point
                    trimmed = ' '.join(words_to_keep)
                    # Try to end at sentence boundary
                    last_period = trimmed.rfind('.')
                    last_exclamation = trimmed.rfind('!')
                    last_question = trimmed.rfind('?')
                    last_sentence_end = max(last_period, last_exclamation, last_question)
                    if last_sentence_end > len(trimmed) * 0.8:  # Only if we're keeping most of it
                        subsection_content = trimmed[:last_sentence_end + 1]
                    else:
                        # If no good sentence boundary, just trim to max
                        subsection_content = ' '.join(words_to_keep)
                    word_count = len(subsection_content.split())
                    emit_progress(f"      Trimmed {subsection_name} from {original_word_count} to {word_count} words (target: {target_word_count_subsection})")
            
            # Check if truncated and continue if needed
            if response.choices[0].finish_reason == "length":
                emit_progress(f"      Warning: {subsection_name} was truncated, generating continuation...")
                continuation_prompt_template = review_config["continuation_prompt"]
                continuation_prompt = continuation_prompt_template.format(
                    subsection_name=subsection_name,
                    subsection_content_end=subsection_content[-2000:]
                )
                
                cont_response = client.chat.completions.create(
                    model="deepseek-ai/DeepSeek-V3.2-Exp",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": continuation_prompt}
                    ],
                    temperature=0.4,
                    max_tokens=16384
                )
                
                continuation = cont_response.choices[0].message.content.strip()
                subsection_content += "\n\n" + continuation
                word_count = len(subsection_content.split())
            
            return subsection_content, word_count
        
        def generate_section(section_name, section_config, section_text, target_word_count):
            """Generate a section by breaking it into subsections and generating them in parallel."""
            # Get subsection definitions for this section type
            subsection_configs = section_config.get("subsections", [])
            
            # Calculate target words per subsection (with configurable buffer, default 0% for accuracy)
            if subsection_configs:
                # For accuracy, we divide first then apply buffer (or subtract buffer for shorter targets)
                # For very low targets, we don't add buffer to avoid overshooting
                base_target = target_word_count / len(subsection_configs)
                if target_word_count < 1000:
                    # For shorter sections, apply no buffer or negative buffer to stay within target
                    target_per_subsection = int(base_target * (1 - compression_buffer * 0.5))
                else:
                    # For longer sections, small buffer is okay
                    target_per_subsection = int(base_target * (1 + compression_buffer * 0.3))
                emit_progress(f"    {section_name}: Target {target_word_count} words total (~{target_per_subsection} per subsection)")
            else:
                target_per_subsection = target_word_count
                emit_progress(f"    {section_name}: Target {target_word_count} words")
            
            # Update subsection prompts with dynamic word counts - use "approximately" for better accuracy
            if subsection_configs:
                updated_subsections = []
                for sub_config in subsection_configs:
                    # Extract the original prompt
                    original_prompt = sub_config["prompt"]
                    # Replace word count instructions with more accurate "approximately" language
                    # Pattern: "Write at least 600-800 words" or "Write at least 600 words"
                    # Calculate max words (allow 20% over target max)
                    max_words = int(target_per_subsection * 1.2)
                    
                    updated_prompt = re.sub(
                        r'Write at least \d+-\d+ words',
                        f'Write approximately {target_per_subsection} words (aim for {target_per_subsection}-{max_words} words, not exceeding {max_words} words)',
                        original_prompt
                    )
                    updated_prompt = re.sub(
                        r'Write at least \d+ words',
                        f'Write approximately {target_per_subsection} words (aim for {target_per_subsection}-{max_words} words, not exceeding {max_words} words)',
                        updated_prompt
                    )
                    
                    updated_subsections.append({
                        "name": sub_config["name"],
                        "prompt": updated_prompt
                    })
                subsection_configs = updated_subsections
            
            if not subsection_configs:
                # Fallback: generate as single chunk (for sections without subsection definitions)
                prompt = section_config["prompt"].format(text=section_text[:section_limit])
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                content = response.choices[0].message.content.strip()
                return content, len(content.split())
            
            # Each subsection gets the full section text (they focus on different aspects)
            section_text_limited = section_text[:section_limit]
            subsection_texts = [section_text_limited] * len(subsection_configs)
            
            # Generate all subsections in parallel (if enabled)
            subsection_results = {}
            if enable_parallel and review_settings.get('enable_parallel_subsections', True):
                max_workers = min(len(subsection_configs), max_workers_subsections)
            else:
                max_workers = 1
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for i, (subsection_config, sub_text) in enumerate(zip(subsection_configs, subsection_texts)):
                    future = executor.submit(
                        generate_subsection,
                        subsection_config["name"],
                        subsection_config["prompt"],
                        sub_text,
                        section_name,
                        target_per_subsection
                    )
                    futures[future] = (subsection_config, i)
                
                for future in as_completed(futures):
                    subsection_config, index = futures[future]
                    try:
                        content, word_count = future.result()
                        subsection_results[index] = (content, word_count, subsection_config["name"])
                    except Exception as e:
                        emit_progress(f"      Error generating {subsection_config['name']}: {e}")
                        subsection_results[index] = ("", 0, subsection_config["name"])
            
            # Combine subsections in order with smooth transitions
            combined_content = []
            total_words = 0
            for i in range(len(subsection_configs)):
                if i in subsection_results:
                    content, word_count, sub_name = subsection_results[i]
                    if content:
                        # Add transition if not first subsection
                        if i > 0:
                            # Add a smooth transition to connect subsections
                            prev_sub_name = subsection_configs[i-1]['name']
                            # Use a simple, natural transition
                            transition = f"Building on this understanding, we now turn to {subsection_configs[i]['name'].lower()}. "
                            combined_content.append(transition + content)
                        else:
                            combined_content.append(content)
                        total_words += word_count
            
            # Final check: if total is significantly over target, trim proportionally
            max_total_words = int(target_word_count * 1.3)  # Allow up to 30% over
            if total_words > max_total_words and len(combined_content) > 0:
                # Trim proportionally from each subsection
                trim_ratio = target_word_count / total_words
                trimmed_content = []
                new_total = 0
                for content_part in combined_content:
                    words = content_part.split()
                    target_words_for_part = int(len(words) * trim_ratio)
                    trimmed_words = words[:target_words_for_part]
                    # End at sentence boundary
                    trimmed_text = ' '.join(trimmed_words)
                    last_period = max(trimmed_text.rfind('.'), trimmed_text.rfind('!'), trimmed_text.rfind('?'))
                    if last_period > len(trimmed_text) * 0.7:
                        trimmed_text = trimmed_text[:last_period + 1]
                    trimmed_content.append(trimmed_text)
                    new_total += len(trimmed_text.split())
                
                emit_progress(f"    {section_name}: Trimmed from {total_words} to {new_total} words (target: {target_word_count})")
                return "\n\n".join(trimmed_content), new_total
            
            return "\n\n".join(combined_content), total_words
        
        # Get section configurations from prompts JSON
        base_section_configs = review_config["sections"]
        
        # Apply section_focus word counts to section configs
        section_configs = []
        for base_config in base_section_configs:
            section_key = base_config["key"]
            target_words = section_focus.get(section_key, word_counts.get(section_key, 2000))
            # Deep copy to avoid modifying base config
            config_copy = copy.deepcopy(base_config)
            config_copy["target_word_count"] = target_words
            section_configs.append(config_copy)
        
        review_parts = []
        section_results = {}
        
        # Generate all sections in parallel (each section generates its subsections in parallel internally)
        if enable_parallel and review_settings.get('enable_parallel_sections', True):
            max_workers = min(len(section_configs), max_workers_sections)
            emit_progress(f"  Generating {len(section_configs)} sections in parallel (with subsections also in parallel)...")
        else:
            max_workers = 1
            emit_progress(f"  Generating {len(section_configs)} sections sequentially...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for section_config in section_configs:
                # Get section-specific text
                section_text = sections_text.get(section_config["key"], text_chunk)
                section_text = section_text[:section_limit]  # Limit chars per section
                
                target_words = section_config.get("target_word_count", word_counts.get(section_config["key"], 2000))
                
                future = executor.submit(
                    generate_section,
                    section_config["name"],
                    section_config,
                    section_text,
                    target_words
                )
                futures[future] = section_config
            
            for future in as_completed(futures):
                section_config = futures[future]
                try:
                    content, word_count = future.result()
                    section_results[section_config["name"]] = (content, word_count)
                    num_subsections = len(section_config.get("subsections", []))
                    if num_subsections > 0:
                        emit_progress(f"    {section_config['name']}: {word_count} words generated ({num_subsections} subsections in parallel)")
                    else:
                        emit_progress(f"    {section_config['name']}: {word_count} words generated")
                except Exception as e:
                    emit_progress(f"    Error generating {section_config['name']}: {e}")
                    section_results[section_config["name"]] = ("", 0)
        
        # Get section transitions from prompts JSON
        section_transitions = review_config["transitions"]
        
        for section_config in section_configs:
            section_name = section_config["name"]
            if section_name in section_results:
                content, word_count = section_results[section_name]
                if content:
                    # Add natural section transition
                    transition = section_transitions.get(section_name, f"Now we move to the {section_name.lower()} section.")
                    review_parts.append(f"\n\n{transition}\n\n{content}")
        
        # Combine all sections with intro if provided
        if review_intro:
            full_review = review_intro + "\n".join(review_parts)
        else:
            full_review = "\n".join(review_parts)
        
        word_count = len(full_review.split())
        char_count = len(full_review)
        # Get words per minute from config or use default
        if config:
            words_per_minute = config.get('output', {}).get('words_per_minute_estimate', 150)
        else:
            words_per_minute = 150
        estimated_minutes = word_count / words_per_minute
        
        emit_progress(f"\n  Full review generated: {word_count} words, {char_count} characters")
        emit_progress(f"  Estimated audio length: ~{estimated_minutes:.1f} minutes")
        emit_progress(f"  Estimated cost: ~$0.03-0.06 (using DeepSeek-V3.2-Exp with optimizations)")
        
        return full_review
        
    except Exception as e:
        raise Exception(f"Failed to generate detailed review with DeepInfra API: {e}")


def configure_pydub_ffmpeg():
    """Configure pydub to use ffmpeg from a specific path if available."""
    try:
        from pydub import AudioSegment
        # Try common ffmpeg installation paths
        ffmpeg_paths = [
            r"C:\Program Files (x86)\ffmpeg-2025-12-04-git-d6458f6a8b-full_build\ffmpeg-2025-12-04-git-d6458f6a8b-full_build\bin\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        ]
        
        for ffmpeg_path in ffmpeg_paths:
            if os.path.exists(ffmpeg_path):
                AudioSegment.converter = ffmpeg_path
                AudioSegment.ffmpeg = ffmpeg_path
                ffprobe_path = ffmpeg_path.replace("ffmpeg.exe", "ffprobe.exe")
                if os.path.exists(ffprobe_path):
                    AudioSegment.ffprobe = ffprobe_path
                print(f"  ✓ Configured pydub to use ffmpeg: {ffmpeg_path}")
                return True
        print("  ⚠ ffmpeg not found in common paths, pydub may not work correctly")
        return False
    except Exception as e:
        print(f"  ⚠ Error configuring ffmpeg: {e}")
        return False


def text_to_speech(text: str, output_path: str, client: OpenAI = None, voice: str = "af_heart", config: dict = None) -> None:
    """
    Convert text to speech using DeepInfra Kokoro-82M via OpenAI-compatible API and save as MP3/WAV file.
    
    Args:
        text: The text to convert to speech
        output_path: Path where the audio file will be saved
        client: OpenAI-compatible client instance (will create DeepInfra client if None)
        voice: Voice to use (default: "af_heart" for Kokoro-82M, options: af_heart, af_sky, af_nicole)
        config: Pipeline configuration dictionary (optional, uses defaults if None)
        
    Raises:
        Exception: If TTS conversion fails
    """
    try:
        deepinfra_token = os.getenv("DEEPINFRA_API_KEY")
        if not deepinfra_token:
            raise Exception("DEEPINFRA_API_KEY not found in environment variables. Get your key from: https://deepinfra.com")
        
        # Create OpenAI-compatible client for DeepInfra if not provided
        if client is None:
            client = OpenAI(
                base_url="https://api.deepinfra.com/v1/openai",
                api_key=deepinfra_token
            )
        
        print(f"Converting text to speech using DeepInfra Kokoro-82M (much cheaper than OpenAI TTS)...")
        
        # Always generate chunks as WAV (doesn't require ffmpeg to read)
        # We'll convert to MP3 at the end if needed
        chunk_format = "wav"
        
        # Get settings from config or use defaults
        if config:
            tts_cfg = config.get('models', {}).get('text_to_speech', {})
            tts_model = tts_cfg.get('model', "hexgrad/Kokoro-82M")
            default_voice_cfg = tts_cfg.get('default_voice', "af_heart")
            if not voice or voice == "af_heart":  # Use config default if voice not provided or is default
                voice = voice or default_voice_cfg
            
            tts_step = next((s for s in config.get('pipeline', {}).get('steps', []) if s.get('name') == 'text_to_speech'), {})
            tts_settings = tts_step.get('settings', {})
            max_chunk_length = tts_settings.get('chunk_size_chars', 400)
            min_chunk_file_size = tts_settings.get('min_chunk_file_size', 1000)
            
            output_cfg = config.get('output', {})
            default_format = output_cfg.get('format', 'mp3')
            
            parallel_cfg = config.get('parallelization', {})
            max_workers_tts = parallel_cfg.get('max_workers_tts_chunks', 10)
            enable_parallel_tts = parallel_cfg.get('enabled', True)
            
            text_processing = config.get('text_processing', {})
            chars_per_second = text_processing.get('audio_chars_per_second', 12.5)
        else:
            tts_model = "hexgrad/Kokoro-82M"
            max_chunk_length = 400
            min_chunk_file_size = 1000
            default_format = "mp3"
            max_workers_tts = 10
            enable_parallel_tts = True
            chars_per_second = 12.5
        
        # Determine final output format from file extension or config
        if output_path.endswith('.mp3'):
            final_format = "mp3"
        elif output_path.endswith('.wav'):
            final_format = "wav"
        else:
            final_format = default_format
        
        # Split text into chunks using KPipeline's chunking approach (designed specifically for Kokoro-82M)
        # We use KPipeline's chunking logic directly without loading the full model (since we use DeepInfra API)
        # KPipeline's approach: sentence-based chunking with configurable char limit to stay under 30-second audio limit
        print("  Chunking text using KPipeline-style chunking for Kokoro-82M...")
        
        text_chunks = []
        
        # Use KPipeline's recommended chunking approach:
        # - Sentence boundary pattern: split at sentence endings
        # - Max chunk length: configurable (default 400 chars for Kokoro-82M API)
        # - This matches KPipeline's internal chunking logic without requiring local model/espeak-ng
        split_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(split_pattern, text)
        current_chunk = ""
        
        for sentence in sentences:
            # If adding this sentence would exceed limit, save current chunk and start new one
            if len(current_chunk) + len(sentence) + 1 > max_chunk_length and current_chunk:
                text_chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        if current_chunk.strip():
            text_chunks.append(current_chunk.strip())
        
        if not text_chunks:
            # Final fallback: character-based splitting
            text_chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
        
        avg_chunk_size = sum(len(c) for c in text_chunks) / len(text_chunks) if text_chunks else 0
        print(f"  Split text into {len(text_chunks)} chunks (avg ~{avg_chunk_size:.0f} chars per chunk)")
        print(f"  Chunk sizes: first={len(text_chunks[0]) if text_chunks else 0}, last={len(text_chunks[-1]) if text_chunks else 0}, min={min(len(c) for c in text_chunks) if text_chunks else 0}, max={max(len(c) for c in text_chunks) if text_chunks else 0}")
        
        audio_files = []
        
        # Helper function to generate a single audio chunk
        def generate_audio_chunk(chunk_index, chunk_text):
            """Generate audio for a single chunk."""
            # Save chunk files in the same directory as output file
            output_dir = os.path.dirname(output_path) or "."
            output_basename = os.path.basename(output_path)
            chunk_file = os.path.join(output_dir, f"{output_basename}.chunk{chunk_index}.{chunk_format}")
            try:
                with client.audio.speech.with_streaming_response.create(
                    model=tts_model,
                    voice=voice,
                    input=chunk_text,
                    response_format=chunk_format,  # Always use WAV for chunks
                ) as response:
                    response.stream_to_file(chunk_file)
                
                # Verify the chunk was generated correctly
                if os.path.exists(chunk_file):
                    # Check file size
                    file_size = os.path.getsize(chunk_file)
                    if file_size < min_chunk_file_size:
                        return None, f"Chunk {chunk_index+1} file is too small ({file_size} bytes), likely corrupted"
                    
                    # Validate WAV file header
                    try:
                        with open(chunk_file, 'rb') as f:
                            header = f.read(12)
                            if len(header) < 12 or header[:4] != b'RIFF' or header[8:12] != b'WAVE':
                                return None, f"Chunk {chunk_index+1} is not a valid WAV file (missing RIFF/WAVE header)"
                    except Exception as header_error:
                        return None, f"Chunk {chunk_index+1} header validation failed: {header_error}"
                    
                    try:
                        # Try to load and check duration using pydub
                        from pydub import AudioSegment
                        configure_pydub_ffmpeg()  # Ensure ffmpeg is configured
                        chunk_audio = AudioSegment.from_wav(chunk_file)
                        duration_seconds = len(chunk_audio) / 1000.0
                        
                        # Estimate expected duration using configurable chars per second
                        expected_duration = len(chunk_text) / chars_per_second
                        
                        # Kokoro-82M has a 30-second audio limit per generation
                        # Warn if duration seems truncated, but don't fail - allow processing to continue
                        if duration_seconds >= 29.5 and expected_duration > 35:
                            print(f"    ⚠ Warning: Chunk {chunk_index+1} may have hit 30s limit: {duration_seconds:.1f}s (capped) vs ~{expected_duration:.1f}s expected for {len(chunk_text)} chars")
                        
                        if duration_seconds < expected_duration * 0.3:
                            print(f"    ⚠ Warning: Chunk {chunk_index+1} is shorter than expected: {duration_seconds:.1f}s actual vs ~{expected_duration:.1f}s expected for {len(chunk_text)} chars. Continuing anyway.")
                        
                        return chunk_file, None
                    except Exception as verify_error:
                        # If we can't verify with pydub, still return the file if header is valid
                        print(f"    ⚠ Could not verify chunk {chunk_index+1} duration with pydub: {verify_error}, but file header is valid, continuing...")
                        return chunk_file, None
                else:
                    return None, f"Chunk file was not created: {chunk_file}"
            except Exception as e:
                # Clean up any partial files
                if os.path.exists(chunk_file):
                    os.remove(chunk_file)
                return None, f"Failed to generate audio for chunk {chunk_index+1}: {e}"
        
        # Generate all audio chunks in parallel (if enabled)
        if enable_parallel_tts:
            max_workers = min(len(text_chunks), max_workers_tts)
            print(f"  Processing {len(text_chunks)} chunks in parallel (max {max_workers} workers)...")
        else:
            max_workers = 1
            print(f"  Processing {len(text_chunks)} chunks sequentially...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for i, chunk in enumerate(text_chunks):
                future = executor.submit(generate_audio_chunk, i, chunk)
                futures[future] = i
            
            for future in as_completed(futures):
                chunk_index = futures[future]
                try:
                    chunk_file, error = future.result()
                    if error:
                        # Log error but continue processing - don't fail on individual chunks
                        print(f"    ⚠ Warning: Chunk {chunk_index+1} had an issue: {error}")
                        print(f"    Continuing with other chunks...")
                        continue
                    
                    # Verify chunk file was created and has reasonable size
                    if chunk_file and os.path.exists(chunk_file):
                        file_size = os.path.getsize(chunk_file)
                        if file_size < min_chunk_file_size:
                            print(f"    ⚠ Warning: Chunk {chunk_index+1} file is very small ({file_size} bytes), but continuing anyway")
                        audio_files.append(chunk_file)
                        print(f"    Chunk {chunk_index+1}/{len(text_chunks)} completed ({file_size/1024:.1f}KB)")
                    else:
                        print(f"    ⚠ Warning: Chunk file was not created for chunk {chunk_index+1}, skipping...")
                        continue
                except Exception as e:
                    # Log error but continue processing - don't fail on individual chunks
                    print(f"    ⚠ Warning: Error processing chunk {chunk_index+1}: {e}")
                    print(f"    Continuing with other chunks...")
                    continue
        
        # Verify we have all chunks
        if len(audio_files) != len(text_chunks):
            print(f"  ⚠ Warning: Expected {len(text_chunks)} chunks but only {len(audio_files)} were generated!")
            # Extract chunk indices from filenames
            chunk_indices = []
            for f in audio_files:
                try:
                    basename = os.path.basename(f)
                    chunk_part = basename.split('.chunk')[1]
                    chunk_num = int(chunk_part.split('.')[0])
                    chunk_indices.append(chunk_num)
                except:
                    pass
            missing = set(range(len(text_chunks))) - set(chunk_indices)
            if missing:
                print(f"  Missing chunk indices: {sorted(missing)}")
        
        # Sort audio files by chunk index to ensure correct order for merging
        def get_chunk_index(filepath):
            """Extract chunk index from filename like 'output/file.mp3.chunk5.wav'"""
            basename = os.path.basename(filepath)
            try:
                # Extract number between '.chunk' and next '.'
                chunk_part = basename.split('.chunk')[1]
                chunk_num = chunk_part.split('.')[0]
                return int(chunk_num)
            except (IndexError, ValueError):
                return 0  # Fallback to 0 if parsing fails
        
        # Check if we have any audio files at all
        if len(audio_files) == 0:
            raise Exception("No audio chunks were successfully generated. Cannot create output file.")
        
        audio_files.sort(key=get_chunk_index)
        print(f"  Merging {len(audio_files)} chunks in order: {[get_chunk_index(f) for f in audio_files[:5]]}..." if len(audio_files) > 5 else f"  Merging {len(audio_files)} chunks in order: {[get_chunk_index(f) for f in audio_files]}")
        
        # Merge audio chunks if multiple chunks were generated using NumPy concatenation (standard KPipeline approach)
        if len(audio_files) > 1:
            print("Merging audio chunks using NumPy concatenation...")
            try:
                # Load all audio chunks as NumPy arrays
                print(f"  Loading {len(audio_files)} audio chunks as NumPy arrays...")
                audio_arrays = []
                sample_rate = None
                total_duration = 0
                chunk_durations = []
                
                for i, chunk_file in enumerate(audio_files):
                    try:
                        if not os.path.exists(chunk_file):
                            print(f"    ⚠ Warning: Chunk {i+1} file not found: {os.path.basename(chunk_file)}, skipping...")
                            continue
                        
                        # Check file size first
                        file_size = os.path.getsize(chunk_file)
                        if file_size < min_chunk_file_size:
                            print(f"    ⚠ Warning: Chunk {i+1} file is very small ({file_size} bytes): {os.path.basename(chunk_file)}, skipping...")
                            continue
                        
                        # Validate WAV file header before loading
                        try:
                            with open(chunk_file, 'rb') as f:
                                header = f.read(12)
                                if len(header) < 12 or header[:4] != b'RIFF' or header[8:12] != b'WAVE':
                                    print(f"    ⚠ Warning: Chunk {i+1} is not a valid WAV file (missing RIFF/WAVE header): {os.path.basename(chunk_file)}, skipping...")
                                    continue
                        except Exception as header_error:
                            print(f"    ⚠ Warning: Could not validate chunk {i+1} header: {header_error}, skipping...")
                            continue
                        
                        # Load audio as NumPy array using soundfile
                        audio_data, sr = sf.read(chunk_file)
                        
                        # Verify sample rate consistency (typically 24000 Hz for Kokoro-82M)
                        if sample_rate is None:
                            sample_rate = sr
                        elif sample_rate != sr:
                            print(f"    ⚠ Warning: Chunk {i+1} has sample rate {sr} Hz (expected {sample_rate} Hz), skipping...")
                            continue
                        
                        # Calculate chunk duration
                        chunk_duration_sec = len(audio_data) / sample_rate
                        chunk_durations.append(chunk_duration_sec)
                        total_duration += chunk_duration_sec
                        
                        audio_arrays.append(audio_data)
                        
                        if (i + 1) % 5 == 0 or i == len(audio_files) - 1:
                            print(f"    Loaded {len(audio_arrays)}/{len(audio_files)} chunks (total so far: ~{total_duration/60:.1f} minutes)")
                        elif len(audio_arrays) <= 3:  # Show first 3 successfully loaded chunks for debugging
                            print(f"    Chunk {i+1}: {chunk_duration_sec:.1f}s (file: {os.path.basename(chunk_file)}, size: {file_size/1024:.1f}KB)")
                    except Exception as load_error:
                        print(f"    ⚠ Warning: Error loading chunk {i+1} ({os.path.basename(chunk_file)}): {load_error}, skipping...")
                        continue
                
                # Debug: Show chunk duration statistics
                if chunk_durations:
                    avg_duration = sum(chunk_durations) / len(chunk_durations)
                    min_duration = min(chunk_durations)
                    max_duration = max(chunk_durations)
                    print(f"  Chunk duration stats: min={min_duration:.1f}s, max={max_duration:.1f}s, avg={avg_duration:.1f}s per chunk")
                    if avg_duration < 10:  # If average is less than 10 seconds, something is wrong
                        print(f"  ⚠ Warning: Average chunk duration is very short ({avg_duration:.1f}s). Expected ~15-20s per chunk.")
                        print(f"  First few chunk durations: {chunk_durations[:5]}")
                        print(f"  Last few chunk durations: {chunk_durations[-5:]}")
                
                # Check if we have any valid audio arrays to concatenate
                if len(audio_arrays) == 0:
                    raise Exception("No valid audio chunks could be loaded. All chunks were corrupted or invalid.")
                
                if len(audio_arrays) < len(audio_files):
                    print(f"  ⚠ Warning: Only {len(audio_arrays)} out of {len(audio_files)} chunks were valid. Proceeding with available chunks.")
                
                # Fuse audio chunks using NumPy concatenation (standard KPipeline approach)
                print(f"  Concatenating {len(audio_arrays)} audio arrays using NumPy...")
                combined_audio = np.concatenate(audio_arrays)
                
                combined_duration_sec = len(combined_audio) / sample_rate
                print(f"  ✓ All chunks loaded. Sum of individual chunks: ~{total_duration/60:.1f} minutes ({total_duration:.1f}s)")
                print(f"  ✓ Combined audio duration: ~{combined_duration_sec/60:.1f} minutes ({combined_duration_sec:.1f}s)")
                
                # Verify the combined duration matches sum of chunks
                if abs(combined_duration_sec - total_duration) > 1.0:  # Allow 1 second tolerance
                    print(f"  ⚠ Warning: Combined duration ({combined_duration_sec:.1f}s) doesn't match sum of chunks ({total_duration:.1f}s). Difference: {abs(combined_duration_sec - total_duration):.1f}s")
                
                # Save final audio file
                print(f"  Final audio length: ~{combined_duration_sec/60:.1f} minutes ({combined_duration_sec:.1f} seconds)")
                
                if final_format == "mp3":
                    # For MP3, save as WAV first, then convert using pydub
                    try:
                        from pydub import AudioSegment
                        configure_pydub_ffmpeg()
                        
                        # Save as temporary WAV file
                        temp_wav = output_path.replace('.mp3', '.temp.wav')
                        sf.write(temp_wav, combined_audio, sample_rate)
                        
                        # Convert to MP3 using pydub
                        print(f"  Exporting as MP3 to {output_path}...")
                        audio_segment = AudioSegment.from_wav(temp_wav)
                        audio_segment.export(output_path, format="mp3")
                        
                        # Clean up temp file
                        if os.path.exists(temp_wav):
                            os.remove(temp_wav)
                        
                        print(f"  ✓ Audio chunks merged successfully: {output_path} (~{combined_duration_sec/60:.1f} minutes)")
                    except Exception as mp3_error:
                        print(f"  Warning: Could not export as MP3 ({mp3_error})")
                        print("  Note: Converting to MP3 requires ffmpeg. Install ffmpeg: https://ffmpeg.org/download.html")
                        print("  Falling back to WAV format...")
                        # Fallback: save as WAV instead
                        wav_path = output_path.replace('.mp3', '.wav')
                        sf.write(wav_path, combined_audio, sample_rate)
                        print(f"  ✓ Audio saved as WAV: {wav_path} (~{combined_duration_sec/60:.1f} minutes)")
                        output_path = wav_path  # Update output_path for cleanup
                else:
                    # Save as WAV directly using soundfile
                    print(f"  Exporting as WAV to {output_path}...")
                    sf.write(output_path, combined_audio, sample_rate)
                    print(f"  ✓ Audio chunks merged successfully: {output_path} (~{combined_duration_sec/60:.1f} minutes)")
            except Exception as e:
                raise Exception(f"Failed to merge audio chunks with NumPy concatenation: {e}")
        else:
            # Single chunk - convert to final format if needed
            if final_format == "mp3" and chunk_format == "wav":
                try:
                    from pydub import AudioSegment
                    # Configure ffmpeg path if available
                    configure_pydub_ffmpeg()
                    
                    # Load with soundfile, convert to MP3 with pydub
                    audio_data, sample_rate = sf.read(audio_files[0])
                    temp_wav = output_path.replace('.mp3', '.temp.wav')
                    sf.write(temp_wav, audio_data, sample_rate)
                    
                    audio = AudioSegment.from_wav(temp_wav)
                    audio.export(output_path, format="mp3")
                    
                    # Clean up temp file
                    if os.path.exists(temp_wav):
                        os.remove(temp_wav)
                except Exception as e:
                    print(f"  Warning: Could not convert to MP3 ({e}), saving as WAV")
                    import shutil
                    wav_path = output_path.replace('.mp3', '.wav')
                    shutil.move(audio_files[0], wav_path)
                    print(f"  Audio saved as: {wav_path}")
            else:
                # Same format, just rename/move it
                import shutil
                shutil.move(audio_files[0], output_path)
        
        # Clean up chunk files
        for chunk_file in audio_files:
            if os.path.exists(chunk_file):
                try:
                    os.remove(chunk_file)
                except:
                    pass  # Ignore cleanup errors
        
        print(f"Audio file saved to: {output_path}")
        
    except Exception as e:
        raise Exception(f"Failed to convert text to speech: {e}")


# ============================================================================
# PIPELINE EXECUTOR
# ============================================================================

class PipelineExecutor:
    """
    Pipeline executor that orchestrates the PDF to audio review generation pipeline
    using configuration-driven approach.
    """
    
    def __init__(self, config_path: str = "pipeline_config.yaml"):
        """
        Initialize pipeline executor with configuration.
        
        Args:
            config_path: Path to the YAML configuration file
        """
        from config_loader import load_config, ConfigError
        
        try:
            self.config = load_config(config_path)
        except Exception as e:
            raise ConfigError(f"Failed to load configuration: {e}")
        
        # Initialize OpenAI client
        deepinfra_key = os.getenv("DEEPINFRA_API_KEY")
        if not deepinfra_key:
            raise Exception("DEEPINFRA_API_KEY not found in environment variables. Get your key from: https://deepinfra.com")
        
        api_cfg = self.config.get('api', {})
        self.client = OpenAI(
            api_key=deepinfra_key,
            base_url=api_cfg.get('base_url', "https://api.deepinfra.com/v1/openai")
        )
        
        # Progress callback storage
        self.progress_callback = None
    
    def set_progress_callback(self, callback):
        """Set optional progress callback function."""
        self.progress_callback = callback
    
    def _is_step_enabled(self, step_name: str) -> bool:
        """Check if a pipeline step is enabled."""
        from config_loader import is_step_enabled
        return is_step_enabled(self.config, step_name)
    
    def run(self, pdf_path: str, output_path: str = None, voice: str = None, section_focus: dict = None):
        """
        Run the complete pipeline.
        
        Args:
            pdf_path: Path to the PDF file to process
            output_path: Optional output file path (if None, auto-generated)
            voice: Optional voice override (if None, uses config default)
            section_focus: Optional section word counts override
            
        Returns:
            Path to generated audio file
        """
        # Step 1: Extract PDF text
        if not self._is_step_enabled('extract_pdf'):
            raise Exception("extract_pdf step is required but disabled in configuration")
        
        if self.progress_callback:
            self.progress_callback(f"Extracting text from PDF: {pdf_path}")
        print(f"Extracting text from PDF: {pdf_path}")
        paper_text = extract_text_from_pdf(pdf_path)
        if self.progress_callback:
            self.progress_callback(f"Extracted {len(paper_text)} characters from PDF")
        print(f"Extracted {len(paper_text)} characters from PDF")
        
        # Step 2: Compress text (if enabled)
        if self._is_step_enabled('compress_text'):
            original_size = len(paper_text)
            paper_text = compress_pdf_text(paper_text)
            compressed_size = len(paper_text)
            if original_size > 0:
                reduction = (1 - compressed_size / original_size) * 100
                msg = f"Compressed text: {original_size} → {compressed_size} characters ({reduction:.1f}% reduction)"
                if self.progress_callback:
                    self.progress_callback(msg)
                print(msg)
        
        # Step 3: Extract title (if enabled) for use in filename and review
        paper_title = None
        if self._is_step_enabled('extract_title'):
            if self.progress_callback:
                self.progress_callback("Extracting paper title...")
            print("Extracting paper title...")
            paper_title = extract_paper_title(paper_text, self.client, self.config)
            if paper_title:
                if self.progress_callback:
                    self.progress_callback(f"  Paper title: {paper_title}")
                print(f"  Paper title: {paper_title}")
        
        # Step 4: Determine output filename
        output_cfg = self.config.get('output', {})
        output_dir = output_cfg.get('directory', 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        if output_path:
            output_filename = os.path.basename(output_path)
            output_file = os.path.join(output_dir, output_filename)
        elif output_cfg.get('auto_name_from_title', True) and paper_title:
            # Use extracted title for filename
            output_format = output_cfg.get('format', 'mp3')
            output_file = os.path.join(output_dir, f"{paper_title}.{output_format}")
            if self.progress_callback:
                self.progress_callback(f"  Output file: {output_file}")
            print(f"  Output file: {output_file}")
        else:
            # Fallback to PDF basename or default name
            if paper_title is None:
                pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
                output_format = output_cfg.get('format', 'mp3')
                output_file = os.path.join(output_dir, f"{pdf_basename}.{output_format}")
                print(f"  Using PDF filename: {output_file}")
            else:
                output_file = os.path.join(output_dir, output_cfg.get('fallback_name', 'summary_audio.mp3'))
        
        # Step 5: Generate review
        if not self._is_step_enabled('generate_review'):
            raise Exception("generate_review step is required but disabled in configuration")
        
        sections_cfg = self.config.get('sections', {})
        include_abstract = sections_cfg.get('include_abstract', False)
        
        review = generate_detailed_review_by_sections(
            paper_text,
            self.client,
            section_focus=section_focus,
            progress_callback=self.progress_callback,
            include_abstract=include_abstract,
            paper_title=paper_title,
            config=self.config
        )
        
        # Display review preview
        word_count = len(review.split())
        words_per_minute = output_cfg.get('words_per_minute_estimate', 150)
        estimated_minutes = word_count / words_per_minute
        
        print("\n" + "=" * 60)
        print("GENERATED DETAILED REVIEW:")
        print("=" * 60)
        print(review[:1000] + "..." if len(review) > 1000 else review)
        print("=" * 60)
        print(f"Full review length: {len(review)} characters ({word_count} words)")
        print(f"Estimated audio length: ~{estimated_minutes:.1f} minutes")
        print("=" * 60 + "\n")
        
        # Step 6: Text to speech
        if not self._is_step_enabled('text_to_speech'):
            raise Exception("text_to_speech step is required but disabled in configuration")
        
        # Get voice from parameter, config, or default
        if not voice:
            tts_cfg = self.config.get('models', {}).get('text_to_speech', {})
            voice = tts_cfg.get('default_voice', 'af_heart')
        
        text_to_speech(review, output_file, self.client, voice, self.config)
        
        if self.progress_callback:
            self.progress_callback(f"✓ Success! Audio review saved to: {output_file}")
        print(f"\n✓ Success! Audio review saved to: {output_file}")
        
        return output_file


def main():
    """Main function to orchestrate the PDF to audio conversion."""
    parser = argparse.ArgumentParser(
        description="Generate detailed audio reviews from PDF files using DeepInfra (DeepSeek-V3.2-Exp for text, Kokoro-82M for TTS)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python podcast_gen.py paper.pdf
  python podcast_gen.py paper.pdf --output my_summary.mp3
  python podcast_gen.py paper.pdf --voice af_heart
        """
    )
    
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=None,
        help="Path to the PDF file to process (optional if set in PDF_PATH variable)"
    )
    
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output audio file path (default: summary_audio.mp3 or OUTPUT_FILE variable)"
    )
    
    parser.add_argument(
        "--voice", "-v",
        default=None,
        help="TTS voice to use for Kokoro-82M (default: af_heart or VOICE variable). Example: af_heart"
    )
    
    parser.add_argument(
        "--api-key",
        help="DeepInfra API key (overrides .env file)"
    )
    
    parser.add_argument(
        "--config", "-c",
        default="pipeline_config.yaml",
        help="Path to pipeline configuration file (default: pipeline_config.yaml)"
    )
    
    args = parser.parse_args()
    
    # Use command-line argument if provided, otherwise use configuration variable
    pdf_path = args.pdf_path or PDF_PATH
    voice = args.voice or VOICE
    
    # Check if PDF path is provided
    if not pdf_path:
        parser.print_help()
        print("\nError: PDF file path is required")
        print("Please set PDF_PATH in the script or provide it as a command-line argument")
        sys.exit(1)
    
    # Set API key if provided
    if args.api_key:
        os.environ["DEEPINFRA_API_KEY"] = args.api_key
    
    # Check for API key
    deepinfra_key = os.getenv("DEEPINFRA_API_KEY")
    if not deepinfra_key:
        print("Error: DeepInfra API key not found.")
        print("Please set DEEPINFRA_API_KEY in your .env file or use --api-key option")
        print("Get your API key from: https://deepinfra.com")
        sys.exit(1)
    
    try:
        # Initialize pipeline executor with configuration
        executor = PipelineExecutor(args.config)
        
        # Run the pipeline
        output_file = executor.run(
            pdf_path=pdf_path,
            output_path=args.output,
            voice=voice,
            section_focus=None  # Can be extended to accept from command line if needed
        )
        
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
