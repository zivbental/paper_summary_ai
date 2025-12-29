#!/usr/bin/env python3
"""
Recursive Summarization Engine

Recursively generates audio script segments for document nodes with strict word count tracking.
"""

import json
import os
from typing import Optional, Callable, Dict, Any
from openai import OpenAI
from document_structure import DocumentNode, NodeType
from word_tracker import WordCountTracker
from math_converter import convert_math_to_speech, process_latex_math


def generate_audio_segment(
    node: DocumentNode,
    hierarchy: 'DocumentStructure',
    config: dict,
    word_tracker: WordCountTracker,
    client: OpenAI,
    prompts: dict,
    progress_callback: Optional[Callable[[str], None]] = None
) -> str:
    """
    Recursively generate audio script segment for a document node.
    
    Args:
        node: Document node to process
        hierarchy: Full document structure
        config: Processing configuration
        word_tracker: Word count tracker
        client: OpenAI client for API calls
        prompts: Loaded prompts dictionary
        progress_callback: Optional callback for progress updates
        
    Returns:
        Generated audio script text for this node and its children
    """
    emit_progress = progress_callback or (lambda msg: None)
    
    # Get word budget for this node
    word_budget = word_tracker.get_node_allocation(node)
    if word_budget <= 0:
        emit_progress(f"Skipping {node.title} (no word allocation)")
        return ""
    
    # Check if we have enough remaining words
    remaining = word_tracker.get_remaining_words()
    if remaining <= 0:
        emit_progress(f"Skipping {node.title} (no remaining word budget)")
        return ""
    
    # Adjust budget if it exceeds remaining
    word_budget = min(word_budget, remaining)
    
    # Generate content for this node based on type
    node_content = ""
    
    if node.node_type == NodeType.H1:
        node_content = generate_h1_segment(node, word_budget, config, client, prompts, hierarchy, emit_progress)
    elif node.node_type == NodeType.H2:
        node_content = generate_h2_segment(node, word_budget, config, client, prompts, hierarchy, emit_progress)
    elif node.node_type == NodeType.H3:
        node_content = generate_h3_segment(node, word_budget, config, client, prompts, hierarchy, emit_progress)
    else:
        # BODY or other types - generate simple summary
        node_content = generate_body_segment(node, word_budget, config, client, prompts, emit_progress)
    
    # Apply math-to-speech conversion
    if config.get('math_conversion', {}).get('enabled', True):
        node_content = process_latex_math(node_content)
        node_content = convert_math_to_speech(node_content, config)
    
    # Record word consumption
    actual_words = len(node_content.split())
    word_tracker.consume_words(actual_words)
    emit_progress(f"Generated {node.title}: {actual_words} words (budget: {word_budget})")
    
    # Recursively process children
    child_segments = []
    if node.children and word_tracker.get_remaining_words() > 0:
        for child in node.children:
            child_budget = word_tracker.get_node_allocation(child)
            if child_budget > 0 and word_tracker.get_remaining_words() > 0:
                child_segment = generate_audio_segment(
                    child, hierarchy, config, word_tracker, client, prompts, progress_callback
                )
                if child_segment:
                    child_segments.append(child_segment)
    
    # Combine node content with child segments
    all_segments = [node_content] + child_segments
    combined = "\n\n".join(filter(None, all_segments))
    
    return combined


def generate_h1_segment(
    node: DocumentNode,
    word_budget: int,
    config: dict,
    client: OpenAI,
    prompts: dict,
    hierarchy: 'DocumentStructure',
    emit_progress: Callable[[str], None]
) -> str:
    """Generate audio segment for H1 (section) node."""
    # Get H1 prompt
    h1_prompts = prompts.get('hierarchical', {}).get('h1_section', {})
    system_prompt = h1_prompts.get('system_message', "You are an expert science communicator.")
    user_prompt_template = h1_prompts.get('prompt', "Generate an audio review of the following section.")
    
    # Format prompt with node content and word budget
    word_min = int(word_budget * 0.9)
    word_max = int(word_budget * 1.1)
    
    user_prompt = user_prompt_template.format(
        section_title=node.title,
        section_content=node.content[:4000],  # Limit input to avoid token limits
        target_words=word_budget,
        target_words_min=word_min,
        target_words_max=word_max,
        paper_title=hierarchy.title
    )
    
    # Generate content
    content = call_openai(client, system_prompt, user_prompt, config, emit_progress)
    
    # Add verbal signposting if configured
    if config.get('processing', {}).get('verbal_signposting', True):
        signpost = f"Now let's examine the {node.title.lower()} section. "
        content = signpost + content
    
    return content


def generate_h2_segment(
    node: DocumentNode,
    word_budget: int,
    config: dict,
    client: OpenAI,
    prompts: dict,
    hierarchy: 'DocumentStructure',
    emit_progress: Callable[[str], None]
) -> str:
    """Generate audio segment for H2 (subsection) node."""
    # Get detail level to determine example count
    detail_level = config.get('processing', {}).get('detail_level', 1.0)
    
    # Determine example count based on detail level
    if detail_level <= 0.5:
        example_count = 1
        example_word = "brief example"
    elif detail_level <= 1.0:
        example_count = 2
        example_word = "detailed examples"
    else:
        example_count = 3
        example_word = "detailed examples with context"
    
    # Get H2 prompt
    h2_prompts = prompts.get('hierarchical', {}).get('h2_subsection', {})
    system_prompt = h2_prompts.get('system_message', "You are an expert science communicator.")
    user_prompt_template = h2_prompts.get('prompt', "Generate an audio review of the following subsection.")
    
    word_min = int(word_budget * 0.9)
    word_max = int(word_budget * 1.1)
    
    user_prompt = user_prompt_template.format(
        subsection_title=node.title,
        subsection_content=node.content[:4000],
        target_words=word_budget,
        target_words_min=word_min,
        target_words_max=word_max,
        example_count=example_count,
        example_word=example_word,
        paper_title=hierarchy.title
    )
    
    content = call_openai(client, system_prompt, user_prompt, config, emit_progress)
    
    # Add transition phrase
    if config.get('processing', {}).get('verbal_signposting', True):
        transition = f"Moving on, let's look at {node.title.lower()}. "
        content = transition + content
    
    return content


def generate_h3_segment(
    node: DocumentNode,
    word_budget: int,
    config: dict,
    client: OpenAI,
    prompts: dict,
    hierarchy: 'DocumentStructure',
    emit_progress: Callable[[str], None]
) -> str:
    """Generate audio segment for H3 (sub-subsection) node."""
    # Get H3 prompt
    h3_prompts = prompts.get('hierarchical', {}).get('h3_subsubsection', {})
    system_prompt = h3_prompts.get('system_message', "You are an expert science communicator.")
    user_prompt_template = h3_prompts.get('prompt', "Generate a brief audio review of the following sub-subsection.")
    
    word_min = int(word_budget * 0.9)
    word_max = int(word_budget * 1.1)
    
    user_prompt = user_prompt_template.format(
        subsubsection_title=node.title,
        subsubsection_content=node.content[:3000],
        target_words=word_budget,
        target_words_min=word_min,
        target_words_max=word_max,
        paper_title=hierarchy.title
    )
    
    content = call_openai(client, system_prompt, user_prompt, config, emit_progress)
    
    return content


def generate_body_segment(
    node: DocumentNode,
    word_budget: int,
    config: dict,
    client: OpenAI,
    prompts: dict,
    emit_progress: Callable[[str], None]
) -> str:
    """Generate audio segment for body text node."""
    body_prompts = prompts.get('hierarchical', {}).get('body_text', {})
    system_prompt = body_prompts.get('system_message', "You are an expert science communicator.")
    user_prompt_template = body_prompts.get('prompt', "Generate a concise audio summary.")
    
    word_min = int(word_budget * 0.9)
    word_max = int(word_budget * 1.1)
    
    user_prompt = user_prompt_template.format(
        content=node.content[:3000],
        target_words=word_budget,
        target_words_min=word_min,
        target_words_max=word_max
    )
    
    content = call_openai(client, system_prompt, user_prompt, config, emit_progress)
    return content


def call_openai(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    config: dict,
    emit_progress: Callable[[str], None]
) -> str:
    """
    Make OpenAI API call for text generation.
    
    Args:
        client: OpenAI client
        system_prompt: System prompt
        user_prompt: User prompt
        config: Configuration with model settings
        emit_progress: Progress callback
        
    Returns:
        Generated text content
    """
    # Get model configuration
    model_cfg = config.get('model', {})
    model_name = model_cfg.get('text_model', 'deepseek/deepseek-chat')
    temperature = model_cfg.get('temperature', 0.7)
    max_tokens = model_cfg.get('max_tokens', 4096)
    
    try:
        emit_progress(f"Calling {model_name} API...")
        
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        content = response.choices[0].message.content.strip()
        return content
        
    except Exception as e:
        emit_progress(f"API call failed: {e}")
        raise


def generate_executive_narrative(
    hierarchy: 'DocumentStructure',
    config: dict,
    client: OpenAI,
    prompts: dict,
    word_tracker: WordCountTracker,
    progress_callback: Optional[Callable[[str], None]] = None
) -> str:
    """
    Generate executive narrative (opening summary).
    
    Args:
        hierarchy: Document structure
        config: Processing configuration
        client: OpenAI client
        prompts: Loaded prompts
        word_tracker: Word count tracker
        progress_callback: Optional progress callback
        
    Returns:
        Executive narrative text
    """
    emit_progress = progress_callback or (lambda msg: None)
    
    # Get word budget for executive narrative
    exec_cfg = config.get('word_allocation', {})
    exec_pct = exec_cfg.get('executive_narrative_percent', 2)
    word_budget = int(word_tracker.total_target * exec_pct / 100)
    
    # Get prompt
    exec_prompts = prompts.get('hierarchical', {}).get('executive_narrative', {})
    system_prompt = exec_prompts.get('system_message', "You are an expert science communicator.")
    user_prompt_template = exec_prompts.get('prompt', "Generate an executive summary.")
    
    # Get sample content from first section
    sample_content = ""
    if hierarchy.root_nodes:
        first_node = hierarchy.root_nodes[0]
        sample_content = first_node.content[:2000]
    
    word_min = int(word_budget * 0.9)
    word_max = int(word_budget * 1.1)
    
    user_prompt = user_prompt_template.format(
        paper_title=hierarchy.title,
        sample_content=sample_content,
        target_words=word_budget,
        target_words_min=word_min,
        target_words_max=word_max
    )
    
    content = call_openai(client, system_prompt, user_prompt, config, emit_progress)
    
    # Record consumption
    actual_words = len(content.split())
    word_tracker.consume_words(actual_words)
    emit_progress(f"Generated executive narrative: {actual_words} words")
    
    return content

