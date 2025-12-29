"""Audio generation using DeepInfra Kokoro-82M TTS model."""

import os
import re
import shutil
import time
import logging
from pathlib import Path
from typing import Optional, Tuple, List
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf
from openai import OpenAI
from pydub import AudioSegment

from src.config import SummaryConfig

# Set up logging
logger = logging.getLogger(__name__)


def configure_pydub_ffmpeg() -> bool:
    """
    Configure pydub to find ffmpeg executable.
    
    Returns:
        True if ffmpeg found, False otherwise
    """
    import shutil
    ffmpeg_paths = [
        "ffmpeg",
        shutil.which("ffmpeg"),
        "C:\\ffmpeg\\bin\\ffmpeg.exe",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg"
    ]
    for path in ffmpeg_paths:
        if path and (os.path.exists(path) or shutil.which(path)):
            from pydub.utils import which
            return True
    return False


def normalize_text_for_chunking(text: str) -> str:
    """
    Normalize text for reliable sentence chunking for TTS.
    
    This function only normalizes whitespace and formatting - it does NOT remove any content.
    
    Args:
        text: Text to normalize
        
    Returns:
        Normalized text ready for chunking (all content preserved)
    """
    # Only normalize whitespace - preserve all content
    # Normalize multiple newlines to double newlines (paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Clean up multiple spaces (but preserve single spaces)
    text = re.sub(r' +', ' ', text)
    
    # Remove trailing whitespace from each line (but keep the lines)
    lines = text.split('\n')
    text = '\n'.join(line.rstrip() for line in lines)
    
    return text.strip()


def chunk_text_for_tts(text: str, max_chunk_length: int = 400) -> list:
    """
    Chunk text into sentences for TTS processing using a simple, reliable approach.
    
    This method ensures no sentences are lost by:
    1. Splitting text into sentences using multiple delimiters
    2. Combining sentences into chunks respecting max_chunk_length
    3. Handling edge cases (oversized sentences, empty lines, etc.)
    
    Args:
        text: Text to chunk
        max_chunk_length: Maximum characters per chunk
        
    Returns:
        List of text chunks (all content preserved)
    """
    if not text or not text.strip():
        return []
    
    # Step 1: Split text into sentences using multiple approaches
    # First, split by newlines to preserve structure
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    # Step 2: Extract all sentences from all lines
    sentences = []
    for line in lines:
        # Split by sentence endings (. ! ?) followed by whitespace or end of string
        # This pattern is more reliable than the previous one
        line_sentences = re.split(r'(?<=[.!?])(?=\s+|$)', line)
        
        for sent in line_sentences:
            sent = sent.strip()
            if sent:
                sentences.append(sent)
    
    # If no sentences found with regex, treat each non-empty line as a sentence
    if not sentences:
        sentences = lines
    
    # Step 3: Combine sentences into chunks (STRICT limit enforcement)
    text_chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # Calculate what the chunk would be if we add this sentence
        potential_chunk = current_chunk + (" " + sentence if current_chunk else sentence)
        
        # STRICT: If adding this sentence would exceed limit, save current chunk first
        if len(potential_chunk) > max_chunk_length and current_chunk:
            text_chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk = potential_chunk
        
        # STRICT: Handle oversized chunks immediately (must never exceed max_chunk_length)
        while len(current_chunk) > max_chunk_length:
            # Try to split at a word boundary (look back from max_chunk_length)
            split_point = max_chunk_length
            # Look for last space within reasonable distance (at least 70% of max length)
            min_search = max(0, int(max_chunk_length * 0.7))
            for i in range(max_chunk_length, min_search, -1):
                if i < len(current_chunk) and current_chunk[i] == ' ':
                    split_point = i
                    break
            
            # Extract chunk up to split point (ensure it doesn't exceed limit)
            chunk_part = current_chunk[:split_point].strip()
            if chunk_part:
                # Double-check: chunk must not exceed limit
                if len(chunk_part) > max_chunk_length:
                    # Force split at exact max_chunk_length if no space found
                    chunk_part = current_chunk[:max_chunk_length].strip()
                    split_point = max_chunk_length
                text_chunks.append(chunk_part)
            
            # Keep the rest
            current_chunk = current_chunk[split_point:].strip()
    
    # Add final chunk (ensure it doesn't exceed limit)
    if current_chunk.strip():
        # If final chunk exceeds limit, split it
        while len(current_chunk) > max_chunk_length:
            split_point = max_chunk_length
            min_search = max(0, int(max_chunk_length * 0.7))
            for i in range(max_chunk_length, min_search, -1):
                if i < len(current_chunk) and current_chunk[i] == ' ':
                    split_point = i
                    break
            
            chunk_part = current_chunk[:split_point].strip()
            if not chunk_part or len(chunk_part) > max_chunk_length:
                chunk_part = current_chunk[:max_chunk_length].strip()
                split_point = max_chunk_length
            
            if chunk_part:
                text_chunks.append(chunk_part)
            current_chunk = current_chunk[split_point:].strip()
        
        if current_chunk.strip():
            text_chunks.append(current_chunk.strip())
    
    # Safety: if still no chunks, split by character count (with strict limit)
    if not text_chunks:
        text_chunks = []
        for i in range(0, len(text), max_chunk_length):
            chunk = text[i:i+max_chunk_length].strip()
            if chunk:
                text_chunks.append(chunk)
    
    # FINAL VALIDATION: Ensure no chunk exceeds max_chunk_length
    validated_chunks = []
    for chunk in text_chunks:
        if len(chunk) > max_chunk_length:
            # Split oversized chunk
            for i in range(0, len(chunk), max_chunk_length):
                sub_chunk = chunk[i:i+max_chunk_length].strip()
                if sub_chunk:
                    validated_chunks.append(sub_chunk)
        else:
            validated_chunks.append(chunk)
    
    # Log warning if any chunks were split
    if len(validated_chunks) > len(text_chunks):
        logger.warning(f"Some chunks exceeded {max_chunk_length} chars and were split. "
                      f"Original: {len(text_chunks)} chunks, Final: {len(validated_chunks)} chunks")
    
    return validated_chunks


def text_to_speech(text: str, output_path: str, config: SummaryConfig, 
                  client: Optional[OpenAI] = None, console=None) -> None:
    """
    Convert text to speech using DeepInfra Kokoro-82M via OpenAI-compatible API.
    
    Args:
        text: Text to convert to speech
        output_path: Path where the audio file will be saved
        config: SummaryConfig with audio generation settings
        client: Optional OpenAI-compatible client (will create if None)
        
    Raises:
        Exception: If TTS conversion fails
    """
    if not config.audio_generation_enabled:
        raise Exception("Audio generation is disabled in configuration")
    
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
        
        # Get settings from config
        tts_model = config.tts_model
        voice = config.tts_voice
        max_chunk_length = config.tts_chunk_size
        min_chunk_file_size = 1000  # Minimum bytes for valid chunk
        final_format = config.audio_output_format
        max_workers_tts = config.tts_max_workers
        enable_parallel_tts = True
        
        # Determine format from file extension if not set
        if output_path.endswith('.mp3'):
            final_format = "mp3"
        elif output_path.endswith('.wav'):
            final_format = "wav"
        
        chunk_format = "wav"  # Always generate chunks as WAV
        
        # Normalize text before chunking to ensure reliable sentence splitting
        if console:
            console.print("[dim]Normalizing text for reliable chunking...[/dim]")
        logger.info("Normalizing text for reliable chunking...")
        normalized_text = normalize_text_for_chunking(text)
        
        # Chunk text
        text_chunks = chunk_text_for_tts(normalized_text, max_chunk_length)
        
        if not text_chunks:
            raise Exception("No text chunks created")
        
        # Get output directory and basename
        output_dir = os.path.dirname(output_path) or "."
        output_basename = os.path.basename(output_path)
        
        audio_files = []
        chunk_files_tracker = []  # Track all chunk files for guaranteed cleanup
        
        def get_chunk_index(filepath: str) -> int:
            """Extract chunk index from filename."""
            try:
                basename = os.path.basename(filepath)
                chunk_part = basename.split('.chunk')[1]
                return int(chunk_part.split('.')[0])
            except:
                return 0
        
        def generate_audio_chunk(chunk_index: int, chunk_text: str) -> Tuple[Optional[str], Optional[str]]:
            """Generate audio for a single chunk (no retry)."""
            # STRICT VALIDATION: Ensure chunk doesn't exceed max_chunk_length
            if len(chunk_text) > max_chunk_length:
                error_msg = f"Chunk {chunk_index+1} exceeds max length: {len(chunk_text)} > {max_chunk_length} chars"
                logger.error(error_msg)
                return None, error_msg
            
            chunk_file = os.path.join(output_dir, f"{output_basename}.chunk{chunk_index}.{chunk_format}")
            try:
                with client.audio.speech.with_streaming_response.create(
                    model=tts_model,
                    voice=voice,
                    input=chunk_text,
                    response_format=chunk_format,
                ) as response:
                    response.stream_to_file(chunk_file)
                
                if os.path.exists(chunk_file) and os.path.getsize(chunk_file) >= min_chunk_file_size:
                    return chunk_file, None
                return None, f"Chunk {chunk_index+1} file too small"
            except Exception as e:
                if os.path.exists(chunk_file):
                    try:
                        os.remove(chunk_file)
                    except:
                        pass
                return None, f"Failed: {e}"
        
        def generate_audio_chunk_with_retry(chunk_index: int, chunk_text: str, max_retries: int = 3) -> Tuple[Optional[str], Optional[str]]:
            """Generate audio chunk with retry logic and exponential backoff."""
            for attempt in range(max_retries):
                try:
                    chunk_file, error = generate_audio_chunk(chunk_index, chunk_text)
                    if chunk_file and not error:
                        # Don't print success messages - only failures
                        logger.info(f"✓ Chunk {chunk_index+1}/{len(text_chunks)} generated successfully")
                        return chunk_file, None
                    
                    # Wait before retry (exponential backoff)
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # 1s, 2s, 4s
                        logger.warning(f"⚠ Chunk {chunk_index+1} attempt {attempt+1} failed: {error}. Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        # Only show final failures in console
                        if console:
                            console.print(f"[bold red]✗[/bold red] [red]Chunk {chunk_index+1} FAILED after {max_retries} attempts: {error}[/red]")
                        logger.error(f"✗ Chunk {chunk_index+1} failed after {max_retries} attempts: {error}")
                        return None, f"Failed after {max_retries} attempts: {error}"
                except Exception as e:
                    if attempt == max_retries - 1:
                        # Only show final failures in console
                        if console:
                            console.print(f"[bold red]✗[/bold red] [red]Chunk {chunk_index+1} EXCEPTION after {max_retries} attempts: {e}[/red]")
                        logger.error(f"✗ Chunk {chunk_index+1} exception after {max_retries} attempts: {e}")
                        return None, f"Exception after {max_retries} attempts: {e}"
                    wait_time = 2 ** attempt
                    logger.warning(f"⚠ Chunk {chunk_index+1} attempt {attempt+1} exception: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
            
            return None, "Max retries exceeded"
        
        try:
            # Generate audio chunks in parallel with retry logic
            max_workers = min(len(text_chunks), max_workers_tts) if enable_parallel_tts else 1
            if console:
                console.print(f"[cyan]Generating {len(text_chunks)} audio chunks with {max_workers} workers...[/cyan]")
            logger.info(f"Generating {len(text_chunks)} audio chunks with {max_workers} workers...")
            
            failed_chunks = []
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(generate_audio_chunk_with_retry, i, chunk): i 
                          for i, chunk in enumerate(text_chunks)}
                for future in as_completed(futures):
                    chunk_index = futures[future]
                    chunk_file, error = future.result()
                    if error:
                        failed_chunks.append((chunk_index + 1, error))
                        # Error already printed in generate_audio_chunk_with_retry
                        logger.error(f"Chunk {chunk_index+1} generation failed: {error}")
                    if chunk_file:
                        audio_files.append(chunk_file)
                        chunk_files_tracker.append(chunk_file)
            
            # Display summary of failed chunks if any (only failures shown)
            if failed_chunks and console:
                console.print(f"\n[bold red]⚠ WARNING: {len(failed_chunks)} chunks failed to generate![/bold red]")
                for chunk_num, error_msg in failed_chunks:
                    console.print(f"  [red]Chunk {chunk_num}: {error_msg}[/red]")
            
            # Validate all chunks were generated
            expected_chunks = len(text_chunks)
            if len(audio_files) < expected_chunks:
                generated_indices = {get_chunk_index(f) for f in audio_files}
                missing_indices = sorted(set(range(expected_chunks)) - generated_indices)
                error_msg = (
                    f"Missing {len(missing_indices)} chunks out of {expected_chunks} expected. "
                    f"Missing chunk indices: {missing_indices}. "
                    f"Only {len(audio_files)} chunks were successfully generated."
                )
                if console:
                    console.print(f"\n[bold red]✗ ERROR: Missing {len(missing_indices)} chunks![/bold red]")
                    console.print(f"[red]Expected {expected_chunks} chunks, but only {len(audio_files)} were generated.[/red]")
                    console.print(f"[red]Missing chunk indices: {missing_indices}[/red]")
                logger.error(error_msg)
                raise Exception(error_msg)
            
            # Only show success message if there were no failures
            if not failed_chunks and console:
                console.print(f"[green]✓ All {len(audio_files)} chunks generated successfully[/green]")
            logger.info(f"✓ All {len(audio_files)} chunks generated successfully")
            
            # Sort chunks by index to ensure correct order
            audio_files.sort(key=get_chunk_index)
            
            # Merge audio chunks using pydub for reliable sample rate handling
            logger.info(f"Merging {len(audio_files)} audio chunks...")
            
            if len(audio_files) > 1:
                # Load all chunks with pydub (handles format conversion and sample rate normalization)
                audio_segments = []
                for i, chunk_file in enumerate(audio_files):
                    try:
                        segment = AudioSegment.from_wav(chunk_file)
                        audio_segments.append(segment)
                        logger.debug(f"Loaded chunk {i+1}: {len(segment)}ms, {segment.frame_rate}Hz")
                    except Exception as e:
                        error_msg = f"Failed to load chunk {i+1} ({chunk_file}): {e}"
                        logger.error(error_msg)
                        raise Exception(error_msg)
                
                # Concatenate all segments (pydub handles sample rate conversion automatically)
                combined = sum(audio_segments)
                logger.info(f"Combined audio: {len(combined)}ms, {combined.frame_rate}Hz")
                
                # Export to final format
                if final_format == "mp3":
                    if configure_pydub_ffmpeg():
                        combined.export(output_path, format="mp3")
                        logger.info(f"✓ Audio saved as MP3: {output_path}")
                    else:
                        # Fallback to WAV if ffmpeg not available
                        wav_path = output_path.replace('.mp3', '.wav')
                        combined.export(wav_path, format="wav")
                        logger.warning(f"ffmpeg not available, saved as WAV instead: {wav_path}")
                        raise Exception(f"ffmpeg not available, saved as WAV instead: {wav_path}")
                else:
                    combined.export(output_path, format=final_format)
                    logger.info(f"✓ Audio saved as {final_format.upper()}: {output_path}")
            else:
                # Single chunk - just convert format if needed
                logger.info("Single chunk detected, converting format if needed...")
                segment = AudioSegment.from_wav(audio_files[0])
                
                if final_format == "mp3":
                    if configure_pydub_ffmpeg():
                        segment.export(output_path, format="mp3")
                        logger.info(f"✓ Audio saved as MP3: {output_path}")
                    else:
                        # Fallback to WAV
                        wav_path = output_path.replace('.mp3', '.wav')
                        segment.export(wav_path, format="wav")
                        logger.warning(f"ffmpeg not available, saved as WAV instead: {wav_path}")
                        raise Exception(f"ffmpeg not available, saved as WAV instead: {wav_path}")
                else:
                    segment.export(output_path, format=final_format)
                    logger.info(f"✓ Audio saved as {final_format.upper()}: {output_path}")
        
        finally:
            # Guaranteed cleanup: always delete chunk files, even if merge fails
            logger.info("Cleaning up temporary chunk files...")
            for chunk_file in chunk_files_tracker:
                if os.path.exists(chunk_file):
                    try:
                        os.remove(chunk_file)
                        logger.debug(f"Deleted chunk file: {chunk_file}")
                    except Exception as e:
                        logger.warning(f"Failed to delete chunk file {chunk_file}: {e}")
            logger.info("✓ Cleanup complete")
        
    except Exception as e:
        raise Exception(f"Failed to convert text to speech: {e}")

