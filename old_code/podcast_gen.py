#!/usr/bin/env python3
"""
PDF Audio Review Generator - Hierarchical Pipeline

This script uses Docling to extract hierarchical structure from PDFs, recursively generates
audio scripts with strict word count tracking, and converts to audio using DeepInfra.
"""

import os
import sys
import json
import argparse
from dotenv import load_dotenv
from openai import OpenAI

# New hierarchical pipeline imports
from hierarchy_extractor import extract_hierarchy
from document_structure import DocumentStructure
from word_tracker import WordCountTracker
from recursive_summarizer import generate_audio_segment, generate_executive_narrative

# Load environment variables
load_dotenv()

# ============================================================================
# PROMPT LOADING
# ============================================================================

_loaded_prompts = None

def load_prompts(prompts_path: str = "prompts.json") -> dict:
    """Load prompts from JSON file. Caches the result."""
    global _loaded_prompts
    
    if _loaded_prompts is not None:
        return _loaded_prompts
    
    if not os.path.exists(prompts_path):
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")
    
    with open(prompts_path, 'r', encoding='utf-8') as f:
        _loaded_prompts = json.load(f)
    
    return _loaded_prompts


# ============================================================================
# TEXT TO SPEECH (KEEP FROM ORIGINAL)
# ============================================================================

def configure_pydub_ffmpeg():
    """Configure pydub to find ffmpeg executable."""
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
    print("  ⚠ ffmpeg not found in common paths, pydub may not work correctly")
    return False


def text_to_speech(text: str, output_path: str, client: OpenAI = None, voice: str = "af_heart", config: dict = None) -> None:
    """
    Convert text to speech using DeepInfra Kokoro-82M via OpenAI-compatible API.
    This is the full implementation from the original podcast_gen.py
    """
    import re
    import numpy as np
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    try:
        deepinfra_token = os.getenv("DEEPINFRA_API_KEY")
        if not deepinfra_token:
            raise Exception("DEEPINFRA_API_KEY not found in environment variables.")
        
        if client is None:
            client = OpenAI(
                base_url="https://api.deepinfra.com/v1/openai",
                api_key=deepinfra_token
            )
        
        print(f"Converting text to speech using DeepInfra Kokoro-82M...")
        
        chunk_format = "wav"
        
        # Get settings from config
        if config:
            tts_cfg = config.get('tts', {})
            if not tts_cfg:
                tts_cfg = config.get('models', {}).get('text_to_speech', {})
            tts_model = tts_cfg.get('model', "hexgrad/Kokoro-82M")
            max_chunk_length = tts_cfg.get('chunk_size', 400)
            min_chunk_file_size = tts_cfg.get('min_chunk_file_size', 1000)
            output_cfg = config.get('output', {})
            if not output_cfg:
                output_cfg = {}
            default_format = output_cfg.get('format', 'mp3')
            parallel_cfg = config.get('parallelization', {})
            if not parallel_cfg:
                parallel_cfg = {}
            max_workers_tts = parallel_cfg.get('max_workers_tts_chunks', 10)
            enable_parallel_tts = parallel_cfg.get('enabled', True)
            text_proc_cfg = config.get('text_processing', {})
            if not text_proc_cfg:
                text_proc_cfg = {}
            chars_per_second = text_proc_cfg.get('audio_chars_per_second', 12.5)
        else:
            tts_model = "hexgrad/Kokoro-82M"
            max_chunk_length = 400
            min_chunk_file_size = 1000
            default_format = "mp3"
            max_workers_tts = 10
            enable_parallel_tts = True
            chars_per_second = 12.5
        
        final_format = "mp3" if output_path.endswith('.mp3') else ("wav" if output_path.endswith('.wav') else default_format)
        
        # Chunk text
        print("  Chunking text using KPipeline-style chunking...")
        split_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(split_pattern, text)
        text_chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 > max_chunk_length and current_chunk:
                text_chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk = (current_chunk + " " + sentence).strip() if current_chunk else sentence
        
        if current_chunk.strip():
            text_chunks.append(current_chunk.strip())
        
        if not text_chunks:
            text_chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
        
        print(f"  Split text into {len(text_chunks)} chunks")
        
        audio_files = []
        output_dir = os.path.dirname(output_path) or "."
        output_basename = os.path.basename(output_path)
        
        def generate_audio_chunk(chunk_index, chunk_text):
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
                    os.remove(chunk_file)
                return None, f"Failed: {e}"
        
        max_workers = min(len(text_chunks), max_workers_tts) if enable_parallel_tts else 1
        print(f"  Processing {len(text_chunks)} chunks ({'parallel' if enable_parallel_tts else 'sequential'})...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(generate_audio_chunk, i, chunk): i for i, chunk in enumerate(text_chunks)}
            for future in as_completed(futures):
                chunk_file, error = future.result()
                if error:
                    print(f"    ⚠ Warning: {error}")
                    continue
                if chunk_file:
                    audio_files.append(chunk_file)
        
        if not audio_files:
            raise Exception("No audio chunks were generated.")
        
        def get_chunk_index(filepath):
            try:
                basename = os.path.basename(filepath)
                chunk_part = basename.split('.chunk')[1]
                return int(chunk_part.split('.')[0])
            except:
                return 0
        
        audio_files.sort(key=get_chunk_index)
        print(f"  Merging {len(audio_files)} chunks...")
        
        if len(audio_files) > 1:
            audio_arrays = []
            sample_rate = None
            
            for chunk_file in audio_files:
                try:
                    audio_data, sr = sf.read(chunk_file)
                    if sample_rate is None:
                        sample_rate = sr
                    elif sample_rate != sr:
                        continue
                    audio_arrays.append(audio_data)
                except:
                    continue
            
            if audio_arrays:
                combined_audio = np.concatenate(audio_arrays)
                
                if final_format == "mp3":
                    try:
                        from pydub import AudioSegment
                        configure_pydub_ffmpeg()
                        temp_wav = output_path.replace('.mp3', '.temp.wav')
                        sf.write(temp_wav, combined_audio, sample_rate)
                        AudioSegment.from_wav(temp_wav).export(output_path, format="mp3")
                        os.remove(temp_wav)
                    except:
                        wav_path = output_path.replace('.mp3', '.wav')
                        sf.write(wav_path, combined_audio, sample_rate)
                else:
                    sf.write(output_path, combined_audio, sample_rate)
        else:
            if final_format == "mp3" and chunk_format == "wav":
                try:
                    from pydub import AudioSegment
                    configure_pydub_ffmpeg()
                    audio_data, sample_rate = sf.read(audio_files[0])
                    temp_wav = output_path.replace('.mp3', '.temp.wav')
                    sf.write(temp_wav, audio_data, sample_rate)
                    AudioSegment.from_wav(temp_wav).export(output_path, format="mp3")
                    os.remove(temp_wav)
                except:
                    import shutil
                    shutil.move(audio_files[0], output_path.replace('.mp3', '.wav'))
            else:
                import shutil
                shutil.move(audio_files[0], output_path)
        
        # Cleanup
        for chunk_file in audio_files:
            if os.path.exists(chunk_file):
                try:
                    os.remove(chunk_file)
                except:
                    pass
        
        print(f"Audio file saved to: {output_path}")
        
    except Exception as e:
        raise Exception(f"Failed to convert text to speech: {e}")


# ============================================================================
# PIPELINE EXECUTOR - HIERARCHICAL VERSION
# ============================================================================

class PipelineExecutor:
    """Pipeline executor using hierarchical PDF processing."""
    
    def __init__(self, config_path: str = "processing_config.yaml"):
        """Initialize with processing configuration."""
        from config_loader import load_processing_config, ConfigError
        
        try:
            self.config = load_processing_config(config_path)
        except Exception as e:
            raise ConfigError(f"Failed to load configuration: {e}")
        
        # Initialize OpenAI client
        deepinfra_key = os.getenv("DEEPINFRA_API_KEY")
        if not deepinfra_key:
            raise Exception("DEEPINFRA_API_KEY not found in environment variables.")
        
        api_cfg = self.config.get('api', {})
        self.client = OpenAI(
            api_key=deepinfra_key,
            base_url=api_cfg.get('base_url', "https://api.deepinfra.com/v1/openai")
        )
        
        self.progress_callback = None
    
    def set_progress_callback(self, callback):
        """Set optional progress callback."""
        self.progress_callback = callback
    
    def _emit_progress(self, message: str):
        """Emit progress message."""
        if self.progress_callback:
            self.progress_callback(message)
        print(message)
    
    def run(self, pdf_path: str, output_path: str = None, voice: str = None):
        """
        Run the hierarchical pipeline.
        
        Args:
            pdf_path: Path to PDF file
            output_path: Optional output file path
            voice: Optional TTS voice override
            
        Returns:
            Path to generated audio file
        """
        # Load prompts
        prompts = load_prompts()
        
        # Step 1: Extract hierarchical structure
        self._emit_progress(f"Extracting hierarchical structure from PDF: {pdf_path}")
        structure = extract_hierarchy(pdf_path, self.config)
        self._emit_progress(f"  Extracted structure: {len(structure.root_nodes)} top-level sections")
        self._emit_progress(f"  Document title: {structure.title}")
        
        # Step 2: Initialize word tracker
        processing_cfg = self.config.get('processing', {})
        total_target = processing_cfg.get('total_script_target', 5000)
        detail_level = processing_cfg.get('detail_level', 1.0)
        
        word_tracker = WordCountTracker(total_target, detail_level)
        self._emit_progress(f"  Total script target: {total_target} words")
        self._emit_progress(f"  Detail level: {detail_level}x")
        
        # Step 3: Allocate word counts
        self._emit_progress("Allocating word counts to sections...")
        word_tracker.allocate_to_structure(structure, self.config)
        
        # Step 4: Generate executive narrative
        self._emit_progress("Generating executive narrative...")
        exec_narrative = generate_executive_narrative(
            structure, self.config, self.client, prompts, word_tracker,
            progress_callback=self._emit_progress
        )
        
        # Step 5: Generate audio script segments recursively
        self._emit_progress("Generating audio script segments...")
        script_segments = []
        
        for root_node in structure.root_nodes:
            self._emit_progress(f"Processing section: {root_node.title}")
            segment = generate_audio_segment(
                root_node, structure, self.config, word_tracker,
                self.client, prompts, progress_callback=self._emit_progress
            )
            if segment:
                script_segments.append(segment)
        
        # Step 6: Combine all segments
        full_script = exec_narrative + "\n\n" + "\n\n".join(script_segments)
        
        # Display statistics
        final_word_count = len(full_script.split())
        status = word_tracker.get_status()
        
        self._emit_progress("\n" + "=" * 60)
        self._emit_progress("GENERATED AUDIO SCRIPT:")
        self._emit_progress("=" * 60)
        self._emit_progress(f"Total words: {final_word_count} (target: {total_target})")
        self._emit_progress(f"Completion: {status['completion_percent']:.1f}%")
        self._emit_progress(f"Preview: {full_script[:500]}...")
        self._emit_progress("=" * 60 + "\n")
        
        # Step 7: Determine output path
        if not output_path:
            output_cfg = self.config.get('output', {})
            output_dir = output_cfg.get('directory', 'output')
            os.makedirs(output_dir, exist_ok=True)
            
            if structure.title:
                output_filename = f"{structure.title}.mp3"
            else:
                pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
                output_filename = f"{pdf_basename}.mp3"
            
            output_path = os.path.join(output_dir, output_filename)
        
        # Step 8: Text to speech
        if not voice:
            tts_cfg = self.config.get('tts', {})
            voice = tts_cfg.get('voice', 'af_heart')
        
        self._emit_progress("Converting to audio...")
        text_to_speech(full_script, output_path, self.client, voice, self.config)
        
        return output_path


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Generate audio reviews from PDFs using hierarchical processing"
    )
    
    parser.add_argument("pdf_path", nargs="?", help="Path to PDF file")
    parser.add_argument("--output", "-o", help="Output audio file path")
    parser.add_argument("--voice", "-v", help="TTS voice (default: af_heart)")
    parser.add_argument("--config", "-c", default="processing_config.yaml",
                       help="Path to processing config (default: processing_config.yaml)")
    
    args = parser.parse_args()
    
    if not args.pdf_path:
        parser.print_help()
        print("\nError: PDF file path is required")
        sys.exit(1)
    
    # Check API key
    if not os.getenv("DEEPINFRA_API_KEY"):
        print("Error: DEEPINFRA_API_KEY not found in environment")
        print("Get your key from: https://deepinfra.com")
        sys.exit(1)
    
    try:
        executor = PipelineExecutor(args.config)
        output_file = executor.run(args.pdf_path, args.output, args.voice)
        print(f"\n✓ Success! Audio saved to: {output_file}")
    except KeyboardInterrupt:
        print("\n\nOperation cancelled")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

