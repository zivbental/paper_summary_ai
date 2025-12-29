#!/usr/bin/env python3
"""
Voice Sample Generator

Generates short audio samples for each voice option to help users preview voices before selection.
Run this script once to generate all voice samples in static/samples/ directory.
"""

import os
import sys
from dotenv import load_dotenv

# Import functions from podcast_gen.py
from podcast_gen import text_to_speech
from openai import OpenAI

# Load environment variables
load_dotenv()

# Generic scientific text sample for voice preview
SAMPLE_TEXT = "This research demonstrates the significance of neural pathways in learning and memory formation. The experimental results reveal important insights into cognitive processes."

# Available voices for Kokoro-82M
VOICES = ["af_heart", "af_sky", "af_nicole"]

def generate_voice_samples():
    """Generate audio samples for all available voices."""
    # Check for API key
    deepinfra_key = os.getenv("DEEPINFRA_API_KEY")
    if not deepinfra_key:
        print("Error: DEEPINFRA_API_KEY not found in environment variables.")
        print("Please set DEEPINFRA_API_KEY in your .env file")
        print("Get your API key from: https://deepinfra.com")
        sys.exit(1)
    
    # Initialize DeepInfra client
    client = OpenAI(
        api_key=deepinfra_key,
        base_url="https://api.deepinfra.com/v1/openai"
    )
    
    # Create samples directory
    samples_dir = os.path.join("static", "samples")
    os.makedirs(samples_dir, exist_ok=True)
    
    print(f"Generating voice samples for {len(VOICES)} voices...")
    print(f"Sample text: {SAMPLE_TEXT}\n")
    
    # Generate sample for each voice
    for i, voice in enumerate(VOICES, 1):
        output_file = os.path.join(samples_dir, f"voice_{voice}.mp3")
        
        print(f"[{i}/{len(VOICES)}] Generating sample for {voice}...")
        try:
            # Generate audio sample
            text_to_speech(SAMPLE_TEXT, output_file, client, voice)
            
            # Verify file was created
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                print(f"  ✓ Sample saved: {output_file} ({file_size/1024:.1f}KB)\n")
            else:
                print(f"  ✗ Error: File was not created\n")
        except Exception as e:
            print(f"  ✗ Error generating sample for {voice}: {e}\n")
    
    print("Voice sample generation complete!")
    print(f"All samples saved to: {samples_dir}/")

if __name__ == "__main__":
    generate_voice_samples()

