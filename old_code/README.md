# Verba - PDF Audio Review Generator

A modern web application that transforms scientific PDF papers into engaging, comprehensive audio reviews. Powered by DeepInfra's DeepSeek-V3.2-Exp for text generation and Kokoro-82M for high-quality text-to-speech conversion.

## Features

- **Modern Web UI**: Beautiful Flask-based interface with Bootstrap design
- **PDF Text Extraction**: Extracts text from PDF files automatically
- **AI-Powered Systematic Reviews**: Uses DeepInfra DeepSeek-V3.2-Exp to generate detailed, comprehensive reviews (10,000+ words, 60+ minutes of audio)
- **Cost-Effective TTS**: Converts reviews to natural-sounding audio using DeepInfra Kokoro-82M ($0.62 per 1M chars vs OpenAI's $15)
- **Customizable Section Focus**: Adjust word count targets for each paper section (Introduction, Methods, Results, Discussion, Conclusion)
- **Voice Selection with Previews**: Choose from 3 different voices with audio sample previews
- **Live Cost Estimation**: See estimated costs update in real-time as you adjust settings
- **Real-Time Progress Updates**: Track processing progress with live updates
- **Section-Based Generation**: Generates reviews in sections for maximum length and detail
- **Parallel Processing**: Faster generation with parallel section processing

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Get your DeepInfra API Key:**
   
   **DeepInfra API Key (for both text generation and text-to-speech):**
   - Visit [DeepInfra](https://deepinfra.com)
   - Sign up or log in
   - Go to your dashboard and create/get your API key
   - Copy your API key

3. **Set up your API keys:**
   
   **Option 1: Using .env file (Recommended)**
   - Create a `.env` file in the project directory
   - Add the following line:
     ```
     DEEPINFRA_API_KEY=your_deepinfra_api_key_here
     ```
   
   **Option 2: Environment variables**
   - Set the environment variable directly:
     ```bash
     # Windows PowerShell
     $env:DEEPINFRA_API_KEY="your_deepinfra_api_key_here"
     
     # Windows CMD
     set DEEPINFRA_API_KEY=your_deepinfra_api_key_here
     
     # Linux/Mac
     export DEEPINFRA_API_KEY=your_deepinfra_api_key_here
     ```

## Usage

### Web Application (Recommended)

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **Generate voice samples (first time only):**
   ```bash
   python generate_voice_samples.py
   ```
   This creates audio previews for all available voices.

3. **Open your browser:**
   ```
   http://127.0.0.1:5000
   ```

4. **Use the web interface:**
   - Upload a PDF file
   - Select a voice (click play buttons to preview)
   - Adjust section focus word counts (optional)
   - Enable abstract/introduction if desired
   - View live cost estimates
   - Click "Generate Audio Review"
   - Download your generated audio file

### Command Line Usage

**Basic Usage:**
```bash
python podcast_gen.py path/to/paper.pdf
```

This will:
1. Extract text from the PDF
2. Generate a detailed review using DeepInfra DeepSeek-V3.2-Exp
3. Convert the review to audio using DeepInfra Kokoro-82M
4. Save as `summary_audio.mp3` (or paper title if extracted)

**Custom Output File:**
```bash
python podcast_gen.py paper.pdf --output my_summary.mp3
```

**Voice Selection:**
```bash
python podcast_gen.py paper.pdf --voice af_heart
```

Available voices: `af_heart`, `af_sky`, `af_nicole`

**Provide API Key via Command Line:**
```bash
python podcast_gen.py paper.pdf --api-key your_deepinfra_api_key_here
```

## Output

The application generates an MP3 audio file containing a systematic, narrated review. The review is optimized for audio playback with:
- Paper title and abstract introduction (optional)
- Natural, conversational language with smooth transitions
- Clear structure with section markers and natural phrases
- Comprehensive length (customizable, typically 10,000+ words, 60+ minutes of audio)
- High-quality audio (Kokoro-82M model)
- Detailed coverage of all paper sections including figures and tables
- Systematic review format optimized for listener comprehension

## Requirements

- Python 3.7+
- DeepInfra API key (requires account with credits)
- Internet connection (for API calls)
- pydub (for merging audio chunks if summary is long)
  - Note: pydub requires ffmpeg for MP3 support. Install ffmpeg separately:
    - Windows: Download from https://ffmpeg.org/download.html or use `choco install ffmpeg`
    - Mac: `brew install ffmpeg`
    - Linux: `sudo apt install ffmpeg` or `sudo yum install ffmpeg`

## Cost Considerations

API usage costs (with optimizations):
- **DeepSeek-V3.2-Exp (DeepInfra)**: $0.21 per 1M input tokens, $0.32 per 1M output tokens (47% cheaper than GPT-4o-mini output!)
- **Kokoro-82M (DeepInfra)**: $0.62 per 1M characters (24x cheaper than OpenAI TTS!)

For a typical 10,000-word review (60+ minutes of audio):
- Review generation: ~$0.03-0.06 (with section parsing and compression optimizations)
- Audio generation: ~$0.006-0.014 (22,500 characters)
- **Total: ~$0.04-0.07 per PDF** (down from ~$1.34 with OpenAI TTS + GPT-4o-mini)

The web UI provides live cost estimation that updates as you adjust section focus settings.

## Troubleshooting

**"PDF file not found"**
- Ensure the PDF path is correct
- Use absolute paths if relative paths don't work

**"No text could be extracted from the PDF"**
- The PDF may be encrypted or contain only images
- Try a different PDF or use OCR software first

**"DeepInfra API key not found"**
- Ensure your `.env` file is in the same directory as the script
- Check that the API key is correctly formatted (no extra spaces)
- Verify your API key is valid at DeepInfra dashboard

**"Failed to generate detailed review"**
- Check your internet connection
- Verify your DeepInfra API key is valid and has credits remaining
- The PDF text may be too long; the script limits input to 200,000 characters

**"Failed to convert text to speech"**
- Check your internet connection
- Verify your DeepInfra API key is correct
- Ensure you have sufficient DeepInfra credits
- Check that the review text is not empty
- If you see "No audio data found", the API response format may have changed - check the debug output

## License

This project is provided as-is for educational and personal use.
