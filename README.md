# Paper Summary AI - Text Generation System

An AI-powered tool for generating comprehensive, audio-friendly summaries of research papers using DeepSeek-V3.2-Exp via DeepInfra API.

## Features

- **PDF Processing**: Extract and process text from PDF research papers
- **Section-by-Section Summarization**: Generate detailed summaries for each section of the paper
- **Audio-Friendly Formatting**: Optimize text for audio narration with natural language and pause markers
- **Configurable**: Customize summary length, focus areas, and detail levels via YAML configuration
- **Long-Form Summaries**: Generate comprehensive reviews (5000-10000+ words) suitable for audio conversion

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your DeepInfra API key:
```bash
# Create .env file (or set environment variable)
export DEEPINFRA_API_KEY=your_api_key_here
```

Get your API key from [DeepInfra](https://deepinfra.com)

## Quick Start

Basic usage:
```bash
python -m cli.main paper.pdf
```

With custom configuration:
```bash
python -m cli.main paper.pdf --config my_config.yaml
```

With CLI overrides:
```bash
python -m cli.main paper.pdf --length long --focus methodology
```

## Usage

### Command-Line Options

```
python -m cli.main [OPTIONS] PDF_PATH

Arguments:
  PDF_PATH  Path to the PDF file to summarize

Options:
  -c, --config PATH          Path to YAML config file
  --length [short|medium|long|comprehensive]
                             Override summary length
  --focus [overview|methodology|results|custom]
                             Override focus area
  -o, --output PATH          Output file path (default: output/{pdf_name}_summary.txt)
  --target-words INTEGER     Override target word count
  --no-audio-formatting      Disable audio formatting
  -v, --verbose              Show detailed progress
  --help                     Show this message and exit
```

### Examples

**Generate a comprehensive summary:**
```bash
python -m cli.main research_paper.pdf
```

**Generate a shorter, methodology-focused summary:**
```bash
python -m cli.main paper.pdf --length medium --focus methodology
```

**Use custom configuration file:**
```bash
python -m cli.main paper.pdf --config config/custom_config.yaml
```

**Specify output location:**
```bash
python -m cli.main paper.pdf --output summaries/my_summary.txt
```

**Verbose mode with progress details:**
```bash
python -m cli.main paper.pdf --verbose
```

## Configuration

### Default Configuration

The default configuration is in `config/default_config.yaml`. You can:

1. **Edit the default config** directly
2. **Create a custom config file** and use `--config` option
3. **Override settings** via CLI arguments
4. **Use environment variables** for API settings

### Configuration Structure

```yaml
summary:
  length: "comprehensive"  # short, medium, long, comprehensive
  target_words: 8000
  detail_level: "detailed"  # high-level, balanced, detailed
  focus: "overview"  # overview, methodology, results, custom
  custom_focus_areas: []
  
  sections:
    executive_summary:
      enabled: true
      target_words: 500
    introduction:
      enabled: true
      target_words: 800
    methodology:
      enabled: true
      target_words: 1500
    results:
      enabled: true
      target_words: 2000
    discussion:
      enabled: true
      target_words: 1500
    critical_analysis:
      enabled: true
      target_words: 1000
    conclusion:
      enabled: true
      target_words: 700

model:
  provider: "deepinfra"
  model_name: "deepseek-ai/DeepSeek-V3.2-Exp"
  base_url: "https://api.deepinfra.com/v1/openai"
  temperature: 0.3
  max_tokens_per_section: 8000
  context_window: 160000

processing:
  chunking_strategy: "section-based"
  include_full_context: true
  synthesis_pass: true

audio_formatting:
  enabled: true
  number_format: "spoken"  # spoken or numeric
  pause_markers: true
  section_transitions: true
```

### Configuration Priority

Settings are loaded in this order (later sources override earlier ones):

1. Default config file (`config/default_config.yaml`)
2. User config file (if `--config` specified)
3. Environment variables
4. CLI arguments (highest priority)

### Environment Variables

- `DEEPINFRA_API_KEY`: Your DeepInfra API key (required)
- `DEEPINFRA_MODEL`: Override model name
- `DEEPINFRA_BASE_URL`: Override API base URL

## How It Works

### Processing Pipeline

1. **PDF Extraction**: Extracts text from PDF using PyMuPDF
2. **Text Processing**: Cleans and normalizes extracted text
3. **Section Identification**: Identifies major sections (Introduction, Methods, Results, etc.)
4. **Section Summarization**: Generates detailed summary for each section using DeepSeek-V3.2-Exp
5. **Audio Formatting**: Formats text for audio narration
6. **Review Assembly**: Combines sections into final coherent review
7. **Synthesis Pass** (optional): Final pass to ensure coherence and consistency

### Audio-Friendly Formatting

The tool automatically formats text for audio narration:

- Converts complex notation to spoken descriptions
- Formats citations for audio (e.g., "Smith and colleagues' 2023 study")
- Adds pause markers for natural narration
- Removes LaTeX and complex formatting
- Ensures smooth transitions between sections
- Uses natural, conversational language

## Output

The generated summary is saved as a plain text file with:

- Clear section headers
- Audio-friendly formatting
- Natural flow for narration
- Proper punctuation and pauses
- Word count at the end

Default output location: `output/{pdf_name}_summary.txt`

## Cost Estimation

The tool estimates API costs based on:

- **Input tokens**: Paper text sent to the model
- **Output tokens**: Generated summary text

DeepSeek-V3.2-Exp pricing (approximate):
- Input: $0.21 per million tokens
- Output: $0.32 per million tokens

A typical 50-page paper generating an 8000-word summary costs approximately $0.03.

## Troubleshooting

### API Key Not Found

**Error**: `API key not found`

**Solution**: Set the `DEEPINFRA_API_KEY` environment variable:
```bash
export DEEPINFRA_API_KEY=your_api_key_here
```

Or create a `.env` file in the project root.

### PDF Extraction Fails

**Error**: `Failed to extract text from PDF`

**Solutions**:
- Ensure the PDF is not password-protected
- Check that the PDF contains extractable text (not just images)
- Try a different PDF to verify the tool works

### Section Identification Issues

If sections aren't identified correctly:
- The tool will fall back to page-based chunking
- You can manually adjust section targets in the config file
- Check the verbose output to see which sections were identified

### API Rate Limits

If you encounter rate limit errors:
- The tool automatically retries with exponential backoff
- Wait a few minutes and try again
- Consider using a different API key or account

## Project Structure

```
paper_summary_ai/
├── src/
│   ├── pdf_extractor.py          # PDF text extraction
│   ├── text_processor.py          # Text cleaning
│   ├── section_identifier.py     # Section identification
│   ├── config.py                 # Configuration management
│   ├── deepseek_client.py        # DeepInfra API client
│   ├── summarizer.py             # Section summarization
│   ├── audio_formatter.py        # Audio formatting
│   └── review_assembler.py       # Review assembly
├── cli/
│   └── main.py                   # CLI entry point
├── config/
│   └── default_config.yaml       # Default configuration
├── output/                        # Generated summaries
├── requirements.txt
└── README.md
```

## Dependencies

- **PyMuPDF**: PDF text extraction
- **PyYAML**: Configuration file parsing
- **OpenAI**: API client (compatible with DeepInfra)
- **python-dotenv**: Environment variable management
- **tiktoken**: Token counting (optional)
- **Click**: CLI framework
- **Rich**: Beautiful terminal output

## Limitations

- PDFs must contain extractable text (scanned images not supported)
- Very long papers may require multiple API calls
- Section identification relies on standard academic paper structure
- Audio formatting is optimized for English language

## Future Enhancements

- Support for multiple PDF formats
- Batch processing multiple papers
- Custom section templates
- Integration with TTS systems
- Web interface
- Support for other LLM providers

## License

[Add your license here]

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Support

For issues, questions, or suggestions, please open an issue on the repository.

