"""CLI interface for Paper Summary AI."""

import os
import sys
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.text import Text

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pdf_extractor import PDFExtractor
from src.text_processor import TextProcessor
from src.section_identifier import SectionIdentifier
from src.config import ConfigLoader, SummaryConfig
from src.summarizer import SectionSummarizer
from src.review_assembler import ReviewAssembler
from src.deepseek_client import DeepSeekClient
from src.audio_generator import text_to_speech


console = Console()


@click.command()
@click.argument('pdf_path', type=click.Path(exists=True))
@click.option('--config', '-c', type=click.Path(exists=True), help='Path to YAML config file')
@click.option('--length', type=click.Choice(['short', 'medium', 'long', 'comprehensive']), 
              help='Override summary length')
@click.option('--focus', type=click.Choice(['overview', 'methodology', 'results', 'custom']),
              help='Override focus area')
@click.option('--output', '-o', type=click.Path(), help='Output file path')
@click.option('--target-words', type=int, help='Override target word count')
@click.option('--no-audio-formatting', is_flag=True, help='Disable audio formatting')
@click.option('--verbose', '-v', is_flag=True, help='Show detailed progress')
def main(pdf_path, config, length, focus, output, target_words, no_audio_formatting, verbose):
    """
    Generate comprehensive audio-friendly summaries of research papers.
    
    PDF_PATH: Path to the PDF file to summarize
    """
    try:
        # Initialize console
        if verbose:
            console.print("[bold blue]Paper Summary AI[/bold blue]")
            console.print(f"Processing: {pdf_path}\n")
        
        # Build overrides from CLI args
        overrides = {}
        if length:
            overrides['summary.length'] = length
        if focus:
            overrides['summary.focus'] = focus
        if target_words:
            overrides['summary.target_words'] = target_words
        if no_audio_formatting:
            overrides['audio_formatting.enabled'] = False
        
        # Load configuration
        if verbose:
            console.print("[yellow]Loading configuration...[/yellow]")
        
        config_loader = ConfigLoader()
        summary_config = config_loader.load_config(config_path=config, overrides=overrides)
        
        # Check API key
        if not summary_config.api_key:
            console.print("[bold red]Error:[/bold red] API key not found. Set DEEPINFRA_API_KEY environment variable.")
            sys.exit(1)
        
        # Determine output paths - create folder per PDF
        pdf_name = Path(pdf_path).stem
        if not output:
            # Create folder: output/{pdf_name}/
            output_folder = Path("output") / pdf_name
            output_folder.mkdir(parents=True, exist_ok=True)
            text_output = output_folder / f"{pdf_name}_summary.txt"
        else:
            # If custom output path provided, use its parent as folder
            output = Path(output)
            output_folder = output.parent
            output_folder.mkdir(parents=True, exist_ok=True)
            text_output = output
        
        # Process PDF
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=not verbose
        ) as progress:
            
            # Step 1: Extract PDF
            task1 = progress.add_task("Extracting PDF text...", total=None)
            pdf_extractor = PDFExtractor()
            pdf_data = pdf_extractor.extract_with_structure(pdf_path)
            
            # Extract paper title from metadata or text
            paper_title = None
            if pdf_data.get('metadata'):
                paper_title = pdf_data['metadata'].get('title', '')
            # If no title in metadata, try to extract from first page
            if not paper_title or paper_title.strip() == '':
                # Try to get title from first few lines of text
                first_page_text = pdf_data['full_text'].split('\n')[:10]
                for line in first_page_text:
                    line = line.strip()
                    if line and len(line) > 10 and len(line) < 200:
                        # Likely a title - take the first substantial line
                        paper_title = line
                        break
            
            progress.update(task1, completed=True)
            
            if verbose:
                console.print(f"[green]✓[/green] Extracted {pdf_data['total_pages']} pages, "
                            f"{pdf_data['total_chars']} characters")
            
            # Step 2: Process text
            task2 = progress.add_task("Processing text...", total=None)
            text_processor = TextProcessor()
            cleaned_text = text_processor.clean_text(pdf_data['full_text'])
            progress.update(task2, completed=True)
            
            if verbose:
                console.print(f"[green]✓[/green] Text cleaned and normalized")
            
            # Step 3: Identify sections
            task3 = progress.add_task("Identifying paper sections...", total=None)
            section_identifier = SectionIdentifier()
            sections = section_identifier.identify_sections(cleaned_text, pdf_data.get('pages'))
            progress.update(task3, completed=True)
            
            if verbose:
                console.print(f"[green]✓[/green] Identified {len(sections)} sections:")
                for section in sections:
                    console.print(f"  - {section.name}")
            
            # Step 4: Initialize summarizer
            task4 = progress.add_task("Initializing summarizer...", total=None)
            summarizer = SectionSummarizer(summary_config)
            progress.update(task4, completed=True)
            
            # Step 5: Summarize sections in parallel
            section_summaries = {}
            sections_to_summarize = [s for s in sections if summarizer.should_summarize_section(s.name)]
            total_sections = len(sections_to_summarize)
            
            def summarize_section_wrapper(section):
                """Wrapper function for parallel execution with its own client instance."""
                try:
                    # Create a new summarizer instance for this thread to ensure thread safety
                    thread_summarizer = SectionSummarizer(summary_config)
                    summary = thread_summarizer.summarize_section(
                        section=section,
                        full_paper_context=cleaned_text
                    )
                    return section.name, summary, None
                except Exception as e:
                    return section.name, None, e
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console
            ) as section_progress:
                
                section_task = section_progress.add_task(
                    f"Summarizing {total_sections} sections in parallel...", 
                    total=total_sections
                )
                
                # Use ThreadPoolExecutor for parallel API calls
                # Limit to max 5 concurrent requests to avoid rate limits
                max_workers = min(5, total_sections)
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all tasks
                    future_to_section = {
                        executor.submit(summarize_section_wrapper, section): section
                        for section in sections_to_summarize
                    }
                    
                    # Process completed tasks as they finish
                    for future in as_completed(future_to_section):
                        section = future_to_section[future]
                        section_progress.update(
                            section_task,
                            description=f"Summarizing sections... ({len(section_summaries)}/{total_sections} done)"
                        )
                        
                        try:
                            section_name, summary, error = future.result()
                            
                            if error:
                                console.print(f"[bold red]Error[/bold red] summarizing {section_name}: {error}")
                                if verbose:
                                    import traceback
                                    console.print(traceback.format_exc())
                                continue
                            
                            if summary:
                                section_summaries[section_name] = summary
                                
                                # Verify word count
                                word_count = len(summary.split())
                                target_words = summarizer._get_target_words(section_name)
                                min_words = int(target_words * 0.9)
                                max_words = int(target_words * 1.1)
                                
                                # Check if word count is within acceptable range
                                if word_count < min_words:
                                    console.print(f"  [yellow]⚠[/yellow] {section_name}: {word_count} words (target: {target_words}, minimum: {min_words})")
                                elif word_count > max_words:
                                    console.print(f"  [yellow]⚠[/yellow] {section_name}: {word_count} words (target: {target_words}, maximum: {max_words})")
                                else:
                                    console.print(f"  [green]✓[/green] {section_name}: {word_count} words (target: {target_words})")
                                
                                if verbose:
                                    console.print(f"    Target range: {min_words}-{max_words} words")
                        
                        except Exception as e:
                            console.print(f"[bold red]Error[/bold red] processing {section.name}: {e}")
                            if verbose:
                                import traceback
                                console.print(traceback.format_exc())
                        
                        section_progress.advance(section_task)
            
            # Step 6: Assemble review
            task6 = progress.add_task("Assembling final review...", total=None)
            assembler = ReviewAssembler(summary_config)
            final_review = assembler.assemble_review(section_summaries, paper_title=paper_title)
            progress.update(task6, completed=True)
            
            if verbose:
                console.print(f"[green]✓[/green] Review assembled")
            
            # Step 7: Save text output
            task7 = progress.add_task("Saving text output...", total=None)
            with open(text_output, 'w', encoding='utf-8') as f:
                f.write(final_review)
            progress.update(task7, completed=True)
            
            if verbose:
                console.print(f"[green]✓[/green] Text saved to {text_output}")
            
            # Step 8: Generate audio file (if enabled)
            audio_output = None
            if summary_config.audio_generation_enabled:
                task8 = progress.add_task("Generating audio file...", total=None)
                try:
                    # Determine audio file path
                    audio_format = summary_config.audio_output_format
                    audio_output = output_folder / f"{pdf_name}_summary.{audio_format}"
                    
                    if verbose:
                        console.print(f"[yellow]Generating audio using {summary_config.tts_model}...[/yellow]")
                    
                    # Generate audio (pass console for visible progress)
                    text_to_speech(
                        text=final_review,
                        output_path=str(audio_output),
                        config=summary_config,
                        console=console
                    )
                    progress.update(task8, completed=True)
                    
                    if verbose:
                        file_size = audio_output.stat().st_size / (1024 * 1024)  # MB
                        console.print(f"[green]✓[/green] Audio saved to {audio_output} ({file_size:.2f} MB)")
                except Exception as e:
                    progress.update(task8, completed=True)
                    console.print(f"[yellow]⚠[/yellow] Audio generation failed: {e}")
                    console.print("  Text summary was saved successfully.")
                    if verbose:
                        import traceback
                        console.print(traceback.format_exc())
        
        # Display summary
        word_count = len(final_review.split())
        console.print("\n[bold green]Summary generated successfully![/bold green]")
        console.print(f"Output folder: {output_folder}")
        console.print(f"Text file: {text_output.name}")
        if audio_output and audio_output.exists():
            console.print(f"Audio file: {audio_output.name}")
        console.print(f"Word count: {word_count}")
        
        # Estimate cost
        try:
            client = DeepSeekClient(
                api_key=summary_config.api_key,
                base_url=summary_config.base_url,
                model_name=summary_config.model_name
            )
            input_tokens = client.estimate_tokens(cleaned_text)
            output_tokens = client.estimate_tokens(final_review)
            cost = client.estimate_cost(input_tokens, output_tokens)
            console.print(f"Estimated cost: ${cost:.4f}")
        except:
            pass
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        if verbose:
            import traceback
            console.print(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()

