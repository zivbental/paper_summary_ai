"""Configuration management with YAML support."""

import os
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class SectionConfig:
    """Configuration for a single section."""
    enabled: bool = True
    target_words: int = 500


@dataclass
class SummaryConfig:
    """Main configuration class for summary generation."""
    # Summary settings
    length: str = "comprehensive"  # short, medium, long, comprehensive
    target_words: int = 8000
    detail_level: str = "detailed"  # high-level, balanced, detailed
    focus: str = "overview"  # overview, methodology, results, custom
    custom_focus_areas: list = field(default_factory=list)
    
    # Section configurations
    sections: Dict[str, SectionConfig] = field(default_factory=dict)
    
    # Model settings
    provider: str = "deepinfra"
    model_name: str = "deepseek-ai/DeepSeek-V3.2-Exp"
    base_url: str = "https://api.deepinfra.com/v1/openai"
    temperature: float = 0.3
    max_tokens_per_section: int = 8000
    context_window: int = 160000
    
    # Processing settings
    chunking_strategy: str = "section-based"
    include_full_context: bool = True
    synthesis_pass: bool = True
    
    # Audio formatting settings
    audio_formatting_enabled: bool = True
    number_format: str = "spoken"  # spoken or numeric
    pause_markers: bool = True
    section_transitions: bool = True
    
    # Audio generation settings
    audio_generation_enabled: bool = True
    tts_model: str = "hexgrad/Kokoro-82M"
    tts_voice: str = "af_heart"  # Options: af_heart, af_sky, af_nicole
    audio_output_format: str = "mp3"  # mp3 or wav
    tts_chunk_size: int = 400  # Max characters per TTS chunk
    tts_max_workers: int = 10  # Parallel chunk generation
    
    # API key (loaded from environment)
    api_key: Optional[str] = None


class ConfigLoader:
    """Load and manage YAML configuration with validation."""
    
    def __init__(self, default_config_path: Optional[str] = None):
        """
        Initialize config loader.
        
        Args:
            default_config_path: Path to default config file
        """
        if default_config_path is None:
            # Default to config/default_config.yaml
            default_config_path = Path(__file__).parent.parent / "config" / "default_config.yaml"
        
        self.default_config_path = Path(default_config_path)
    
    def load_config(self, config_path: Optional[str] = None, 
                   overrides: Optional[Dict[str, Any]] = None) -> SummaryConfig:
        """
        Load configuration from multiple sources with priority:
        1. Default config file
        2. User config file (if provided)
        3. Environment variables
        4. Overrides (from CLI args)
        
        Args:
            config_path: Path to user config file (optional)
            overrides: Dictionary of override values (optional)
            
        Returns:
            SummaryConfig object
        """
        # Load default config
        default_config = self._load_yaml(self.default_config_path)
        
        # Load user config if provided
        user_config = {}
        if config_path:
            user_config_path = Path(config_path)
            if user_config_path.exists():
                user_config = self._load_yaml(user_config_path)
            else:
                raise FileNotFoundError(f"Config file not found: {config_path}")
        
        # Load from environment variables
        env_config = self._load_from_env()
        
        # Merge configs (priority: overrides > env > user > default)
        merged = self._merge_configs(default_config, user_config, env_config)
        
        if overrides:
            merged = self._apply_overrides(merged, overrides)
        
        # Validate and create SummaryConfig
        self._validate_config(merged)
        return self._create_config_object(merged)
    
    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        """Load YAML file."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            raise Exception(f"Failed to load config file {path}: {str(e)}")
    
    def _load_from_env(self) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        config = {}
        
        # API key
        api_key = os.getenv('DEEPINFRA_API_KEY')
        if api_key:
            config['api_key'] = api_key
        
        # Model settings
        if os.getenv('DEEPINFRA_MODEL'):
            config.setdefault('model', {})['model_name'] = os.getenv('DEEPINFRA_MODEL')
        
        if os.getenv('DEEPINFRA_BASE_URL'):
            config.setdefault('model', {})['base_url'] = os.getenv('DEEPINFRA_BASE_URL')
        
        return config
    
    def _merge_configs(self, *configs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge multiple config dictionaries."""
        merged = {}
        
        for config in configs:
            merged = self._deep_merge(merged, config)
        
        return merged
    
    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Deep merge two dictionaries."""
        result = base.copy()
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _apply_overrides(self, config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Apply override values to config."""
        for key, value in overrides.items():
            if '.' in key:
                # Handle nested keys (e.g., "summary.length")
                keys = key.split('.')
                current = config
                for k in keys[:-1]:
                    if k not in current:
                        current[k] = {}
                    current = current[k]
                current[keys[-1]] = value
            else:
                config[key] = value
        
        return config
    
    def _validate_config(self, config: Dict[str, Any]) -> bool:
        """Validate configuration values."""
        # Validate summary length
        valid_lengths = ['short', 'medium', 'long', 'comprehensive']
        if config.get('summary', {}).get('length') not in valid_lengths:
            raise ValueError(f"Invalid length. Must be one of: {valid_lengths}")
        
        # Validate detail level
        valid_detail_levels = ['high-level', 'balanced', 'detailed']
        if config.get('summary', {}).get('detail_level') not in valid_detail_levels:
            raise ValueError(f"Invalid detail_level. Must be one of: {valid_detail_levels}")
        
        # Validate focus
        valid_focuses = ['overview', 'methodology', 'results', 'custom']
        if config.get('summary', {}).get('focus') not in valid_focuses:
            raise ValueError(f"Invalid focus. Must be one of: {valid_focuses}")
        
        # Validate number format
        valid_number_formats = ['spoken', 'numeric']
        if config.get('audio_formatting', {}).get('number_format') not in valid_number_formats:
            raise ValueError(f"Invalid number_format. Must be one of: {valid_number_formats}")
        
        # Validate temperature
        temperature = config.get('model', {}).get('temperature', 0.3)
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")
        
        return True
    
    def _create_config_object(self, config: Dict[str, Any]) -> SummaryConfig:
        """Create SummaryConfig object from dictionary."""
        summary_cfg = config.get('summary', {})
        model_cfg = config.get('model', {})
        processing_cfg = config.get('processing', {})
        audio_cfg = config.get('audio_formatting', {})
        audio_gen_cfg = config.get('audio_generation', {})
        
        # Build section configs
        sections = {}
        section_configs = summary_cfg.get('sections', {})
        for section_name, section_data in section_configs.items():
            if isinstance(section_data, dict):
                sections[section_name] = SectionConfig(
                    enabled=section_data.get('enabled', True),
                    target_words=section_data.get('target_words', 500)
                )
            else:
                sections[section_name] = SectionConfig()
        
        return SummaryConfig(
            length=summary_cfg.get('length', 'comprehensive'),
            target_words=summary_cfg.get('target_words', 8000),
            detail_level=summary_cfg.get('detail_level', 'detailed'),
            focus=summary_cfg.get('focus', 'overview'),
            custom_focus_areas=summary_cfg.get('custom_focus_areas', []),
            sections=sections,
            provider=model_cfg.get('provider', 'deepinfra'),
            model_name=model_cfg.get('model_name', 'deepseek-ai/DeepSeek-V3.2-Exp'),
            base_url=model_cfg.get('base_url', 'https://api.deepinfra.com/v1/openai'),
            temperature=model_cfg.get('temperature', 0.3),
            max_tokens_per_section=model_cfg.get('max_tokens_per_section', 8000),
            context_window=model_cfg.get('context_window', 160000),
            chunking_strategy=processing_cfg.get('chunking_strategy', 'section-based'),
            include_full_context=processing_cfg.get('include_full_context', True),
            synthesis_pass=processing_cfg.get('synthesis_pass', True),
            audio_formatting_enabled=audio_cfg.get('enabled', True),
            number_format=audio_cfg.get('number_format', 'spoken'),
            pause_markers=audio_cfg.get('pause_markers', True),
            section_transitions=audio_cfg.get('section_transitions', True),
            audio_generation_enabled=audio_gen_cfg.get('enabled', True),
            tts_model=audio_gen_cfg.get('model', 'hexgrad/Kokoro-82M'),
            tts_voice=audio_gen_cfg.get('voice', 'af_heart'),
            audio_output_format=audio_gen_cfg.get('output_format', 'mp3'),
            tts_chunk_size=audio_gen_cfg.get('chunk_size_chars', 400),
            tts_max_workers=audio_gen_cfg.get('max_workers_tts', 10),
            api_key=config.get('api_key') or os.getenv('DEEPINFRA_API_KEY')
        )

