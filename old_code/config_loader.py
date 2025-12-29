#!/usr/bin/env python3
"""
Configuration Loader for Pipeline

Loads and validates YAML configuration files for the PDF to audio review pipeline.
"""

import os
import yaml
from typing import Dict, Any, Optional


class ConfigError(Exception):
    """Exception raised for configuration errors."""
    pass


def load_config(config_path: str = "pipeline_config.yaml") -> Dict[str, Any]:
    """
    Load and validate pipeline configuration from YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing the configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ConfigError: If configuration is invalid
        yaml.YAMLError: If YAML file is malformed
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError(f"Error parsing YAML file: {e}")
    
    if not isinstance(config, dict):
        raise ConfigError("Configuration file must contain a dictionary")
    
    # Validate required sections
    required_sections = ['pipeline', 'models', 'parallelization', 'sections', 'output']
    for section in required_sections:
        if section not in config:
            raise ConfigError(f"Missing required configuration section: {section}")
    
    # Validate pipeline steps
    if 'steps' not in config['pipeline']:
        raise ConfigError("Pipeline configuration must contain 'steps'")
    
    # Validate models
    required_models = ['title_extraction', 'text_generation', 'text_to_speech']
    for model in required_models:
        if model not in config['models']:
            raise ConfigError(f"Missing required model configuration: {model}")
    
    # Validate parallelization
    if 'enabled' not in config['parallelization']:
        raise ConfigError("Parallelization configuration must contain 'enabled'")
    
    # Validate sections
    if 'word_counts' not in config['sections']:
        raise ConfigError("Sections configuration must contain 'word_counts'")
    
    # Validate output
    if 'directory' not in config['output']:
        raise ConfigError("Output configuration must contain 'directory'")
    
    return config


def get_step_config(config: Dict[str, Any], step_name: str) -> Optional[Dict[str, Any]]:
    """
    Get configuration for a specific pipeline step.
    
    Args:
        config: Full configuration dictionary
        step_name: Name of the step to get config for
        
    Returns:
        Step configuration dictionary, or None if step not found
    """
    if 'steps' not in config.get('pipeline', {}):
        return None
    
    for step in config['pipeline']['steps']:
        if step.get('name') == step_name:
            return step
    
    return None


def is_step_enabled(config: Dict[str, Any], step_name: str) -> bool:
    """
    Check if a pipeline step is enabled.
    
    Args:
        config: Full configuration dictionary
        step_name: Name of the step to check
        
    Returns:
        True if step is enabled, False otherwise
    """
    step_config = get_step_config(config, step_name)
    if step_config is None:
        return False
    return step_config.get('enabled', True)


def get_model_config(config: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    """
    Get configuration for a specific model type.
    
    Args:
        config: Full configuration dictionary
        model_type: Type of model (e.g., 'text_generation', 'text_to_speech')
        
    Returns:
        Model configuration dictionary
        
    Raises:
        ConfigError: If model configuration not found
    """
    if 'models' not in config:
        raise ConfigError("Configuration does not contain 'models' section")
    
    if model_type not in config['models']:
        raise ConfigError(f"Model configuration not found: {model_type}")
    
    return config['models'][model_type]


def get_setting(config: Dict[str, Any], path: str, default: Any = None) -> Any:
    """
    Get a nested configuration setting using dot notation.
    
    Args:
        config: Full configuration dictionary
        path: Dot-separated path (e.g., 'pipeline.steps.compress_text.settings.max_chars')
        default: Default value if setting not found
        
    Returns:
        Configuration value or default
    """
    keys = path.split('.')
    value = config
    
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    
    return value


def load_processing_config(config_path: str = "processing_config.yaml") -> Dict[str, Any]:
    """
    Load and validate processing configuration for hierarchical pipeline.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing the processing configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ConfigError: If configuration is invalid
        yaml.YAMLError: If YAML file is malformed
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError(f"Error parsing YAML file: {e}")
    
    if not isinstance(config, dict):
        raise ConfigError("Configuration file must contain a dictionary")
    
    # Validate required sections for processing config
    required_sections = ['processing', 'word_allocation', 'hierarchy']
    for section in required_sections:
        if section not in config:
            raise ConfigError(f"Missing required configuration section: {section}")
    
    # Validate processing settings
    processing = config['processing']
    if 'total_script_target' not in processing:
        raise ConfigError("Processing configuration must contain 'total_script_target'")
    if 'detail_level' not in processing:
        raise ConfigError("Processing configuration must contain 'detail_level'")
    
    # Validate word allocation
    word_alloc = config['word_allocation']
    if 'executive_narrative_percent' not in word_alloc:
        raise ConfigError("Word allocation must contain 'executive_narrative_percent'")
    
    # Validate hierarchy
    hierarchy = config['hierarchy']
    if 'min_node_size' not in hierarchy:
        raise ConfigError("Hierarchy configuration must contain 'min_node_size'")
    if 'max_depth' not in hierarchy:
        raise ConfigError("Hierarchy configuration must contain 'max_depth'")
    
    return config

