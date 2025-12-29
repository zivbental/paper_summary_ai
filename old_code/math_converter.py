#!/usr/bin/env python3
"""
Math-to-Speech Converter

Converts mathematical notation to plain English speech suitable for audio narration.
"""

import re
from typing import Optional


def convert_math_to_speech(text: str, config: Optional[dict] = None) -> str:
    """
    Convert mathematical notation in text to plain English speech.
    
    Args:
        text: Text containing mathematical notation
        config: Optional configuration with math conversion settings
        
    Returns:
        Text with math notation converted to speech
    """
    if not config or not config.get('math_conversion', {}).get('enabled', True):
        return text
    
    verbose_math = True
    if config:
        verbose_math = config.get('math_conversion', {}).get('verbose_math', True)
    
    converted = text
    
    # Greek letters
    greek_map = {
        r'\balpha\b': 'alpha',
        r'\bbeta\b': 'beta',
        r'\bgamma\b': 'gamma',
        r'\bdelta\b': 'delta',
        r'\bepsilon\b': 'epsilon',
        r'\btheta\b': 'theta',
        r'\blambda\b': 'lambda',
        r'\bmu\b': 'mu',
        r'\bpi\b': 'pi',
        r'\bsigma\b': 'sigma',
        r'\bphi\b': 'phi',
        r'\bpsi\b': 'psi',
        r'\bomega\b': 'omega',
        r'\bAlpha\b': 'Alpha',
        r'\bBeta\b': 'Beta',
        r'\bGamma\b': 'Gamma',
        r'\bDelta\b': 'Delta',
        r'\bTheta\b': 'Theta',
        r'\bLambda\b': 'Lambda',
        r'\bPi\b': 'Pi',
        r'\bSigma\b': 'Sigma',
        r'\bPhi\b': 'Phi',
        r'\bPsi\b': 'Psi',
        r'\bOmega\b': 'Omega'
    }
    
    for pattern, replacement in greek_map.items():
        converted = re.sub(pattern, replacement, converted, flags=re.IGNORECASE)
    
    # Comparison operators
    comparison_map = {
        r'<=': 'less than or equal to',
        r'>=': 'greater than or equal to',
        r'<': 'less than',
        r'>': 'greater than',
        r'!=': 'not equal to',
        r'=': 'equals',
        r'==': 'is equal to',
        r'≈': 'approximately equals',
        r'≠': 'not equal to',
        r'≤': 'less than or equal to',
        r'≥': 'greater than or equal to'
    }
    
    for pattern, replacement in comparison_map.items():
        # Replace with spaces around for natural speech
        converted = re.sub(re.escape(pattern), f' {replacement} ', converted)
    
    # Mathematical operators
    operator_map = {
        r'\+': 'plus',
        r'-': 'minus',
        r'\*': 'times',
        r'/': 'divided by',
        r'×': 'times',
        r'÷': 'divided by',
        r'±': 'plus or minus',
        r'∑': 'sum of',
        r'∏': 'product of',
        r'√': 'square root of',
        r'∫': 'integral of',
        r'∂': 'partial derivative of',
        r'∇': 'gradient of'
    }
    
    for pattern, replacement in operator_map.items():
        converted = re.sub(pattern, f' {replacement} ', converted)
    
    # Subscripts and superscripts (LaTeX style)
    # x_1 → x sub 1
    converted = re.sub(r'([a-zA-Zα-ωΑ-Ω])_(\d+)', r'\1 sub \2', converted)
    # x^2 → x squared
    converted = re.sub(r'([a-zA-Zα-ωΑ-Ω])\^2\b', r'\1 squared', converted)
    # x^3 → x cubed
    converted = re.sub(r'([a-zA-Zα-ωΑ-Ω])\^3\b', r'\1 cubed', converted)
    # x^n → x to the power of n
    converted = re.sub(r'([a-zA-Zα-ωΑ-Ω])\^(\d+)', r'\1 to the power of \2', converted)
    
    # Fractions: (a/b) → a divided by b
    converted = re.sub(r'\(([^)]+)/([^)]+)\)', r'\1 divided by \2', converted)
    
    # Scientific notation: 1.5e-3 → 1.5 times 10 to the power of negative 3
    converted = re.sub(r'(\d+\.?\d*)\s*[eE]\s*([+-]?\d+)', 
                       lambda m: f"{m.group(1)} times 10 to the power of {convert_sign(m.group(2))}", 
                       converted)
    
    # Clean up multiple spaces
    converted = re.sub(r'\s+', ' ', converted)
    converted = converted.strip()
    
    return converted


def convert_sign(number_str: str) -> str:
    """Convert signed number to spoken form."""
    if number_str.startswith('+'):
        return number_str[1:]
    elif number_str.startswith('-'):
        return f"negative {number_str[1:]}"
    return number_str


def process_latex_math(text: str) -> str:
    """
    Process LaTeX math notation (e.g., $x^2 + y^2$ or \[...\]).
    
    Args:
        text: Text potentially containing LaTeX math
        
    Returns:
        Text with LaTeX math converted to speech
    """
    # Inline math: $...$ or \(...\)
    inline_pattern = r'\$(.+?)\$|\\\((.+?)\\\)'
    
    def replace_inline(match):
        math_content = match.group(1) or match.group(2)
        return convert_math_to_speech(math_content, {'math_conversion': {'enabled': True}})
    
    converted = re.sub(inline_pattern, replace_inline, text)
    
    # Display math: \[...\] or $$...$$
    display_pattern = r'\$\$(.+?)\$\$|\\\[(.+?)\\\]'
    
    def replace_display(match):
        math_content = match.group(1) or match.group(2)
        spoken = convert_math_to_speech(math_content, {'math_conversion': {'enabled': True}})
        return f"The equation: {spoken}"
    
    converted = re.sub(display_pattern, replace_display, converted, flags=re.DOTALL)
    
    return converted

