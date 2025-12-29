"""DeepInfra API client for DeepSeek model integration."""

import time
import os
from typing import Optional
from openai import OpenAI
from openai._exceptions import APIError, RateLimitError, APIConnectionError


class DeepSeekClient:
    """API client wrapper for DeepInfra/DeepSeek."""
    
    def __init__(self, api_key: Optional[str] = None, base_url: str = None, 
                 model_name: str = None):
        """
        Initialize the DeepSeek client.
        
        Args:
            api_key: DeepInfra API key (defaults to DEEPINFRA_API_KEY env var)
            base_url: API base URL (defaults to DeepInfra endpoint)
            model_name: Model name to use
        """
        self.api_key = api_key or os.getenv('DEEPINFRA_API_KEY')
        if not self.api_key:
            raise ValueError("API key is required. Set DEEPINFRA_API_KEY environment variable or pass api_key parameter.")
        
        self.base_url = base_url or "https://api.deepinfra.com/v1/openai"
        self.model_name = model_name or "deepseek-ai/DeepSeek-V3.2-Exp"
        
        # Initialize OpenAI client (compatible with DeepInfra)
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def generate_summary(self, prompt: str, system_prompt: str = None, 
                        max_tokens: int = 8000, temperature: float = 0.3) -> str:
        """
        Generate summary using DeepSeek model.
        
        Args:
            prompt: User prompt with content to summarize
            system_prompt: System prompt (optional)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated text
        """
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        return self.generate_with_retry(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
    
    def generate_with_retry(self, messages: list, max_tokens: int = 8000,
                            temperature: float = 0.3, max_retries: int = 3,
                            retry_delay: float = 1.0) -> str:
        """
        Generate text with retry logic and exponential backoff.
        
        Args:
            messages: List of message dictionaries
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            max_retries: Maximum number of retry attempts
            retry_delay: Initial delay between retries (seconds)
            
        Returns:
            Generated text
            
        Raises:
            APIError: If all retries fail
        """
        last_error = None
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                # Extract generated text
                if response.choices and len(response.choices) > 0:
                    return response.choices[0].message.content
                else:
                    raise APIError("No response from API")
            
            except RateLimitError as e:
                last_error = e
                if attempt < max_retries - 1:
                    # Exponential backoff for rate limits
                    wait_time = retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise
            
            except APIConnectionError as e:
                last_error = e
                if attempt < max_retries - 1:
                    # Shorter delay for connection errors
                    wait_time = retry_delay * (1.5 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise
            
            except APIError as e:
                # For other API errors, check if retryable
                if attempt < max_retries - 1 and self._is_retryable_error(e):
                    last_error = e
                    wait_time = retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise
        
        # If we get here, all retries failed
        raise last_error or APIError("Failed to generate summary after retries")
    
    def _is_retryable_error(self, error: APIError) -> bool:
        """Check if an error is retryable."""
        # Retry on 5xx errors, but not on 4xx (client errors)
        if hasattr(error, 'status_code'):
            return error.status_code >= 500
        return True
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text (rough approximation).
        
        Args:
            text: Text to estimate
            
        Returns:
            Estimated token count
        """
        # Rough estimation: ~4 characters per token for English
        # This is approximate; for accurate counting, use tiktoken
        return len(text) // 4
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate API cost based on token usage.
        
        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            
        Returns:
            Estimated cost in USD
        """
        # DeepSeek-V3.2-Exp pricing (as of plan creation)
        # $0.21 per million input tokens
        # $0.32 per million output tokens
        input_cost = (input_tokens / 1_000_000) * 0.21
        output_cost = (output_tokens / 1_000_000) * 0.32
        return input_cost + output_cost

