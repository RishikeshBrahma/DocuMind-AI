"""Groq API client for LLM interactions."""
from groq import Groq
from loguru import logger


class GroqClient:
    """Client for interacting with the Groq API."""

    def __init__(self, api_key: str, model: str = "llama-3.1-70b-versatile"):
        self.client = Groq(api_key=api_key)
        self.model = model

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> str:
        """Send a completion request to Groq.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.

        Returns:
            The LLM response text.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            result = response.choices[0].message.content
            logger.debug(f"Groq response: {len(result)} chars")
            return result
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            raise

    async def complete_json(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> str:
        """Send a completion request expecting JSON output."""
        json_system = (
            system_prompt
            + "\n\nYou MUST respond with valid JSON only. No additional text."
        )
        return await self.complete(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature,
        )
