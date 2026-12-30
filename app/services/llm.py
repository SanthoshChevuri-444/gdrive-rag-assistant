import httpx

from app.config import settings


class OllamaError(Exception):
    """Base exception for Ollama LLM communication errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama service cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama generation request times out."""


class OllamaClient:
    """
    HTTP client for generating answers using a local Ollama instance.
    Supports both synchronous and asynchronous generation.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout

    def _build_request(self, prompt: str) -> tuple[str, dict]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
            },
        }
        return url, payload

    def _parse_response(self, response: httpx.Response) -> str:
        data = response.json()
        answer = (data.get("response") or "").strip()

        if not answer:
            raise OllamaError("Ollama returned an empty response.")

        return answer

    def generate(self, prompt: str) -> str:
        """
        Sends a prompt to Ollama synchronously and returns the generated text.
        """

        url, payload = self._build_request(prompt)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out after {self.timeout}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Failed to communicate with Ollama: {exc}"
            ) from exc

        return self._parse_response(response)

    async def agenerate(self, prompt: str) -> str:
        """
        Sends a prompt to Ollama asynchronously and returns the generated text.
        """

        url, payload = self._build_request(prompt)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out after {self.timeout}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Failed to communicate with Ollama: {exc}"
            ) from exc

        return self._parse_response(response)
