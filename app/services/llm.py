import httpx

from app.config import settings


class OllamaError(Exception):
    """Base exception for LLM communication errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the LLM service cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an LLM generation request times out."""


class OllamaClient:
    """
    HTTP client for generating answers using local Ollama or an
    OpenAI-compatible cloud endpoint (e.g. Groq, OpenAI, OpenRouter).
    Supports both synchronous and asynchronous generation.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        provider: str | None = None,
        api_key: str | None = None,
    ):
        self.provider = (provider or settings.LLM_PROVIDER).lower()
        self.api_key = api_key if api_key is not None else settings.LLM_API_KEY
        if self.provider == "openai_compatible":
            self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
            self.model = model or settings.LLM_MODEL
        else:
            self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
            self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout

    def _build_request(self, prompt: str) -> tuple[str, dict, dict]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        if self.provider == "openai_compatible":
            if not self.api_key:
                raise OllamaConnectionError(
                    "LLM_API_KEY is not configured for openai_compatible provider."
                )
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            }
            return url, headers, payload

        url = f"{self.base_url}/api/generate"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
            },
        }
        return url, headers, payload

    def _parse_response(self, response: httpx.Response) -> str:
        data = response.json()
        if self.provider == "openai_compatible":
            choices = data.get("choices") or []
            content = (
                choices[0].get("message", {}).get("content", "")
                if choices
                else ""
            )
            answer = content.strip()
        else:
            answer = (data.get("response") or "").strip()

        if not answer:
            raise OllamaError("LLM returned an empty response.")

        return answer

    def generate(self, prompt: str) -> str:
        """
        Sends a prompt synchronously and returns the generated text.
        """

        url, headers, payload = self._build_request(prompt)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"LLM request timed out after {self.timeout}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to LLM at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"LLM returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Failed to communicate with LLM: {exc}"
            ) from exc

        return self._parse_response(response)

    async def agenerate(self, prompt: str) -> str:
        """
        Sends a prompt asynchronously and returns the generated text.
        """

        url, headers, payload = self._build_request(prompt)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"LLM request timed out after {self.timeout}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to LLM at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"LLM returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Failed to communicate with LLM: {exc}"
            ) from exc

        return self._parse_response(response)
