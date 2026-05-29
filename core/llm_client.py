"""Client for Ollama local LLM server."""

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class LLMClient:
    """Talks to a local Ollama instance for LLM inference."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, model: str = "llama3.2"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def check_connection(self) -> bool:
        """Return True if Ollama is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return list of available model names from Ollama."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = resp.json().get("models", [])
            return [m["name"] for m in models]
        except requests.RequestException:
            return []

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        """Send a prompt to Ollama and return the generated text."""
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    def build_rag_prompt(self, query: str, context_chunks: list[dict]) -> str:
        """Construct a RAG prompt from retrieved chunks."""
        context_text = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
        )

        return f"""Use the following document excerpts to answer the question.
If the documents do not contain enough information to answer, say so clearly.

DOCUMENTS:
{context_text}

QUESTION: {query}

ANSWER:"""
