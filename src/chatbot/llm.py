"""Builds the chat model client from the LLM_* settings, for Ollama or any OpenAI-compatible server."""
import functools
import time
from typing import Literal, Optional

from langchain_core.callbacks import BaseCallbackHandler
from pydantic_settings import BaseSettings, SettingsConfigDict


class LlmSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LLM_", extra="ignore")

    # "ollama", or "openai" for an OpenAI-compatible server such as vLLM, SGLang, TGI or llama.cpp's llama-server
    provider: Literal["ollama", "openai"] = "ollama"
    model: str = "llama3.2:3b"
    # Defaults to Ollama's OLLAMA_HOST or http://localhost:11434. For "openai", the server's /v1 URL, such as
    # http://localhost:8000/v1 for vLLM.
    base_url: Optional[str] = None
    # Only for "openai". Self-hosted servers usually accept any value.
    api_key: str = "not-needed"
    # How long a call may take, including the time it waits in the server's queue. Keep it below
    # TURN_LOCK_SECONDS, so the message's turn ends before its lock expires. See LlmDeadline for how it's enforced.
    timeout_seconds: float = 60.0
    # Caps the reply, so a model that keeps generating can't hold the server for long. A reply is about 200 to 300
    # tokens.
    max_output_tokens: int = 600
    # Only for "ollama": the context window, prompt and reply together. Ollama silently drops part of a prompt that
    # doesn't fit. A bigger window takes more GPU memory, and if the model then doesn't fit, Ollama runs part of it on
    # the CPU, which is much slower. vLLM sets the window on the server (--max-model-len) and rejects a prompt that
    # doesn't fit instead.
    context_tokens: int = 4096
    # Only for "ollama": how long the model stays in memory after the last call
    keep_alive: str = "30m"
    # Loads the model and its system prompt when the server starts, so the first customer doesn't wait for it
    warm_up: bool = True


@functools.lru_cache(maxsize=1)
def get_llm_settings():
    return LlmSettings()


def create_llm(settings, max_output_tokens=None):
    max_output_tokens = max_output_tokens or settings.max_output_tokens
    if settings.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            temperature=0.0,
            max_tokens=max_output_tokens,
            timeout=settings.timeout_seconds,
            # A retry after a timeout would make the customer wait twice as long, and the turn has a fallback
            max_retries=0,
        )
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        temperature=0.0,
        # Checks the model exists, with a call to Ollama, so it's done once per process
        validate_model_on_init=True,
        keep_alive=settings.keep_alive,
        # Every call has to use the same window, or Ollama reloads the model
        num_ctx=settings.context_tokens,
        num_predict=max_output_tokens,
        # Limits the wait for the first token. Ollama streams the reply, and this timeout only applies between
        # chunks, so LlmDeadline limits the call as a whole.
        client_kwargs={"timeout": settings.timeout_seconds},
    )


class LlmDeadline(BaseCallbackHandler):
    """Ends an LLM call that is still generating its reply after timeout_seconds.

    Pass it in the call's callbacks. It raises on the first token after the deadline, which stops the stream and
    closes the connection, so Ollama stops generating too.
    """
    # LangChain only logs errors from callbacks, unless they ask for them to be raised
    raise_error = True

    def __init__(self, seconds):
        self.seconds = seconds
        self.deadline = time.monotonic() + seconds

    def on_llm_new_token(self, token, **kwargs):
        if time.monotonic() > self.deadline:
            raise TimeoutError(f"The LLM was still replying after {self.seconds:g}s")


def log_token_usage(usage_by_model, settings):
    """Logs a call's token counts, and warns when the prompt may not have fit in Ollama's context window."""
    for model, usage in usage_by_model.items():
        input_tokens, output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        print(f"LLM tokens for {model}: prompt {input_tokens}, reply {output_tokens}")
        if settings.provider == "ollama" and input_tokens + output_tokens >= settings.context_tokens * 0.95:
            print(f"WARNING: the prompt and reply used {input_tokens + output_tokens} of the "
                  f"{settings.context_tokens} token context window, so Ollama may have dropped part of the prompt. "
                  "Shorten the prompt, or raise LLM_CONTEXT_TOKENS if the GPU has the memory for it.")
        if output_tokens >= settings.max_output_tokens:
            print(f"WARNING: the reply reached LLM_MAX_OUTPUT_TOKENS ({settings.max_output_tokens}) and was cut off")
