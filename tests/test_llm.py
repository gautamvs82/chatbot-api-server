from unittest.mock import MagicMock

import pytest

from chatbot.llm import LlmDeadline, LlmSettings as RealLlmSettings, create_llm, log_token_usage


def LlmSettings(**settings):
    # Leaves out the developer's .env, so the defaults are the code's
    return RealLlmSettings(_env_file=None, **settings)


def test_ollama_gets_the_context_window_reply_cap_and_timeout(monkeypatch):
    # The real client checks the model with a call to Ollama when it's created
    chat_ollama = MagicMock()
    monkeypatch.setattr("langchain_ollama.ChatOllama", chat_ollama)
    settings = LlmSettings(base_url="http://gpu-box:11434", context_tokens=8192, max_output_tokens=500,
                           timeout_seconds=30)
    create_llm(settings)
    kwargs = chat_ollama.call_args.kwargs
    assert kwargs["base_url"] == "http://gpu-box:11434"
    assert kwargs["num_ctx"] == 8192
    assert kwargs["num_predict"] == 500
    assert kwargs["client_kwargs"] == {"timeout": 30}
    assert kwargs["temperature"] == 0.0


def test_a_shorter_reply_cap_keeps_the_same_context_window(monkeypatch):
    # A different window would make Ollama reload the model
    chat_ollama = MagicMock()
    monkeypatch.setattr("langchain_ollama.ChatOllama", chat_ollama)
    create_llm(LlmSettings(context_tokens=4096), max_output_tokens=1)
    assert chat_ollama.call_args.kwargs["num_predict"] == 1
    assert chat_ollama.call_args.kwargs["num_ctx"] == 4096


def test_an_openai_compatible_server_gets_the_url_model_and_limits():
    llm = create_llm(LlmSettings(provider="openai", base_url="http://vllm:8000/v1", model="meta-llama/Llama-3.2-3B-Instruct",
                                 max_output_tokens=500, timeout_seconds=30))
    assert llm.openai_api_base == "http://vllm:8000/v1"
    assert llm.model_name == "meta-llama/Llama-3.2-3B-Instruct"
    assert llm.max_tokens == 500
    assert llm.request_timeout == 30
    # A retry after a timeout would double the wait
    assert llm.max_retries == 0


def test_token_usage_is_logged(capsys):
    log_token_usage({"llama3.2:3b": {"input_tokens": 3200, "output_tokens": 250}}, LlmSettings())
    output = capsys.readouterr().out
    assert "prompt 3200, reply 250" in output
    assert "WARNING" not in output


def test_a_prompt_near_the_context_window_is_warned_about(capsys):
    log_token_usage({"llama3.2:3b": {"input_tokens": 3700, "output_tokens": 300}}, LlmSettings(context_tokens=4096))
    assert "Ollama may have dropped part of the prompt" in capsys.readouterr().out


def test_an_openai_compatible_server_is_not_warned_about_the_context_window(capsys):
    # vLLM rejects a prompt that doesn't fit instead of dropping part of it
    log_token_usage({"model": {"input_tokens": 3700, "output_tokens": 300}}, LlmSettings(provider="openai"))
    assert "WARNING" not in capsys.readouterr().out


def test_a_reply_that_reached_the_cap_is_warned_about(capsys):
    log_token_usage({"llama3.2:3b": {"input_tokens": 3000, "output_tokens": 600}}, LlmSettings(max_output_tokens=600))
    assert "was cut off" in capsys.readouterr().out


def test_nothing_is_logged_without_usage(capsys):
    # A call that failed before the model replied has no usage
    log_token_usage({}, LlmSettings())
    assert capsys.readouterr().out == ""


def test_the_deadline_lets_tokens_through_until_it_passes(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("chatbot.llm.time.monotonic", lambda: now[0])
    deadline = LlmDeadline(60)
    now[0] = 159.0
    deadline.on_llm_new_token("token")
    now[0] = 161.0
    with pytest.raises(TimeoutError, match="still replying after 60s"):
        deadline.on_llm_new_token("token")


def test_the_deadline_is_raised_to_the_caller():
    # LangChain only logs errors from callbacks that don't ask for them to be raised
    assert LlmDeadline.raise_error
