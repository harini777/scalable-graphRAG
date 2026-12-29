import json
from unittest.mock import Mock

import pytest
import requests

from src.config import Settings
from src.llm import client as llm
from src.llm.client import LLMClient, LLMError


def response(status, body, **headers):
    reply = requests.Response()
    reply.status_code = status
    reply.headers.update(headers)
    reply._content = json.dumps(body).encode("utf-8")
    return reply


@pytest.fixture
def config(tmp_path):
    return Settings(
        _env_file=None, CACHE_DIR=tmp_path, LLM_PROVIDER="groq",
        LLM_MODEL="openai/gpt-oss-120b", GROQ_API_KEY="test-key",
    )


@pytest.fixture
def transport(monkeypatch):
    post = Mock()
    sleep = Mock()
    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", sleep)
    return post, sleep


def test_retry_cache_and_usage(config, transport):
    post, sleep = transport
    success = response(200, {
        "choices": [{"message": {"content": "Four."}}],
        "usage": {"total_tokens": 24},
    })
    post.side_effect = [
        requests.Timeout(),
        response(429, {}, **{"Retry-After": "3"}),
        success, success, success,
    ]
    result = {"text": "Four.", "tokens": 24}
    assert LLMClient(config=config).complete("Be brief.", "Two plus two?") == result
    assert LLMClient(config=config).complete("Be brief.", "Two plus two?") == result
    assert post.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1, 3]
    assert LLMClient(model="different", config=config).complete("Be brief.", "Two plus two?") == result
    assert LLMClient(config=config).complete("Be brief.", "Two plus two?", use_cache=False) == result
    assert post.call_count == 5


@pytest.mark.parametrize("body,headers", [
    ({"error": {"message": "Limit reached: tokens per day (TPD)"}}, {"Retry-After": "5"}),
    ({}, {"x-ratelimit-remaining-requests": "0", "Retry-After": "5"}),
])
def test_daily_limit_stops_immediately(config, transport, body, headers):
    post, sleep = transport
    post.return_value = response(429, body, **headers)
    with pytest.raises(LLMError, match="daily quota"):
        LLMClient(config=config).complete("system", "prompt")
    post.assert_called_once()
    sleep.assert_not_called()


def test_missing_key_fails_even_when_other_provider_has_key(config, transport):
    post, _ = transport
    config.GROQ_API_KEY = Settings(_env_file=None, GROQ_API_KEY="").GROQ_API_KEY
    config.OPENAI_API_KEY = Settings(_env_file=None, OPENAI_API_KEY="other-key").OPENAI_API_KEY
    with pytest.raises(LLMError, match="Set GROQ_API_KEY"):
        LLMClient(config=config).complete("system", "prompt")
    post.assert_not_called()


def test_ollama_counts_prompt_and_generated_tokens(config, transport):
    post, _ = transport
    post.return_value = response(200, {
        "response": "Four.",
        "prompt_eval_count": 12,
        "eval_count": 2,
    })
    reply = LLMClient("ollama", "local-model", config).complete("system", "prompt")
    assert reply == {"text": "Four.", "tokens": 14}
    assert post.call_args.args[0].endswith("/api/generate")
    assert post.call_args.kwargs["headers"] == {}


def test_invalid_reply_does_not_enter_cache(config, transport):
    post, _ = transport
    post.side_effect = [
        response(200, {"choices": [{"message": {"content": "invalid"}}], "usage": {"total_tokens": 9}}),
        response(200, {"choices": [{"message": {"content": "valid"}}], "usage": {"total_tokens": 8}}),
    ]

    def validate(text):
        if text == "invalid":
            raise LLMError("Invalid reply.")

    client = LLMClient(config=config)
    with pytest.raises(LLMError, match="Invalid reply"):
        client.complete("system", "prompt", validate=validate)
    assert client.complete("system", "prompt", validate=validate)["text"] == "valid"
    assert client.complete("system", "prompt", validate=validate)["text"] == "valid"
    assert post.call_count == 2
