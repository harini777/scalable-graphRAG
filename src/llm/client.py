import hashlib
import json
import math
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from email.utils import parsedate_to_datetime

import requests

from src.config import Settings, settings


class LLMError(RuntimeError):
    """A configuration or provider failure safe to display to the caller."""


CHAT_ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}
MAX_ATTEMPTS = 4
MAX_RETRY_WAIT = 60


class LLMClient:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        config: Settings = settings,
    ):
        self.provider = (config.LLM_PROVIDER if provider is None else provider).strip().lower()
        self.model = (config.LLM_MODEL if model is None else model).strip()
        self.config = config
        self.cache_path = config.CACHE_DIR / "llm_responses.sqlite3"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        use_cache: bool = True,
        json_object: bool = False,
        validate: Callable[[str], None] | None = None,
    ) -> dict:
        if not self.model:
            raise LLMError("Set LLM_MODEL in .env.")
        payload = {"model": self.model}
        headers = {}
        if self.provider in CHAT_ENDPOINTS:
            key_name = f"{self.provider.upper()}_API_KEY"
            key = getattr(self.config, key_name).get_secret_value().strip()
            if not key:
                raise LLMError(f"Set {key_name} in .env for LLM_PROVIDER={self.provider}.")
            url = CHAT_ENDPOINTS[self.provider]
            headers["Authorization"] = f"Bearer {key}"
            payload.update(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
        elif self.provider == "ollama":
            url = f"{self.config.OLLAMA_BASE_URL.rstrip('/')}/api/generate"
            payload.update(
                system=system_prompt, prompt=user_prompt, stream=False,
                options={"temperature": 0.0},
            )
        else:
            raise LLMError("Set LLM_PROVIDER in .env to groq, ollama, or openai.")

        if json_object:
            if self.provider == "ollama":
                payload["format"] = "json"
            else:
                payload["response_format"] = {"type": "json_object"}

        if not use_cache:
            result = self._request(url, headers, payload)
            if validate is not None:
                validate(result["text"])
            return result

        request_data = json.dumps([self.provider, url, payload], sort_keys=True)
        cache_key = hashlib.sha256(request_data.encode("utf-8")).hexdigest()
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.cache_path)) as cache:
                cache.execute(
                    "CREATE TABLE IF NOT EXISTS responses "
                    "(cache_key TEXT PRIMARY KEY, text TEXT NOT NULL, tokens INTEGER NOT NULL)"
                )
                row = cache.execute(
                    "SELECT text, tokens FROM responses WHERE cache_key = ?", (cache_key,)
                ).fetchone()
                if row is not None:
                    if validate is not None:
                        validate(row[0])
                    return {"text": row[0], "tokens": row[1]}
                result = self._request(url, headers, payload)
                if validate is not None:
                    validate(result["text"])
                with cache:
                    cache.execute(
                        "INSERT OR IGNORE INTO responses VALUES (?, ?, ?)",
                        (cache_key, result["text"], result["tokens"]),
                    )
                return result
        except (OSError, sqlite3.Error):
            raise LLMError("Could not access the LLM response cache. Check CACHE_DIR in .env.") from None

    def _request(self, url: str, headers: dict, payload: dict) -> dict:
        for attempt in range(MAX_ATTEMPTS):
            delay = 2 ** attempt
            try:
                response = requests.post(
                    url, headers=headers, json=payload, timeout=60, allow_redirects=False
                )
            except (requests.ConnectionError, requests.Timeout):
                failure = f"Could not reach {self.provider} after {MAX_ATTEMPTS} attempts."
            except requests.RequestException:
                raise LLMError(f"Could not send the request to {self.provider}.") from None
            else:
                if 200 <= response.status_code < 300:
                    return self._read_reply(response)
                if response.status_code == 429:
                    if self.provider == "groq" and self._groq_daily_limit(response):
                        raise LLMError("Groq's daily quota is exhausted. Retry after the quota resets.")
                    delay = self._retry_delay(response.headers.get("Retry-After"), delay)
                    if delay > MAX_RETRY_WAIT:
                        raise LLMError(f"{self.provider} is rate limited. Retry in {math.ceil(delay)} seconds.")
                    failure = f"{self.provider} is still rate limited. Try again later."
                elif response.status_code in (500, 502, 503, 504):
                    failure = f"{self.provider} returned HTTP {response.status_code} after {MAX_ATTEMPTS} attempts."
                else:
                    raise LLMError(
                        f"{self.provider} returned HTTP {response.status_code}. "
                        "Check the provider, credentials and model in .env."
                    )
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(delay)
        raise LLMError(failure)

    def _read_reply(self, response: requests.Response) -> dict:
        try:
            data = response.json()
            if self.provider == "ollama":
                text = data["response"]
                tokens = data["prompt_eval_count"] + data["eval_count"]
            else:
                text = data["choices"][0]["message"]["content"]
                tokens = data["usage"]["total_tokens"]
            if not isinstance(text, str) or not text.strip() or not isinstance(tokens, int) or tokens < 0:
                raise ValueError
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError(f"{self.provider} returned an invalid reply or missing token usage.") from None
        return {"text": text, "tokens": tokens}

    @staticmethod
    def _groq_daily_limit(response: requests.Response) -> bool:
        if response.headers.get("x-ratelimit-remaining-requests") == "0":
            return True
        try:
            error = response.json()["error"]
            description = f"{error.get('message', '')} {error.get('code', '')}"
        except (ValueError, KeyError, TypeError, AttributeError):
            return False
        return re.search(r"\b(?:rpd|tpd|per[ _-]day|daily)\b", description, re.IGNORECASE) is not None

    @staticmethod
    def _retry_delay(header: str | None, fallback: float) -> float:
        if header is None:
            return fallback
        try:
            delay = float(header)
        except ValueError:
            try:
                delay = parsedate_to_datetime(header).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError, OSError):
                return fallback
        return max(0, delay) if math.isfinite(delay) else fallback
