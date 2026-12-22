"""One place that calls Claude: model settings, refusal fallback, cost and readable errors."""

from __future__ import annotations

from typing import Any

import anthropic

from .config import FALLBACK_PRICE, PRICES, Price

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept `fallbacks`. Others, such as Claude Haiku 5.5, reject the parameter with a 400.
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/server-side-fallback
SUPPORTS_FALLBACK = {
    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-6", "claude-opus-5-5",
    "claude-opus-5", "claude-sonnet-5-6", "claude-sonnet-5-5",
}  # fmt: skip


class LLMError(Exception):
    """A failed request. The message is safe to show to the user."""


def make_client() -> anthropic.Anthropic | None:
    """A client, or None if there are no credentials. The SDK also finds `ant auth login` profiles."""
    try:
        client = anthropic.Anthropic(max_retries=2)
    except anthropic.AnthropicError:
        return None
    return client if client.api_key or client.auth_token or client.credentials else None


def call(client: Any, *, model: str, timeout: float, effort: str = "medium", **request: Any) -> Any:
    if model in SUPPORTS_FALLBACK:
        request |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    # `output_config` may also carry a JSON schema.
    request["output_config"] = {"effort": effort, **request.get("output_config", {})}
    try:
        return client.beta.messages.create(
            model=model,
            thinking={"type": "adaptive"},
            cache_control={"type": "ephemeral"},
            timeout=timeout,
            **request,
        )
    except anthropic.AuthenticationError:
        raise LLMError("The Anthropic API rejected the key. Check ANTHROPIC_API_KEY in your .env file.") from None
    except anthropic.PermissionDeniedError:
        raise LLMError(f"This API key does not have access to {model}.") from None
    except anthropic.NotFoundError:
        raise LLMError(f"The model {model} was not found. Check EXPLAIN_MODEL.") from None
    except anthropic.RateLimitError:
        raise LLMError("The Anthropic API rate limit was reached. Wait a minute and try again.") from None
    except anthropic.APITimeoutError:
        raise LLMError("The Anthropic API did not answer in time. Try again.") from None
    except anthropic.APIConnectionError:
        raise LLMError("Could not reach the Anthropic API. Check your connection.") from None
    except anthropic.APIStatusError as error:
        # The API's own message says what to fix (for example, no credits) and never contains the key.
        body = error.body if isinstance(error.body, dict) else {}
        detail = (body.get("error") or {}).get("message", "") if isinstance(body.get("error"), dict) else ""
        raise LLMError(f"The Anthropic API returned an error ({error.status_code}). {detail}".strip()) from None


def _price(model: str) -> Price:
    return PRICES.get(model, FALLBACK_PRICE)


def cost_of(response: Any) -> float:
    """Dollars for one response. After a refusal fallback, each attempt is billed at its own model's price."""
    usage = response.usage
    attempts = [i for i in (getattr(usage, "iterations", None) or []) if getattr(i, "model", None)]
    total = 0.0
    for part in attempts or [usage]:
        price = _price(getattr(part, "model", None) or response.model)
        total += price.input * part.input_tokens + price.output * part.output_tokens
        total += price.cache_write * (part.cache_creation_input_tokens or 0)
        total += price.cache_read * (part.cache_read_input_tokens or 0)
    return total / 1_000_000


def text_of(response: Any) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
