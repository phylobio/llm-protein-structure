"""One call shape across Anthropic, OpenAI and Gemini: prompt in, text (+ logprobs) out.

Each model's settings come from MODELS. Sampling is as close to greedy as each
API allows: temperature 0 where accepted; reasoning at its lowest setting where
it cannot be turned off.
"""

import os
from dataclasses import dataclass, field

import anthropic
import openai
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv("/home/tuxm/Project/llm-bioseq-probe/.env")  # keys stay in the sibling project

# model id -> (provider, request settings): thinking off, or at its lowest where it cannot be turned off.
MODELS: dict[str, tuple[str, dict]] = {
    "gpt-4o-2024-11-20": ("openai_chat", {}),
    "gpt-4.1-2025-04-14": ("openai_chat", {}),
    "gpt-5.5": ("openai_responses", {"reasoning": {"effort": "none"}}),
    "gpt-6.1-sol": ("openai_responses", {"reasoning": {"effort": "low"}}),  # lowest it accepts
    "gpt-6-astra": ("openai_responses", {"reasoning": {"effort": "low"}}),  # lowest it accepts
    "gpt-6.2-sol": ("openai_responses", {"reasoning": {"effort": "low"}}),  # lowest it accepts
    "gpt-6.2-sol-medium": ("openai_responses", {"id": "gpt-6.2-sol", "reasoning": {"effort": "medium"}}),
    "gpt-6.2-sol-high": ("openai_responses", {"id": "gpt-6.2-sol", "reasoning": {"effort": "high"}}),
    "gpt-6.2-astra": ("openai_responses", {"reasoning": {"effort": "low"}}),  # lowest it accepts
    "claude-sonnet-4-5-20250929": ("anthropic", {}),
    "claude-opus-4-5-20251101": ("anthropic", {}),  # no thinking unless asked
    "claude-opus-4-6": ("anthropic", {"output_config": {"effort": "low"}}),
    "claude-opus-4-7": ("anthropic", {"output_config": {"effort": "low"}}),
    "claude-opus-4-8": ("anthropic", {"output_config": {"effort": "low"}}),  # no thinking unless asked
    "claude-opus-5": ("anthropic", {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}),
    "claude-opus-5-5": ("anthropic", {"output_config": {"effort": "low"}}),
    "claude-opus-5-5-medium": ("anthropic", {"id": "claude-opus-5-5", "output_config": {"effort": "medium"}}),
    "claude-opus-5-5-high": ("anthropic", {"id": "claude-opus-5-5", "output_config": {"effort": "high"}}),
    "claude-opus-5-5-max": ("anthropic", {"id": "claude-opus-5-5", "output_config": {"effort": "max"}}),
    "gemini-2.5-pro": ("gemini", {"thinking_config": {"thinking_budget": 128}}),
    "gemini-3.5-flash": ("gemini", {"thinking_config": {"thinking_level": "minimal"}}),
    "gemini-3.8-flash": ("gemini", {"thinking_config": {"thinking_budget": 0}}),  # "minimal" unsupported; still thinks ~550 tokens
    "gemini-4-carbon": ("gemini", {"thinking_config": {"thinking_level": "low"}}),
    # Open-weight models served by Fireworks (OpenAI-compatible); settings from smoke tests.
    "deepseek-v4p1-flash": ("fireworks", {"reasoning_effort": "none"}),
    "qwen3p8-2p4t-a95b": ("fireworks", {"reasoning_effort": "none"}),
    "kimi-k3p1-pro": ("fireworks", {"reasoning_effort": "none"}),
    "glm-5p3": ("fireworks", {"reasoning_effort": "low"}),  # thinking-only; lowest
    "minimax-m3": ("fireworks", {"reasoning_effort": "none"}),
    "gpt-oss-120b": ("fireworks", {"reasoning_effort": "low"}),  # thinking-only; lowest
    "nemotron-3-ultra-nvfp4": ("fireworks", {"reasoning_effort": "none"}),
    # no direct route: the Anthropic API serves Fable only to workspaces with data retention enabled
    "claude-fable-5-2": ("openrouter", {"id": "anthropic/claude-fable-5.2", "reasoning": {"effort": "low"}}),
    "claude-fable-5-2-medium": ("openrouter", {"id": "anthropic/claude-fable-5.2", "reasoning": {"effort": "medium"}}),
    "claude-fable-5-2-high": ("openrouter", {"id": "anthropic/claude-fable-5.2", "reasoning": {"effort": "high"}}),
    # Thinking Machines' Inkling 2, for a baseline before any fine-tuning (both are MoE)
    "inkling-2-small": ("openrouter", {"id": "thinkingmachines/inkling-2-small", "reasoning": {"effort": "low"}}),
    "inkling-2-mini": ("openrouter", {"id": "thinkingmachines/inkling-2-mini", "reasoning": {"effort": "low"}}),
    "inkling-2-mini-off": ("openrouter", {"id": "thinkingmachines/inkling-2-mini", "reasoning": {"enabled": False}}),  # Small cannot turn thinking off
    "claude-fable-5-1": ("openrouter", {"id": "anthropic/claude-fable-5.1", "reasoning": {"effort": "low"}}),
    # the direct Gemini key was rejected on 2026-12-02 (API_KEY_INVALID); same model through OpenRouter
    "gemini-4-carbon-or": ("openrouter", {"id": "google/gemini-4-carbon", "reasoning": {"effort": "low"}}),
    # Meta Muse models (OpenRouter only)
    "muse-spark-1.3": ("openrouter", {"id": "meta/muse-spark-1.3", "reasoning": {"effort": "low"}}),
    "muse-spark-open": ("openrouter", {"id": "meta/muse-spark-open", "reasoning": {"effort": "low"}}),
    "muse-wonder": ("openrouter", {"id": "meta/muse-wonder", "reasoning": {"effort": "low"}}),
    "gemini-4-neon-or": ("openrouter", {"id": "google/gemini-4-neon", "reasoning": {"effort": "low"}}),  # newest Gemini 4 (2026-11-18)
    # open-weight models as plain continuation (Fireworks /completions, no chat template)
    **{f"raw:{m}": ("fireworks_raw", {"id": m}) for m in ("deepseek-v4p1-flash", "qwen3p8-2p4t-a95b", "kimi-k3p1-pro", "glm-5p3",
                                                          "minimax-m3", "nemotron-3-ultra-nvfp4")},
    "claude-fable-5": ("openrouter", {"id": "anthropic/claude-fable-5", "reasoning": {"effort": "low"}}),
}


@dataclass
class Reply:
    text: str
    stop: str | None = None  # provider stop reason; "refusal" is kept apart from a miss
    top_logprobs: list[dict[str, float]] = field(default_factory=list)  # per output token
    usage: dict = field(default_factory=dict)
    detail: str | None = None  # the provider's reason for a refusal (Anthropic stop_details, OpenAI refusal text)


def call(model: str, prompt: str, max_tokens: int = 4000, cache: bool = False) -> Reply:
    """cache: mark the prompt for prompt caching (Anthropic, and Anthropic models on OpenRouter), for the
    same prompt sent at two effort levels in a row; the request is otherwise unchanged."""
    provider, cfg = MODELS[model]
    if cache:
        cfg = {**cfg, "_cache": True}
    return _CALLS[provider](model, prompt, max_tokens, cfg)


def _anthropic(model, prompt, max_tokens, cfg):
    cfg = dict(cfg)
    model = cfg.pop("id", model)  # a variant key such as claude-opus-5-5-high names its model here
    if cfg.pop("_cache", False):
        cfg["extra_body"] = {"cache_control": {"type": "ephemeral"}}
    # Streamed: the SDK refuses a non-streaming request whose max_tokens could take over 10 minutes.
    with anthropic.Anthropic().messages.stream(
        model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}], **cfg
    ) as s:
        r = s.get_final_message()
    text = "".join(b.text for b in r.content if b.type == "text")
    sd = getattr(r, "stop_details", None)
    detail = str(sd.model_dump() if hasattr(sd, "model_dump") else sd) if sd else None
    return Reply(text, r.stop_reason, usage=r.usage.model_dump(), detail=detail)


def _openai_chat(model, prompt, max_tokens, cfg):
    r = openai.OpenAI().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=64,
        logprobs=True,
        top_logprobs=20,
        **cfg,
    )
    c = r.choices[0]
    tops = [{t.token: t.logprob for t in tok.top_logprobs} for tok in (c.logprobs.content or [])]
    return Reply(c.message.content or "", c.finish_reason, tops, r.usage.model_dump())


def responses_stop(r) -> str | None:
    """The Responses API's stop reason: its status, or why it is incomplete ("max_output_tokens"
    when the reply hit the token limit; see bioseq_probe.probe.cut_off)."""
    details = getattr(r, "incomplete_details", None)
    return getattr(details, "reason", None) or r.status if r.status == "incomplete" else r.status


def _openai_responses(model, prompt, max_tokens, cfg):
    cfg = dict(cfg)
    model = cfg.pop("id", model)  # a variant key such as gpt-6.2-sol-high names its model here
    cfg.pop("_cache", None)  # OpenAI caches long prompts by itself
    r = openai.OpenAI().responses.create(model=model, input=prompt, max_output_tokens=max_tokens, **cfg)
    refusals = [c.refusal for o in (r.output or []) if o.type == "message" for c in o.content if c.type == "refusal"]
    stop = "refusal" if refusals and not r.output_text else responses_stop(r)
    return Reply(r.output_text or "", stop, usage=r.usage.model_dump() if r.usage else {},
                 detail=" | ".join(refusals)[:500] if refusals else None)


def _fireworks(model, prompt, max_tokens, cfg):
    client = openai.OpenAI(base_url="https://api.fireworks.ai/inference/v1", api_key=os.environ["FIREWORKS_API_KEY"],
                           timeout=7200)
    if max_tokens > 32000:  # a reply this long outlasts the gateway unless streamed; the reply is the same
        text, stop, usage = [], None, {}
        for ch in client.chat.completions.create(
                model=f"accounts/fireworks/models/{model}", messages=[{"role": "user", "content": prompt}], temperature=0,
                max_tokens=max_tokens, stream=True, stream_options={"include_usage": True}, **cfg):
            if ch.choices:
                text.append(ch.choices[0].delta.content or "")
                stop = ch.choices[0].finish_reason or stop
            if ch.usage:
                usage = ch.usage.model_dump()
        return Reply("".join(text), stop, usage=usage)
    r = client.chat.completions.create(
        model=f"accounts/fireworks/models/{model}",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
        **cfg,
    )
    c = r.choices[0]
    return Reply(c.message.content or "", c.finish_reason, usage=r.usage.model_dump() if r.usage else {})


def _openrouter(model, prompt, max_tokens, cfg):
    cfg = dict(cfg)
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    cache = cfg.pop("_cache", False)
    content = [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}] if cache else prompt
    if cache and cfg["id"].startswith("anthropic/"):  # a cache is per provider: keep both calls on Anthropic's own API
        cfg["provider"] = {"order": ["anthropic"], "allow_fallbacks": False}
    r = client.chat.completions.create(
        model=cfg.pop("id"),
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
        extra_body=cfg,
    )
    c = r.choices[0]
    stop = "refusal" if c.finish_reason == "content_filter" else c.finish_reason  # Anthropic's usage-policy block
    detail = getattr(c.message, "refusal", None) or (str(getattr(c, "native_finish_reason", "")) if stop == "refusal" else None)
    usage = {**(r.usage.model_dump() if r.usage else {}), "provider": getattr(r, "provider", None)}
    return Reply(c.message.content or "", stop, usage=usage, detail=detail or None)


def _gemini(model, prompt, max_tokens, cfg):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(api_version="v1beta"))
    conf = types.GenerateContentConfig(
        temperature=0, max_output_tokens=max_tokens, thinking_config=types.ThinkingConfig(**cfg["thinking_config"])
    )
    r = client.models.generate_content(model=model, contents=prompt, config=conf)
    cand = r.candidates[0] if r.candidates else None
    stop = str(cand.finish_reason) if cand else "no_candidate"
    return Reply(r.text or "", stop, usage=r.usage_metadata.model_dump() if r.usage_metadata else {})


def _fireworks_raw(model, prompt, max_tokens, cfg):
    """Plain continuation: the /completions endpoint, no chat template, greedy."""
    client = openai.OpenAI(base_url="https://api.fireworks.ai/inference/v1", api_key=os.environ["FIREWORKS_API_KEY"], max_retries=8)
    r = client.completions.create(model=f"accounts/fireworks/models/{cfg['id']}", prompt=prompt, max_tokens=max_tokens, temperature=0)
    c = r.choices[0]
    return Reply(c.text, c.finish_reason, usage=r.usage.model_dump() if r.usage else {})


_CALLS = {
    "anthropic": _anthropic,
    "openai_chat": _openai_chat,
    "openai_responses": _openai_responses,
    "gemini": _gemini,
    "fireworks": _fireworks,
    "openrouter": _openrouter,
    "fireworks_raw": _fireworks_raw,
}
