# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Token counting, per-turn snapshots, and cache-friendly truncation.

All harness code that needs to know "how big is my context right now?" goes
through :func:`count_tokens` (exact tiktoken, falling back to a chars/4 estimate
when tiktoken is unavailable offline). :func:`record` persists the full retained
context each turn so a run can be replayed / graded turn-by-turn.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SNAPSHOT_DIRNAME = "context_snapshots"

_ENCODER: Any = None
_ENCODER_NAME: str | None = None
_CHAT_TEMPLATE: Any = None
_ENABLE_THINKING: bool = True
_PRESERVE_THINKING: bool = False


def _raise_template_error(msg: str) -> None:
    raise ValueError(msg)


def _load_chat_template(
    name_or_path: str, hf_tokenizer: Any = None, chat_template_path: str | None = None
) -> tuple[Any, str]:
    """Load and compile the model's Jinja chat template if available."""
    tpl_str: str | None = None
    override = (chat_template_path or os.environ.get("CLM_BUDGET_CHAT_TEMPLATE", "")).strip()
    if override:
        tpl_str = Path(override).read_text(encoding="utf-8")
    else:
        p = Path(name_or_path)
        if p.is_dir():
            jinja_path = p / "chat_template.jinja"
            cfg_path = p / "tokenizer_config.json"
            if jinja_path.is_file():
                tpl_str = jinja_path.read_text(encoding="utf-8")
            elif cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg.get("chat_template"), str):
                    tpl_str = cfg["chat_template"]
        else:
            if hf_tokenizer is not None and isinstance(getattr(hf_tokenizer, "chat_template", None), str):
                tpl_str = hf_tokenizer.chat_template
            if not tpl_str:
                try:
                    from huggingface_hub import hf_hub_download

                    for fname in ("chat_template.jinja", "tokenizer_config.json"):
                        try:
                            fp = Path(hf_hub_download(name_or_path, fname))
                        except Exception:
                            continue
                        if fname.endswith(".jinja"):
                            tpl_str = fp.read_text(encoding="utf-8")
                            break
                        cfg = json.loads(fp.read_text(encoding="utf-8"))
                        if isinstance(cfg.get("chat_template"), str):
                            tpl_str = cfg["chat_template"]
                            break
                except Exception:
                    pass
            if not tpl_str:
                try:
                    from transformers import AutoTokenizer

                    auto_tok = AutoTokenizer.from_pretrained(name_or_path)
                    if isinstance(getattr(auto_tok, "chat_template", None), str):
                        tpl_str = auto_tok.chat_template
                except Exception:
                    pass
    if not tpl_str:
        return None, ""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    env.filters.setdefault("items", lambda d: d.items())
    env.globals["raise_exception"] = _raise_template_error
    return env.from_string(tpl_str), tpl_str


def _normalize_chat_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Parse JSON-string tool_call arguments to dicts, matching vLLM/SGLang template input."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        d = dict(m)
        if d.get("tool_calls"):
            tcs = []
            for tc in d["tool_calls"]:
                tc2 = dict(tc)
                fn = tc2.get("function")
                if isinstance(fn, dict):
                    fn2 = dict(fn)
                    args = fn2.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn2["arguments"] = json.loads(args)
                        except Exception:
                            pass
                    tc2["function"] = fn2
                tcs.append(tc2)
            d["tool_calls"] = tcs
        out.append(d)
    return out


def set_hf_tokenizer(
    name_or_path: str,
    *,
    enable_thinking: bool = True,
    preserve_thinking: bool = False,
    chat_template: str | None = None,
) -> str:
    """Use the served model's HF tokenizer + chat_template for exact prompt token counting."""
    global _ENCODER, _ENCODER_NAME, _CHAT_TEMPLATE, _ENABLE_THINKING, _PRESERVE_THINKING

    hf_tok = None
    p = Path(name_or_path)
    try:
        from tokenizers import Tokenizer

        tok = (Tokenizer.from_file(str(p / "tokenizer.json")) if p.is_dir()
               else Tokenizer.from_pretrained(name_or_path))
        enc = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
        dec = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731
    except ImportError:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(name_or_path)
        enc = lambda t: hf_tok.encode(t, add_special_tokens=False)  # noqa: E731
        dec = lambda ids: hf_tok.decode(ids, skip_special_tokens=True)  # noqa: E731

    class _HFEncoder:
        def encode(self, text: str, disallowed_special: tuple = ()) -> list[int]:  # noqa: ARG002
            return enc(text)

        def decode(self, ids: list[int]) -> str:
            return dec(ids)

    _ENCODER = _HFEncoder()
    _CHAT_TEMPLATE, tpl_str = _load_chat_template(name_or_path, hf_tok, chat_template)
    _ENABLE_THINKING = bool(enable_thinking)
    _PRESERVE_THINKING = bool(preserve_thinking)
    if _PRESERVE_THINKING and tpl_str and "preserve_thinking" not in tpl_str:
        logger.warning(
            "preserve_thinking=True requested, but the loaded chat template for %s does not "
            "support `preserve_thinking`; pass --budget-chat-template / CLM_BUDGET_CHAT_TEMPLATE "
            "(matching the server's --chat-template) so local counts match the server.",
            name_or_path,
        )
    prefix = "hf_chat" if _CHAT_TEMPLATE is not None else "hf"
    _ENCODER_NAME = f"{prefix}:{name_or_path}"
    return _ENCODER_NAME


def is_exact_prompt_counter() -> bool:
    """True when count_tokens renders full prompts via the served model's tokenizer + chat_template."""
    return _ENCODER is not None and _CHAT_TEMPLATE is not None


def get_encoder():
    """Return a cached tiktoken encoder, or ``None`` if tiktoken is unavailable.

    Defaults to OpenAI's ``o200k_base`` (GPT-4o/4.1 family); override with the
    ``TIKTOKEN_ENCODING`` env var, and fall back to ``cl100k_base``.
    """
    global _ENCODER, _ENCODER_NAME
    if _ENCODER is not None or _ENCODER_NAME == "_failed":
        return _ENCODER
    env_tok = os.environ.get("CLM_BUDGET_TOKENIZER", "").strip()
    if env_tok:
        set_hf_tokenizer(env_tok)
        return _ENCODER
    try:
        import tiktoken

        for name in (os.environ.get("TIKTOKEN_ENCODING") or "o200k_base", "cl100k_base"):
            try:
                _ENCODER = tiktoken.get_encoding(name)
                _ENCODER_NAME = name
                return _ENCODER
            except Exception:  # e.g. vocab download blocked offline
                continue
        _ENCODER_NAME = "_failed"
    except Exception:  # tiktoken not installed
        _ENCODER_NAME = "_failed"
    return _ENCODER


def _iter_text(messages: list[Any] | None):
    """Yield every text piece that contributes to the prompt sent to the model.

    Crucially this includes ``tool_calls[*].function.arguments`` (where a bash
    command lives): a bash-heavy agent stores most of its bytes there, so
    counting only ``content`` would undercount the real prompt by ~2x.
    """
    for msg in messages or []:
        if isinstance(msg, dict):
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str):
                yield reasoning
            content = msg.get("content")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    if fn.get("name"):
                        yield str(fn["name"])
                    if fn.get("arguments"):
                        yield str(fn["arguments"])
        else:
            content = msg
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    yield str(item.get("text") or item.get("content") or "")
                else:
                    yield str(item)


def approx_tokens(messages: list[Any] | None) -> int:
    """~4 chars/token estimate (fallback only, when tiktoken is unavailable)."""
    return (sum(len(t) for t in _iter_text(messages)) + 1) // 4


def count_tokens(messages: list[Any] | None) -> tuple[int, str]:
    """Count tokens over ``messages``. Returns ``(tokens, method)``.

    When configured via :func:`set_hf_tokenizer` (with a chat template), full
    conversations are rendered with the model's ``chat_template`` + ``BASH_TOOL``
    and encoded with the model's own tokenizer to match served ``prompt_tokens``
    directly. Otherwise sums per-message text with the active encoder.
    """
    enc = get_encoder()
    if enc is None:
        return approx_tokens(messages), "approx_chars4"
    if (
        _CHAT_TEMPLATE is not None
        and isinstance(messages, list)
        and any(isinstance(m, dict) and m.get("role") == "user" for m in messages)
    ):
        try:
            from .tool_schemas import BASH_TOOL

            rendered = _CHAT_TEMPLATE.render(
                messages=_normalize_chat_messages(messages),
                tools=[BASH_TOOL],
                add_generation_prompt=True,
                enable_thinking=_ENABLE_THINKING,
                preserve_thinking=_PRESERVE_THINKING,
            )
            return len(enc.encode(rendered, disallowed_special=())), str(_ENCODER_NAME)
        except Exception as exc:
            logger.warning("chat_template render fallback (%s): %s", _ENCODER_NAME, exc)
    total = 0
    for text in _iter_text(messages):
        if text:
            total += len(enc.encode(text, disallowed_special=()))
    return total, f"tiktoken:{_ENCODER_NAME}"


def head_tail_truncate(text: str, keep_tokens: int, budget: int) -> str:
    """Keep the head and tail of ``text`` totalling ~``keep_tokens``, eliding the
    middle with a marker. Cache-friendly: only ever applied to the NEWEST message
    so earlier (cached) messages are never disturbed."""
    enc = get_encoder()
    if enc is None:
        approx_chars = max(keep_tokens * 4, 256)
        if len(text) <= approx_chars:
            return text
        half = approx_chars // 2
        elided = len(text) - 2 * half
        return (
            f"{text[:half]}\n\n[... ~{elided} chars elided to respect the "
            f"{budget}-token context cap; narrow the command, or compact stale "
            f"context with your context-editing tools ...]\n\n{text[-half:]}"
        )
    toks = enc.encode(text, disallowed_special=())
    if len(toks) <= keep_tokens:
        return text
    keep = max(keep_tokens - 48, 128)  # ~48 tokens for the marker; floor 128
    head_n = keep // 2
    tail_n = keep - head_n
    elided = len(toks) - head_n - tail_n
    head = enc.decode(toks[:head_n])
    tail = enc.decode(toks[-tail_n:])
    return (
        f"{head}\n\n[... {elided} tokens elided to respect the {budget}-token "
        f"context cap; narrow the command, or compact stale context with your "
        f"context-editing tools ...]\n\n{tail}"
    )


def annotate(logs_dir: Path | str, step: int, extra: dict[str, Any]) -> None:
    """Merge extra fields into an EXISTING per-turn snapshot without rewriting its
    ``messages`` (best-effort; never raises). Used to add e.g. ``sent_tokens`` (the
    post-compaction context actually sent to the model) after ``record`` captured the
    full pre-compaction context for the transcript."""
    try:
        f = Path(logs_dir) / _SNAPSHOT_DIRNAME / f"turn-{step:04d}.json"
        if not f.exists():
            return
        d = json.loads(f.read_text(encoding="utf-8"))
        d.update(extra)
        f.write_text(json.dumps(d, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception as exc:  # logging side-effect must not crash a run
        logger.debug("annotate snapshot failed at step %s: %s", step, exc)


def record(
    logs_dir: Path | str,
    step: int,
    messages: list[Any],
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist one per-turn snapshot of the FULL retained context (best-effort;
    never raises so logging can't crash a run)."""
    try:
        d = Path(logs_dir) / _SNAPSHOT_DIRNAME
        d.mkdir(parents=True, exist_ok=True)
        tokens, method = count_tokens(messages)
        payload: dict[str, Any] = {
            "step": step,
            "tokens": tokens,
            "token_method": method,
            "n_messages": len(messages or []),
        }
        if extra:
            payload.update(extra)
        payload["messages"] = messages
        (d / f"turn-{step:04d}.json").write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
    except Exception as exc:  # logging side-effect must not crash a run
        logger.debug("context snapshot failed at step %s: %s", step, exc)
