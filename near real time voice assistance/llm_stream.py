"""
Streams the LLM response token-by-token but yields complete SENTENCES to the
caller as soon as a sentence boundary is hit, instead of waiting for the
full response. This is what lets TTS start speaking the first sentence
while sentence 2+ is still being generated -- the main sub-500ms latency win.

Respects the shared CancellationToken: if a barge-in fires mid-stream, the
generator stops pulling tokens on the next loop iteration.
"""

import os
import re
import asyncio

try:
    import anthropic
    _HAS_ANTHROPIC = bool(os.environ.get("ANTHROPIC_API_KEY"))
except ImportError:
    _HAS_ANTHROPIC = False

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

_CANNED_RESPONSES = {
    "default": (
        "I'm sorry to hear your order hasn't arrived yet. "
        "Let me pull up your tracking details right now. "
        "It looks like it's currently at the regional hub and should reach "
        "you within two business days. "
        "Would you like me to flag this for priority delivery?"
    )
}


async def _canned_stream(user_text: str):
    """Fallback generator used when no API key is present, so the demo works offline."""
    text = _CANNED_RESPONSES["default"]
    for word in text.split(" "):
        await asyncio.sleep(0.03)  # simulate token generation latency
        yield word + " "


async def stream_sentences(user_text: str, cancel_token, model="claude-sonnet-4-6"):
    """
    Yields one sentence at a time as soon as it's complete.
    Stops immediately (without yielding a partial trailing sentence) if
    cancel_token.is_cancelled() becomes true mid-generation.
    """
    buffer = ""

    if not _HAS_ANTHROPIC:
        token_source = _canned_stream(user_text)
        async for chunk in token_source:
            if cancel_token.is_cancelled():
                return
            buffer += chunk
            parts = _SENTENCE_END.split(buffer)
            while len(parts) > 1:
                sentence, parts = parts[0], parts[1:]
                yield sentence.strip()
                buffer = " ".join(parts)
                parts = _SENTENCE_END.split(buffer)
        if buffer.strip():
            yield buffer.strip()
        return

    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=300,
        messages=[{"role": "user", "content": user_text}],
    ) as stream:
        for text_chunk in stream.text_stream:
            if cancel_token.is_cancelled():
                stream.close()
                return
            buffer += text_chunk
            parts = _SENTENCE_END.split(buffer)
            while len(parts) > 1:
                sentence, parts = parts[0], parts[1:]
                yield sentence.strip()
                buffer = " ".join(parts)
                parts = _SENTENCE_END.split(buffer)
        if buffer.strip() and not cancel_token.is_cancelled():
            yield buffer.strip()
