"""
End-of-turn detection.

Plain VAD (silence > N ms => user is done) breaks the moment someone pauses
mid-sentence ("so basically... my order... hasn't arrived"). This module
adds a secondary, cheap LLM call whose only job is a binary judgement: is
the transcript so far a COMPLETE utterance, or is the speaker still going?

It runs on the partial transcript during the silence window and only
green-lights the full response cycle if the judgement is COMPLETE. This
keeps the heavy response-generation call from firing on every micro-pause.
"""

import os
import re

try:
    import anthropic
    _HAS_ANTHROPIC = bool(os.environ.get("ANTHROPIC_API_KEY"))
except ImportError:
    _HAS_ANTHROPIC = False

_TRAILING_CONNECTORS = re.compile(
    r"\b(and|but|so|because|um|uh|like|then|or|which|that|is|the|a|my|to)\s*$",
    re.IGNORECASE,
)


def _heuristic_is_complete(transcript: str) -> bool:
    """Fallback used when no API key is configured, so the demo still runs."""
    t = transcript.strip()
    if not t:
        return False
    if _TRAILING_CONNECTORS.search(t):
        return False
    if t.endswith((",", "-", "...")):
        return False
    return t.endswith((".", "?", "!")) or len(t.split()) >= 6


class TurnDetector:
    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        self.model = model
        self.client = anthropic.Anthropic() if _HAS_ANTHROPIC else None

    async def is_complete_utterance(self, transcript: str) -> bool:
        if not transcript.strip():
            return False

        if self.client is None:
            return _heuristic_is_complete(transcript)

        # Real judge call: tiny, fast model, single-token-ish answer.
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=5,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You judge whether a spoken transcript fragment is a "
                        "complete thought a listener should respond to now, or "
                        "whether the speaker is likely still mid-sentence.\n"
                        f'Transcript: "{transcript}"\n'
                        'Answer with exactly one word: "COMPLETE" or "PARTIAL".'
                    ),
                }
            ],
        )
        answer = msg.content[0].text.strip().upper()
        return answer.startswith("COMPLETE")
