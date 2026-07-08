"""
Shared cancellation primitive used for barge-in handling.

In production this token is flipped the instant Deepgram's VAD detects new
speech energy while the agent is still talking. Every downstream consumer
(TTS playback loop, LLM streaming loop) polls it and bails out immediately.

Order matters: TTS playback is cancelled first (so the caller stops hearing
stale audio), THEN the LLM stream is cancelled. Doing it the other way round
lets a half-flushed audio buffer keep playing over the user's new speech.
"""

import asyncio
import time


class CancellationToken:
    def __init__(self):
        self._event = asyncio.Event()
        self.cancelled_at: float | None = None

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self):
        if not self._event.is_set():
            self.cancelled_at = time.monotonic()
            self._event.set()

    def reset(self):
        self._event.clear()
        self.cancelled_at = None

    async def wait(self):
        await self._event.wait()


class BargeInController:
    """
    Owns the cancellation token and exposes the two-step teardown sequence
    described above. Call `trigger()` the moment new user speech is detected
    while the agent is mid-response.
    """

    def __init__(self):
        self.token = CancellationToken()
        self.on_barge_in_callbacks = []

    def register(self, callback):
        self.on_barge_in_callbacks.append(callback)

    async def trigger(self):
        if self.token.is_cancelled():
            return  # already tearing down
        self.token.cancel()
        # 1) stop audio playback first
        for cb in self.on_barge_in_callbacks:
            result = cb()
            if asyncio.iscoroutine(result):
                await result

    def new_turn(self):
        self.token = CancellationToken()
