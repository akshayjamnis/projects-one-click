"""
Simulated TTS playback layer.

Swap this module out for the real ElevenLabs streaming client in production:
each `speak_sentence()` call would open a websocket / chunked-HTTP stream to
ElevenLabs and pipe PCM audio to Twilio's media stream. Here we simulate
playback duration so the barge-in and latency behaviour can be demoed
without needing real audio hardware or API keys.

On cancellation, `flush()` immediately drops any buffered audio -- modelling
the real ElevenLabs buffer flush that has to happen the instant barge-in
fires, so stale audio never keeps playing over the user's new speech.
"""

import asyncio


class TTSPlayer:
    def __init__(self):
        self._playing = False

    async def speak_sentence(self, sentence: str, cancel_token):
        self._playing = True
        # ~ words-per-minute pacing, so longer sentences "take longer" to play
        duration = max(0.4, len(sentence.split()) * 0.12)
        print(f"  \U0001F50A speaking: \"{sentence}\"  (~{duration:.1f}s)")
        elapsed = 0.0
        step = 0.05
        while elapsed < duration:
            if cancel_token.is_cancelled():
                self.flush()
                return False  # interrupted
            await asyncio.sleep(step)
            elapsed += step
        self._playing = False
        return True  # played fully

    def flush(self):
        if self._playing:
            print("  \u23F9\uFE0F  [buffer flushed -- audio cut mid-sentence]")
        self._playing = False
