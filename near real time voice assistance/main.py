"""
Near Real-Time Voice Support Agent -- console demo.

This simulates the full pipeline over text (so it runs anywhere, no audio
hardware or paid API keys required) while keeping the REAL concurrency
architecture: a background "listener" task can push a barge-in at any
point while the agent is "speaking", using the same CancellationToken /
BargeInController the production voice pipeline uses.

Swap points for the real system:
  STT      -> Deepgram streaming websocket   (feeds turn_detector.py)
  TTS      -> ElevenLabs streaming websocket (tts_player.py)
  Telephony-> Twilio Media Streams           (carries audio in/out)
  LLM      -> Anthropic streaming API        (llm_stream.py, already real
                                               if ANTHROPIC_API_KEY is set)

Run:
    python -m app.main

While the agent is "speaking" (you'll see the speaker emoji lines), type
anything + Enter to simulate the user barging in. The in-flight sentence
is flushed and the LLM stream is cancelled before the new turn starts.
"""

import asyncio
import sys

from app.barge_in import BargeInController
from app.turn_detector import TurnDetector
from app.llm_stream import stream_sentences
from app.tts_player import TTSPlayer

turn_detector = TurnDetector()
tts = TTSPlayer()


async def read_stdin_line(loop):
    return await loop.run_in_executor(None, sys.stdin.readline)


async def capture_utterance(loop) -> str:
    """
    Simulates streaming STT + silence-timeout by asking the user to type,
    pause (press Enter), and checking with the turn detector whether that's
    really the end of their turn or just a mid-sentence pause.
    """
    transcript = ""
    print("\nYou (type in fragments, press Enter after each; empty line = done thinking):")
    while True:
        line = (await read_stdin_line(loop)).strip()
        if not line:
            if transcript.strip():
                break
            else:
                continue
        transcript = (transcript + " " + line).strip()
        complete = await turn_detector.is_complete_utterance(transcript)
        tag = "COMPLETE" if complete else "still talking..."
        print(f"    [turn detector: \"{transcript}\" -> {tag}]")
        if complete:
            break
    return transcript


async def speak_response(user_text: str, barge_in: BargeInController, loop):
    """
    Streams sentences from the LLM and speaks each one, racing against a
    background listener that can trigger barge-in at any point.
    """
    barge_in.new_turn()
    token = barge_in.token
    barge_in.register(tts.flush)

    async def listen_for_interrupt():
        print("    (type anything + Enter right now to interrupt the agent)")
        line = await read_stdin_line(loop)
        if line.strip():
            await barge_in.trigger()
            return line.strip()
        return None

    listener_task = asyncio.create_task(listen_for_interrupt())

    interrupted_with = None
    async for sentence in stream_sentences(user_text, token):
        if token.is_cancelled():
            break
        played_fully = await tts.speak_sentence(sentence, token)
        if not played_fully:
            break

    if not listener_task.done():
        listener_task.cancel()
    else:
        interrupted_with = listener_task.result()

    return interrupted_with


async def main():
    loop = asyncio.get_event_loop()
    barge_in = BargeInController()

    print("=" * 60)
    print("Voice Support Agent -- console demo (Ctrl+C to quit)")
    print("=" * 60)

    pending_text = None
    while True:
        user_text = pending_text or await capture_utterance(loop)
        pending_text = None
        print(f"\n[Agent responding to]: \"{user_text}\"\n")
        interrupted_with = await speak_response(user_text, barge_in, loop)
        if interrupted_with:
            print(f"\n[barge-in captured mid-response]: \"{interrupted_with}\"")
            pending_text = interrupted_with


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
