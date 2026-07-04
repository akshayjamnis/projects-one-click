# Near Real-Time Voice Support Agent

A console-runnable demo of a voice support agent's core engineering problems —
**barge-in handling**, **end-of-turn detection**, and **sub-500ms latency via
sentence-streamed TTS** — built with `asyncio`, without needing telephony
hardware or paid API keys to run.

Production version: **Twilio** (telephony) → **Deepgram** (STT) → **LLM**
(reasoning) → **ElevenLabs** (TTS), streamed over WebSocket end-to-end. This
repo simulates STT/TTS over text/console I/O so the concurrency logic —
the actual hard part — can be inspected and run directly.

## Why this exists

Most "voice agent" tutorials wire four APIs together and call it done. The
three problems that actually make a voice agent feel human are all
concurrency/timing problems, not API-integration problems:

1. **Barge-in** — the user starts talking while the agent is still speaking.
   Both the in-flight TTS audio and the in-flight LLM call need to die
   *immediately*, in the right order, or you get stale audio playing over
   the user's new sentence.
2. **End-of-turn detection** — silence-timeout VAD alone breaks the moment
   someone pauses mid-thought ("so basically... my order... hasn't arrived").
3. **Latency** — waiting for a full LLM response before synthesizing any
   audio adds a full generation's worth of dead air.

## Architecture

```
app/
  barge_in.py       CancellationToken + BargeInController
                     shared cancellation signal, two-step teardown:
                     flush TTS buffer first, then cancel the LLM stream

  turn_detector.py   TurnDetector
                     secondary LLM call: judges COMPLETE vs PARTIAL on the
                     running transcript during the silence window
                     (falls back to a heuristic if no API key is set)

  llm_stream.py      stream_sentences()
                     streams the LLM response token-by-token, yields each
                     SENTENCE the moment it's punctuation-complete, so TTS
                     can start on sentence 1 while sentence 2+ still
                     generates. Polls the cancellation token every chunk.

  tts_player.py      TTSPlayer
                     simulates streaming playback with duration proportional
                     to sentence length; flush() drops buffered audio the
                     instant barge-in fires

  main.py            orchestrator / console demo loop
```

## Run it

```bash
pip install -r requirements.txt
python -m app.main
```

No API key needed — it runs on heuristic turn-detection and a canned
response stream. To use the real Anthropic API for both the turn-judge call
and the response stream:

```bash
export ANTHROPIC_API_KEY=sk-...
python -m app.main
```

### Using it

- Type your message in fragments, pressing Enter after each. The turn
  detector prints its COMPLETE/PARTIAL judgement live so you can see it
  correctly wait through a mid-sentence pause.
- Once judged complete, the agent starts "speaking" sentence by sentence.
- **While it's speaking**, type anything + Enter in an interactive terminal
  to simulate barge-in — the buffer flush and cancellation fire immediately,
  and your new line becomes the start of the next turn.

  (Note: piping input non-interactively, e.g. via `echo ... | python -m
  app.main`, delivers all lines instantly and won't demonstrate the timing-
  dependent barge-in path — run it in a real terminal for that.)

## Mapping to the production stack

| Demo module | Production equivalent |
|---|---|
| `capture_utterance()` console input | Deepgram streaming STT websocket, partial transcripts |
| `TurnDetector` | Same, but the judge call runs against Deepgram's interim results |
| `stream_sentences()` | Same code path — already calls the real Anthropic streaming API if a key is set |
| `TTSPlayer.speak_sentence()` | ElevenLabs streaming TTS websocket, audio piped into a Twilio Media Stream |
| `BargeInController` | Same — driven by Deepgram VAD/speech-start events instead of console input |

## What to point at in an interview

- **Ordering in `BargeInController.trigger()`**: TTS flush happens before LLM
  cancellation. Reversing this order is the classic race that lets a stale
  audio chunk play over the user's new speech.
- **`TurnDetector`** runs a *cheap, fast* model as a binary classifier in
  parallel with the pipeline — it's a small model doing one job well, not
  blocking the main path.
- **`stream_sentences()`** is the latency fix: sentence boundaries (`.!?`)
  are the chunking unit, not tokens or full responses, so TTS starts on
  partial output.
