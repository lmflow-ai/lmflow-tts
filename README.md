# lmflow-tts

Streaming Text-to-Speech (TTS) plugin for [LMFlow](https://github.com/lmflow-ai/lmflow) (Plugin ABI v3 / Core ABI v6).

Completes LMFlow's on-device **See + Hear + Think + Speak** multimodal loop with:

- **Neural ONNX TTS via `sherpa-onnx` C API** — supports **Kokoro**, **Piper / VITS**, **Matcha**, and **Kitten** models with multi-speaker selection, speed control, and cross-`Graph::Reset()` model residency.
- **Zero-dependency `synth` backend** — deterministic prosodic formant speech-cadence synthesis so CI, tests, TTFA benchmarks, and full-duplex audio demos run out of the box without downloading large weights.
- **Low-latency chunked streaming** — sentence/clause boundary buffering (`.,!?;` and CJK `。！？；：`) + `Context::ContinueStreaming()` emitting configurable 40 ms `LMFLOW_DTYPE_F32` `[frames, 1]` chunks with canonical `audio.sample_rate`, `audio.channels`, `audio.sample_format="f32"`, `tts.ttfa_ms`, and `tts.rtf` metadata.
- **Live zero-downtime control & barge-in** — hot-swap `speed`, `speaker_id`, `gain`, `chunk_ms`, or increment `barge_in_generation` via `Graph::UpdateNodeOptions` / `lmflow run --ui-control` to abort an in-progress utterance cleanly within `< 1` audio chunk.

## Kernels

| Kernel | Inputs | Outputs | Description |
|---|---|---|---|
| `TtsSynthesize` | `0: str` | `0: buffer` (`F32 [frames, 1]`) | Streaming neural (`sherpa_onnx`) or built-in (`synth`) TTS with sentence buffering, chunked emission, and barge-in |
| `TextStreamSource` | — | `0: str` | Streams text as simulated LLM token deltas (`llm.is_final=true` on final token) |
| `WavAudioSink` | `0: buffer` (`F32`) | — | Writes RIFF/WAVE (`pcm16` or `f32`) audio files |

## Quick Start

```bash
lmflow plugin install lmflow-tts

# Or build locally against an LMFlow v0.9.0+ SDK
cmake -B build \
  -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk \
  -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-shared
cmake --build build -j
ctest --test-dir build --output-on-failure

lmflow --plugin-dir ./build run pipelines/streaming_tts_demo.yaml \
  --param output_wav=/tmp/tts.wav --stats
```

## Live Control & Barge-In

`TtsSynthesize` supports transactional live updates via `OnOptionsUpdated`:

- **Hot-swappable**: `speaker_id`, `speed`, `gain`, `silence_scale`, `chunk_ms`, `sentence_buffering`, `min_clause_chars`, `max_clause_chars`, `barge_in_generation`
- **Barge-in**: incrementing `barge_in_generation` immediately discards remaining audio chunks of the active utterance, queued sentences, and partially buffered text without restarting the graph or reloading TTS model weights.
- **Immutable (rolled back on change)**: `backend`, `sample_rate`, `num_threads`, `provider`, and model file paths.
