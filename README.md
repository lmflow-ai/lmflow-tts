# lmflow-tts

[![Release](https://img.shields.io/github/v/release/lmflow-ai/lmflow-tts?style=flat-square&color=14b8a6)](https://github.com/lmflow-ai/lmflow-tts/releases)
[![CI](https://github.com/lmflow-ai/lmflow-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow-tts/actions/workflows/ci.yml)
[![ABI](https://img.shields.io/badge/ABI-Core%20v6%20%C2%B7%20Plugin%20v3-0f172a?style=flat-square)](https://github.com/lmflow-ai/lmflow/blob/main/docs/kernel-plugins.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

Streaming Text-to-Speech (TTS) plugin for [LMFlow](https://github.com/lmflow-ai/lmflow) (**Core ABI v6 / Plugin ABI v3**).

Completes LMFlow's on-device **See + Hear + Think + Speak** multimodal loop ([voice assistant demo](https://github.com/lmflow-ai/lmflow/blob/main/docs/demos/voice-assistant.md)) with:

- **Neural ONNX TTS via `sherpa-onnx` C API** — supports **Kokoro**, **Piper / VITS**, **Matcha**, and **Kitten** models with multi-speaker selection, speed control, and cross-`Graph::Reset()` model residency.
- **Zero-dependency `synth` backend** — deterministic prosodic formant speech-cadence synthesis so CI, tests, TTFA benchmarks, and full-duplex audio demos run out of the box without downloading large weights.
- **Low-latency chunked streaming** — sentence/clause boundary buffering (`.,!?;` and CJK `。！？；：`) + `Context::ContinueStreaming()` emitting configurable 40 ms `LMFLOW_DTYPE_F32` `[frames, 1]` chunks with canonical audio metadata.
- **Live zero-downtime control & barge-in** — hot-swap `speed`, `speaker_id`, `gain`, `chunk_ms`, or increment `barge_in_generation` via `Graph::UpdateNodeOptions` / `lmflow run --ui-control` to abort an in-progress utterance cleanly within `< 1` audio chunk.

## Kernels & Audio Contract

| Kernel | Inputs | Outputs | Description |
| --- | --- | --- | --- |
| `TtsSynthesize` | `0: Str` | `0: Buffer` (`F32 [frames, 1]`) | Streaming neural (`sherpa_onnx`) or built-in (`synth`) TTS with sentence buffering, chunked emission, and barge-in |
| `TextStreamSource` | *(none)* | `0: Str` | Streams text as simulated LLM token deltas (`llm.is_final=true` on final token) |
| `WavAudioSink` | `0: Buffer` (`F32`) | *(none)* | Writes RIFF/WAVE (`pcm16` or `f32`) audio files, auto-detecting sample rate from packet metadata |

**Emitted audio packet contract** (compatible with LMFlow built-in audio sinks and `lmflow-realtime-sinks`):
- Payload: `LMFlowBuffer`, `LMFLOW_DTYPE_F32`, CPU memory, 2D shape `[frames, 1]` in `[-1.0, 1.0]`.
- Packet metadata: `audio.sample_rate` (`i64`), `audio.channels` (`1`), `audio.sample_format` (`"f32"`), `tts.ttfa_ms` (`f64`), `tts.rtf` (`f64`).

## Prebuilt Releases & Quick Start

Prebuilt SHA-256 verified bundles (including bundled `sherpa-onnx` runtime libraries) are published on [GitHub Releases](https://github.com/lmflow-ai/lmflow-tts/releases) for **4 desktop & edge platforms**:

| Target | Artifact | Format |
| --- | --- | --- |
| `linux-x86_64` | `lmflow-tts-<tag>-linux-x86_64.tar.gz` | Shared plugin (`liblmflow_tts.so`) |
| `linux-aarch64` | `lmflow-tts-<tag>-linux-aarch64.tar.gz` | Shared plugin (`liblmflow_tts.so`) |
| `macos-arm64` | `lmflow-tts-<tag>-macos-arm64.tar.gz` | Shared plugin (`liblmflow_tts.dylib`) |
| `windows-x86_64` | `lmflow-tts-<tag>-windows-x86_64.zip` | Shared plugin (`lmflow_tts.dll`) |

### Option 1 — Install prebuilt plugin (recommended)

```bash
lmflow plugin install lmflow-tts
lmflow kernels --json --contracts | grep TtsSynthesize

# Run the zero-model streaming demo out of the box
lmflow run pipelines/streaming_tts_demo.yaml -- \
  output_wav=/tmp/tts.wav 'text=Hello from LMFlow streaming TTS!'
```

### Option 2 — Build from source against LMFlow v0.9.0+ SDK

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk \
  -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-shared
cmake --build build --parallel
ctest --test-dir build --output-on-failure

LMFLOW_KERNEL_PATH=$PWD/build lmflow run pipelines/streaming_tts_demo.yaml -- \
  output_wav=/tmp/tts.wav 'text=Hello LMFlow!'
```

> Omit `-DSHERPA_ONNX_ROOT` to build with the zero-dependency `synth` backend only.

## Neural Models (`sherpa-onnx`)

Download pre-packaged ONNX voice models from [`k2-fsa/sherpa-onnx` TTS releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) and run the bundled pipelines directly:

### Kokoro (English / Multilingual)

```bash
# Example: kokoro-en-v0_19 (extract to ./models/kokoro-en-v0_19)
lmflow run pipelines/kokoro_tts.yaml -- \
  model_dir=./models/kokoro-en-v0_19 \
  output_wav=/tmp/kokoro.wav \
  'text=Hello from Kokoro running inside LMFlow!'
```

### Piper / VITS

```bash
# Example: vits-piper-en_US-lessac-medium
lmflow run pipelines/piper_vits_tts.yaml -- \
  model_dir=./models/vits-piper-en_US-lessac-medium \
  model_file=en_US-lessac-medium.onnx \
  output_wav=/tmp/piper.wav \
  'text=Hello from Piper VITS running inside LMFlow!'
```

## Kernel Options Reference

### `TtsSynthesize`

#### Backend & Model Options *(immutable after `Initialize`)*

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `backend` | `string` | `"auto"` | `"sherpa_onnx"`, `"synth"`, or `"auto"` (`sherpa_onnx` when any model path is set, else `synth`) |
| `sample_rate` | `int` | `24000` | Output sample rate for `synth` backend (`sherpa_onnx` uses the model's native rate) |
| `num_threads` | `int` | `2` | Intra-op ONNX Runtime threads for `sherpa_onnx` |
| `provider` | `string` | `"cpu"` | ONNX Runtime execution provider (e.g. `"cpu"`, `"cuda"`, `"coreml"`) |
| `kokoro_model` / `kokoro_voices` / `kokoro_tokens` / `kokoro_data_dir` / `kokoro_lexicon` / `kokoro_lang` | `string` | `""` | Kokoro ONNX model, voice embeddings, tokens, and espeak-ng data directory |
| `vits_model` / `vits_tokens` / `vits_data_dir` / `vits_lexicon` | `string` | `""` | Piper / VITS model paths (`vits_noise_scale`=`0.667`, `vits_noise_scale_w`=`0.8`, `vits_length_scale`=`1.0`) |
| `matcha_acoustic_model` / `matcha_vocoder` / `matcha_tokens` / `matcha_data_dir` / `matcha_lexicon` | `string` | `""` | Matcha acoustic model + vocoder paths (`matcha_noise_scale`=`0.667`, `matcha_length_scale`=`1.0`) |
| `kitten_model` / `kitten_voices` / `kitten_tokens` / `kitten_data_dir` / `kitten_lexicon` | `string` | `""` | Kitten TTS model paths (`kitten_length_scale`=`1.0`) |
| `rule_fsts` / `rule_fars` / `max_num_sentences` | `string` / `int` | `""` / `1` | Optional text normalization FSTs/FARs and sentence batch limit |

#### Live-Updatable Control Options *(hot-swappable via `update_node_options`)*

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `speaker_id` | `int` | `0` | Voice/speaker index for multi-speaker models (and pitch profile in `synth`) |
| `speed` | `f64` | `1.0` | Speaking rate multiplier (`> 1.0` faster, `< 1.0` slower) |
| `gain` | `f64` | `1.0` | Linear output PCM amplitude gain |
| `silence_scale` | `f64` | `0.2` | Inter-sentence silence duration scaling |
| `chunk_ms` | `int` | `40` | Streaming audio chunk duration in milliseconds |
| `sentence_buffering` | `bool` | `true` | Buffer incoming LLM tokens until clause/sentence punctuation before synthesis |
| `min_clause_chars` / `max_clause_chars` | `int` | `1` / `120` | Minimum and maximum UTF-8 character bounds for clause flushing |
| `barge_in_generation` | `int` | `0` | Monotonically incremented generation token; bumping it immediately cancels the active utterance |

### `TextStreamSource` & `WavAudioSink`

- **`TextStreamSource`**: `text` (string), `words_per_token` (`2`), `token_interval_ms` (`0`), `start_ts_us` (`0`), `ts_step_us` (`20000`), `repeat` (`1`).
- **`WavAudioSink`**: `output_path` (string), `sample_rate` (`24000`, overridden by `audio.sample_rate` metadata), `format` (`"pcm16"` or `"f32"`).

## Live Control & Barge-In

`TtsSynthesize` supports transactional live updates via `OnOptionsUpdated`:

- **Hot-swappable**: `speaker_id`, `speed`, `gain`, `silence_scale`, `chunk_ms`, `sentence_buffering`, `min_clause_chars`, `max_clause_chars`, `barge_in_generation`.
- **Barge-in**: incrementing `barge_in_generation` immediately discards remaining audio chunks of the active utterance, queued sentences, and partially buffered text without restarting the graph or reloading TTS model weights. Pairs with LMFlow's mid-stream barge-in scheduler (`lmflow-ai/lmflow#618`) and `lmflow-realtime-sinks`.
- **Immutable (atomically rolled back on change)**: `backend`, `sample_rate`, `num_threads`, `provider`, and model file paths.

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
