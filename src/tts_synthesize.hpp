#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>

#if LMFLOW_TTS_HAS_SHERPA_ONNX
#include <sherpa-onnx/c-api/c-api.h>
#endif

namespace lmflow_tts {

namespace detail {

inline std::string TrimWhitespace(const std::string& s) {
  size_t b = 0;
  while (b < s.size() &&
         (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
          s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

inline bool IsUtf8Continuation(unsigned char c) {
  return (c & 0xC0u) == 0x80u;
}

inline size_t MatchSentenceDelimiterLen(const std::string& s, size_t pos) {
  if (pos >= s.size()) return 0;
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c == '.' || c == '!' || c == '?' || c == ';' || c == '\n') {
    return 1;
  }
  // Common UTF-8 CJK sentence punctuation: 。 ！ ？ ； ：
  if (pos + 2 < s.size()) {
    const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
    if (c == 0xE3u && c1 == 0x80u && c2 == 0x82u) return 3;
    if (c == 0xEFu && c1 == 0xBCu &&
        (c2 == 0x81u || c2 == 0x9Fu || c2 == 0x9Bu || c2 == 0x9Au)) {
      return 3;
    }
  }
  return 0;
}

inline size_t SafeUtf8CutPos(const std::string& s, size_t limit) {
  if (limit >= s.size()) return s.size();
  for (size_t i = limit; i > limit / 2; --i) {
    const char ch = s[i - 1];
    if (ch == ' ' || ch == '\t' || ch == ',') {
      return i;
    }
  }
  size_t cut = limit;
  while (cut > 0 && IsUtf8Continuation(static_cast<unsigned char>(s[cut]))) {
    --cut;
  }
  return cut == 0 ? limit : cut;
}

// Deterministic, zero-dependency prosodic formant speech-cadence synthesizer.
inline std::vector<float> SynthesizeFormantSpeech(const std::string& text,
                                                  int32_t sample_rate,
                                                  int32_t speaker_id,
                                                  float speed) {
  static constexpr double kTwoPi = 6.28318530717958647692;
  static constexpr double kSpeakerPitchHz[6] = {135.0, 185.0, 115.0,
                                                220.0, 155.0, 200.0};
  const double base_f0 =
      kSpeakerPitchHz[static_cast<size_t>(std::max<int32_t>(0, speaker_id)) % 6];
  const double rate_scale =
      1.0 / std::clamp<double>(static_cast<double>(speed), 0.25, 4.0);

  std::vector<float> out;
  const double unit_sec = 0.045 * rate_scale;
  const size_t est_samples = static_cast<size_t>(
      std::max<double>(1.0, static_cast<double>(text.size()) * unit_sec *
                                static_cast<double>(sample_rate)));
  out.reserve(est_samples);

  double phase0 = 0.0;
  double phase1 = 0.0;
  double phase2 = 0.0;
  const double dt = 1.0 / static_cast<double>(sample_rate);
  const size_t n_chars = text.size();

  for (size_t i = 0; i < n_chars; ++i) {
    const unsigned char ch = static_cast<unsigned char>(text[i]);
    if (IsUtf8Continuation(ch)) continue;

    if (ch == ' ' || ch == '\t') {
      const size_t pause_n = static_cast<size_t>(
          std::max<double>(1.0, 0.025 * rate_scale * sample_rate));
      out.insert(out.end(), pause_n, 0.0f);
      continue;
    }
    if (ch == ',' || ch == ';' || ch == ':' || ch == '.' || ch == '!' ||
        ch == '?' || ch == '\n') {
      const double psec = (ch == ',' ? 0.07 : 0.14) * rate_scale;
      const size_t pause_n =
          static_cast<size_t>(std::max<double>(1.0, psec * sample_rate));
      out.insert(out.end(), pause_n, 0.0f);
      continue;
    }

    const double frac =
        n_chars > 1 ? static_cast<double>(i) / static_cast<double>(n_chars - 1)
                    : 0.0;
    const double intonation =
        1.0 + 0.08 * std::sin(3.14159265358979 * frac) - 0.06 * frac;
    const double f0 = base_f0 * intonation;
    const double f1 = 350.0 + static_cast<double>((ch * 37u) % 450u);
    const double f2 = 1100.0 + static_cast<double>((ch * 113u) % 1300u);

    const size_t seg_n = static_cast<size_t>(
        std::max<double>(16.0, unit_sec * static_cast<double>(sample_rate)));
    const size_t fade_n = std::min<size_t>(seg_n / 5, 64);

    for (size_t k = 0; k < seg_n; ++k) {
      double env = 1.0;
      if (k < fade_n) {
        env = static_cast<double>(k) / static_cast<double>(fade_n);
      } else if (k + fade_n >= seg_n) {
        env = static_cast<double>(seg_n - 1 - k) / static_cast<double>(fade_n);
      }
      phase0 += kTwoPi * f0 * dt;
      phase1 += kTwoPi * f1 * dt;
      phase2 += kTwoPi * f2 * dt;
      if (phase0 > kTwoPi) phase0 -= kTwoPi;
      if (phase1 > kTwoPi) phase1 -= kTwoPi;
      if (phase2 > kTwoPi) phase2 -= kTwoPi;

      const double carrier =
          0.45 * std::sin(phase0) + 0.35 * std::sin(phase1) +
          0.20 * std::sin(phase2);
      out.push_back(static_cast<float>(0.35 * env * carrier));
    }
  }

  if (out.empty()) {
    const size_t min_n =
        static_cast<size_t>(std::max<int32_t>(1, sample_rate / 50));
    out.assign(min_n, 0.0f);
  }
  return out;
}

}  // namespace detail

struct TtsConfig {
  std::string backend = "auto";
  int32_t sample_rate = 24000;
  int32_t num_threads = 2;
  std::string provider = "cpu";
  bool debug = false;

  std::string kokoro_model;
  std::string kokoro_voices;
  std::string kokoro_tokens;
  std::string kokoro_lexicon;
  std::string kokoro_lang;
  std::string kokoro_data_dir;

  std::string vits_model;
  std::string vits_tokens;
  std::string vits_lexicon;
  std::string vits_data_dir;
  float vits_noise_scale = 0.667f;
  float vits_noise_scale_w = 0.8f;
  float vits_length_scale = 1.0f;

  std::string matcha_acoustic_model;
  std::string matcha_vocoder;
  std::string matcha_tokens;
  std::string matcha_lexicon;
  std::string matcha_data_dir;
  float matcha_noise_scale = 0.667f;
  float matcha_length_scale = 1.0f;

  std::string kitten_model;
  std::string kitten_voices;
  std::string kitten_tokens;
  std::string kitten_lexicon;
  std::string kitten_data_dir;
  float kitten_length_scale = 1.0f;

  std::string rule_fsts;
  std::string rule_fars;
  int32_t max_num_sentences = 1;

  // Live-updatable options
  int32_t speaker_id = 0;
  float speed = 1.0f;
  float gain = 1.0f;
  float silence_scale = 0.2f;
  int32_t chunk_ms = 40;
  bool sentence_buffering = true;
  int32_t min_clause_chars = 1;
  int32_t max_clause_chars = 120;
  int64_t barge_in_generation = 0;

  bool HasSherpaModelPath() const {
    return !kokoro_model.empty() || !vits_model.empty() ||
           !matcha_acoustic_model.empty() || !kitten_model.empty();
  }
};

class TtsSynthesizeKernel final : public lmflow::Kernel {
 public:
  ~TtsSynthesizeKernel() override { DestroyEngine(); }

  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    TtsConfig parsed;
    std::string err;
    if (!ParseConfig(cc, &parsed, &err)) {
      return cc.Fail(err.c_str());
    }

    std::string resolved_backend = parsed.backend;
    if (resolved_backend == "auto") {
      resolved_backend = parsed.HasSherpaModelPath() ? "sherpa_onnx" : "synth";
    }
    if (resolved_backend != "synth" && resolved_backend != "sherpa_onnx") {
      return cc.Fail(
          ("TtsSynthesize: invalid backend '" + parsed.backend +
           "' (expected auto, synth, or sherpa_onnx)")
              .c_str());
    }

    if (resolved_backend == "sherpa_onnx") {
#if LMFLOW_TTS_HAS_SHERPA_ONNX
      if (!parsed.HasSherpaModelPath()) {
        return cc.Fail(
            "TtsSynthesize: backend='sherpa_onnx' requires one of "
            "kokoro_model, vits_model, matcha_acoustic_model, or kitten_model");
      }
      if (!CreateSherpaEngine(parsed, &err)) {
        return cc.Fail(err.c_str());
      }
      parsed.sample_rate = SherpaOnnxOfflineTtsSampleRate(sherpa_tts_);
      num_speakers_ =
          std::max<int32_t>(1, SherpaOnnxOfflineTtsNumSpeakers(sherpa_tts_));
      if (parsed.speaker_id >= num_speakers_) {
        DestroyEngine();
        return cc.Fail(("TtsSynthesize: speaker_id " +
                        std::to_string(parsed.speaker_id) +
                        " out of range [0, " + std::to_string(num_speakers_) +
                        ")")
                           .c_str());
      }
#else
      return cc.Fail(
          "TtsSynthesize: backend='sherpa_onnx' requested, but this plugin was "
          "built without sherpa-onnx (rebuild with -DSHERPA_ONNX_ROOT=...)");
#endif
    } else {
      num_speakers_ = 0;
    }

    cfg_ = std::move(parsed);
    resolved_backend_ = resolved_backend;
    ResetRunState();
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    ResetRunState();
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    TtsConfig next;
    std::string err;
    if (!ParseConfig(cc, &next, &err)) {
      return cc.Fail(err.c_str());
    }

    if (next.backend != cfg_.backend) {
      return cc.Fail("TtsSynthesize: cannot change 'backend' at runtime");
    }
    if (next.kokoro_model != cfg_.kokoro_model ||
        next.kokoro_voices != cfg_.kokoro_voices ||
        next.kokoro_tokens != cfg_.kokoro_tokens ||
        next.kokoro_lexicon != cfg_.kokoro_lexicon ||
        next.kokoro_lang != cfg_.kokoro_lang ||
        next.kokoro_data_dir != cfg_.kokoro_data_dir ||
        next.vits_model != cfg_.vits_model ||
        next.vits_tokens != cfg_.vits_tokens ||
        next.vits_lexicon != cfg_.vits_lexicon ||
        next.vits_data_dir != cfg_.vits_data_dir ||
        next.matcha_acoustic_model != cfg_.matcha_acoustic_model ||
        next.matcha_vocoder != cfg_.matcha_vocoder ||
        next.matcha_tokens != cfg_.matcha_tokens ||
        next.matcha_lexicon != cfg_.matcha_lexicon ||
        next.matcha_data_dir != cfg_.matcha_data_dir ||
        next.kitten_model != cfg_.kitten_model ||
        next.kitten_voices != cfg_.kitten_voices ||
        next.kitten_tokens != cfg_.kitten_tokens ||
        next.kitten_lexicon != cfg_.kitten_lexicon ||
        next.kitten_data_dir != cfg_.kitten_data_dir ||
        next.num_threads != cfg_.num_threads ||
        next.provider != cfg_.provider) {
      return cc.Fail(
          "TtsSynthesize: model paths, num_threads, and provider cannot be "
          "changed at runtime");
    }
    if (resolved_backend_ == "synth" && next.sample_rate != cfg_.sample_rate) {
      return cc.Fail("TtsSynthesize: cannot change 'sample_rate' at runtime");
    }
    if (resolved_backend_ == "sherpa_onnx" && num_speakers_ > 0 &&
        next.speaker_id >= num_speakers_) {
      return cc.Fail(("TtsSynthesize: speaker_id " +
                      std::to_string(next.speaker_id) + " out of range [0, " +
                      std::to_string(num_speakers_) + ")")
                         .c_str());
    }
    if (next.barge_in_generation < cfg_.barge_in_generation) {
      return cc.Fail(
          "TtsSynthesize: barge_in_generation must be non-decreasing");
    }

    const bool triggered_barge_in =
        next.barge_in_generation > cfg_.barge_in_generation;
    const int32_t keep_sr = cfg_.sample_rate;
    cfg_ = std::move(next);
    cfg_.sample_rate = keep_sr;

    if (triggered_barge_in) {
      text_accum_.clear();
      has_accum_trigger_ = false;
      pending_clauses_.clear();
      active_samples_.clear();
      active_offset_ = 0;
      active_chunk_index_ = 0;
      active_utterance_id_ = -1;
      cc.CounterAdd("TtsSynthesize.barge_ins", 1);
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const uint64_t step = cc.ContinuationStep();
    if (step == 0 && !cc.InputIsEmpty(0)) {
      const lmflow::Packet in_pkt = cc.Input(0);
      const char* text_cstr = nullptr;
      if (!in_pkt.AsStr(&text_cstr) || text_cstr == nullptr) {
        return cc.Fail("TtsSynthesize: expected LMFLOW_TYPE_STR input packet");
      }
      const std::string text(text_cstr);
      const int64_t in_ts = cc.InputTimestamp();
      const auto now = std::chrono::steady_clock::now();

      bool force_flush = false;
      bool bval = false;
      if (in_pkt.Metadata("llm.is_final", &bval) && bval) {
        force_flush = true;
      }
      if (in_pkt.Metadata("tts.flush", &bval) && bval) {
        force_flush = true;
      }

      IngestText(text, in_ts, now, force_flush);
    }

    while (active_offset_ >= active_samples_.size() && !pending_clauses_.empty()) {
      PendingClause clause = std::move(pending_clauses_.front());
      pending_clauses_.pop_front();
      if (!SynthesizeClause(cc, clause)) {
        return lmflow::Status(LMFLOW_ERR_KERNEL);
      }
    }

    if (active_offset_ >= active_samples_.size()) {
      if (step == 0 && !cc.InputIsEmpty(0)) {
        const int64_t bound = cc.InputTimestamp() + 1;
        if (!has_published_bound_ || bound > published_bound_us_) {
          published_bound_us_ = bound;
          has_published_bound_ = true;
        }
      }
      return lmflow::Status::Ok();
    }

    const int32_t sr = std::max<int32_t>(8000, cfg_.sample_rate);
    const size_t chunk_frames = static_cast<size_t>(std::max<int64_t>(
        1, (static_cast<int64_t>(sr) * cfg_.chunk_ms) / 1000));
    const size_t remaining = active_samples_.size() - active_offset_;
    const size_t emit_frames = std::min<size_t>(chunk_frames, remaining);
    const bool is_final_chunk =
        (active_offset_ + emit_frames >= active_samples_.size());

    EmitAudioChunk(cc, active_samples_.data() + active_offset_, emit_frames,
                   is_final_chunk);
    active_offset_ += emit_frames;

    if (is_final_chunk) {
      active_samples_.clear();
      active_offset_ = 0;
    }

    if (active_offset_ < active_samples_.size() || !pending_clauses_.empty()) {
      cc.ContinueStreaming();
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    if (cc.TerminationKind() != LMFLOW_TERMINATION_KIND_NORMAL) {
      return lmflow::Status::Ok();
    }
    const std::string leftover = detail::TrimWhitespace(text_accum_);
    text_accum_.clear();
    if (!leftover.empty()) {
      PendingClause clause;
      clause.text = leftover;
      clause.trigger_ts_us =
          has_published_bound_ ? published_bound_us_ : NextMonotonicTs(0);
      clause.arrival_tp = has_accum_trigger_ ? accum_arrival_tp_
                                             : std::chrono::steady_clock::now();
      pending_clauses_.push_back(std::move(clause));
      has_accum_trigger_ = false;
    }

    std::vector<float> tail;
    if (active_offset_ < active_samples_.size()) {
      tail.insert(tail.end(), active_samples_.begin() + active_offset_,
                  active_samples_.end());
      active_samples_.clear();
      active_offset_ = 0;
    }
    while (!pending_clauses_.empty()) {
      PendingClause clause = std::move(pending_clauses_.front());
      pending_clauses_.pop_front();
      if (!SynthesizeClause(cc, clause)) {
        return lmflow::Status(LMFLOW_ERR_KERNEL);
      }
      tail.insert(tail.end(), active_samples_.begin(), active_samples_.end());
      active_samples_.clear();
      active_offset_ = 0;
    }

    if (!tail.empty()) {
      EmitAudioChunk(cc, tail.data(), tail.size(), /*is_final=*/true);
    }
    return lmflow::Status::Ok();
  }

 private:
  struct PendingClause {
    std::string text;
    int64_t trigger_ts_us = 0;
    std::chrono::steady_clock::time_point arrival_tp{};
  };

  static bool ParseConfig(const lmflow::Context& cc, TtsConfig* out,
                          std::string* err) {
    TtsConfig cfg;
    cfg.backend = cc.OptionStr("backend", "auto");
    cfg.sample_rate = static_cast<int32_t>(cc.OptionI64("sample_rate", 24000));
    cfg.num_threads = static_cast<int32_t>(cc.OptionI64("num_threads", 2));
    cfg.provider = cc.OptionStr("provider", "cpu");
    cfg.debug = cc.OptionBool("debug", false);

    cfg.kokoro_model = cc.OptionStr("kokoro_model", "");
    cfg.kokoro_voices = cc.OptionStr("kokoro_voices", "");
    cfg.kokoro_tokens = cc.OptionStr("kokoro_tokens", "");
    cfg.kokoro_lexicon = cc.OptionStr("kokoro_lexicon", "");
    cfg.kokoro_lang = cc.OptionStr("kokoro_lang", "");
    cfg.kokoro_data_dir = cc.OptionStr("kokoro_data_dir", "");

    cfg.vits_model = cc.OptionStr("vits_model", "");
    cfg.vits_tokens = cc.OptionStr("vits_tokens", "");
    cfg.vits_lexicon = cc.OptionStr("vits_lexicon", "");
    cfg.vits_data_dir = cc.OptionStr("vits_data_dir", "");
    cfg.vits_noise_scale =
        static_cast<float>(cc.OptionF64("vits_noise_scale", 0.667));
    cfg.vits_noise_scale_w =
        static_cast<float>(cc.OptionF64("vits_noise_scale_w", 0.8));
    cfg.vits_length_scale =
        static_cast<float>(cc.OptionF64("vits_length_scale", 1.0));

    cfg.matcha_acoustic_model = cc.OptionStr("matcha_acoustic_model", "");
    cfg.matcha_vocoder = cc.OptionStr("matcha_vocoder", "");
    cfg.matcha_tokens = cc.OptionStr("matcha_tokens", "");
    cfg.matcha_lexicon = cc.OptionStr("matcha_lexicon", "");
    cfg.matcha_data_dir = cc.OptionStr("matcha_data_dir", "");
    cfg.matcha_noise_scale =
        static_cast<float>(cc.OptionF64("matcha_noise_scale", 0.667));
    cfg.matcha_length_scale =
        static_cast<float>(cc.OptionF64("matcha_length_scale", 1.0));

    cfg.kitten_model = cc.OptionStr("kitten_model", "");
    cfg.kitten_voices = cc.OptionStr("kitten_voices", "");
    cfg.kitten_tokens = cc.OptionStr("kitten_tokens", "");
    cfg.kitten_lexicon = cc.OptionStr("kitten_lexicon", "");
    cfg.kitten_data_dir = cc.OptionStr("kitten_data_dir", "");
    cfg.kitten_length_scale =
        static_cast<float>(cc.OptionF64("kitten_length_scale", 1.0));

    cfg.rule_fsts = cc.OptionStr("rule_fsts", "");
    cfg.rule_fars = cc.OptionStr("rule_fars", "");
    cfg.max_num_sentences =
        static_cast<int32_t>(cc.OptionI64("max_num_sentences", 1));

    cfg.speaker_id = static_cast<int32_t>(cc.OptionI64("speaker_id", 0));
    cfg.speed = static_cast<float>(cc.OptionF64("speed", 1.0));
    cfg.gain = static_cast<float>(cc.OptionF64("gain", 1.0));
    cfg.silence_scale = static_cast<float>(cc.OptionF64("silence_scale", 0.2));
    cfg.chunk_ms = static_cast<int32_t>(cc.OptionI64("chunk_ms", 40));
    cfg.sentence_buffering = cc.OptionBool("sentence_buffering", true);
    cfg.min_clause_chars =
        static_cast<int32_t>(cc.OptionI64("min_clause_chars", 1));
    cfg.max_clause_chars =
        static_cast<int32_t>(cc.OptionI64("max_clause_chars", 120));
    cfg.barge_in_generation = cc.OptionI64("barge_in_generation", 0);

    if (cfg.sample_rate < 8000 || cfg.sample_rate > 192000) {
      *err = "TtsSynthesize: sample_rate must be in [8000, 192000]";
      return false;
    }
    if (cfg.num_threads < 1 || cfg.num_threads > 256) {
      *err = "TtsSynthesize: num_threads must be in [1, 256]";
      return false;
    }
    if (cfg.speaker_id < 0) {
      *err = "TtsSynthesize: speaker_id must be >= 0";
      return false;
    }
    if (!std::isfinite(cfg.speed) || cfg.speed < 0.25f || cfg.speed > 4.0f) {
      *err = "TtsSynthesize: speed must be finite and in [0.25, 4.0]";
      return false;
    }
    if (!std::isfinite(cfg.gain) || cfg.gain < 0.0f || cfg.gain > 4.0f) {
      *err = "TtsSynthesize: gain must be finite and in [0.0, 4.0]";
      return false;
    }
    if (!std::isfinite(cfg.silence_scale) || cfg.silence_scale < 0.0f ||
        cfg.silence_scale > 5.0f) {
      *err = "TtsSynthesize: silence_scale must be finite and in [0.0, 5.0]";
      return false;
    }
    if (cfg.chunk_ms < 10 || cfg.chunk_ms > 2000) {
      *err = "TtsSynthesize: chunk_ms must be in [10, 2000]";
      return false;
    }
    if (cfg.min_clause_chars < 1) {
      *err = "TtsSynthesize: min_clause_chars must be >= 1";
      return false;
    }
    if (cfg.max_clause_chars < cfg.min_clause_chars) {
      *err = "TtsSynthesize: max_clause_chars must be >= min_clause_chars";
      return false;
    }
    if (cfg.barge_in_generation < 0) {
      *err = "TtsSynthesize: barge_in_generation must be >= 0";
      return false;
    }
    *out = std::move(cfg);
    return true;
  }

#if LMFLOW_TTS_HAS_SHERPA_ONNX
  bool CreateSherpaEngine(const TtsConfig& cfg, std::string* err) {
    SherpaOnnxOfflineTtsConfig scfg;
    std::memset(&scfg, 0, sizeof(scfg));

    scfg.model.num_threads = cfg.num_threads;
    scfg.model.debug = cfg.debug ? 1 : 0;
    scfg.model.provider = cfg.provider.c_str();

    if (!cfg.kokoro_model.empty()) {
      scfg.model.kokoro.model = cfg.kokoro_model.c_str();
      scfg.model.kokoro.voices = cfg.kokoro_voices.c_str();
      scfg.model.kokoro.tokens = cfg.kokoro_tokens.c_str();
      scfg.model.kokoro.lexicon = cfg.kokoro_lexicon.c_str();
      scfg.model.kokoro.lang = cfg.kokoro_lang.c_str();
      scfg.model.kokoro.data_dir = cfg.kokoro_data_dir.c_str();
      scfg.model.kokoro.length_scale = 1.0f;
    } else if (!cfg.vits_model.empty()) {
      scfg.model.vits.model = cfg.vits_model.c_str();
      scfg.model.vits.tokens = cfg.vits_tokens.c_str();
      scfg.model.vits.lexicon = cfg.vits_lexicon.c_str();
      scfg.model.vits.data_dir = cfg.vits_data_dir.c_str();
      scfg.model.vits.noise_scale = cfg.vits_noise_scale;
      scfg.model.vits.noise_scale_w = cfg.vits_noise_scale_w;
      scfg.model.vits.length_scale = cfg.vits_length_scale;
    } else if (!cfg.matcha_acoustic_model.empty()) {
      scfg.model.matcha.acoustic_model = cfg.matcha_acoustic_model.c_str();
      scfg.model.matcha.vocoder = cfg.matcha_vocoder.c_str();
      scfg.model.matcha.tokens = cfg.matcha_tokens.c_str();
      scfg.model.matcha.lexicon = cfg.matcha_lexicon.c_str();
      scfg.model.matcha.data_dir = cfg.matcha_data_dir.c_str();
      scfg.model.matcha.noise_scale = cfg.matcha_noise_scale;
      scfg.model.matcha.length_scale = cfg.matcha_length_scale;
    } else if (!cfg.kitten_model.empty()) {
      scfg.model.kitten.model = cfg.kitten_model.c_str();
      scfg.model.kitten.voices = cfg.kitten_voices.c_str();
      scfg.model.kitten.tokens = cfg.kitten_tokens.c_str();
      scfg.model.kitten.lexicon = cfg.kitten_lexicon.c_str();
      scfg.model.kitten.data_dir = cfg.kitten_data_dir.c_str();
      scfg.model.kitten.length_scale = cfg.kitten_length_scale;
    }

    scfg.rule_fsts = cfg.rule_fsts.c_str();
    scfg.rule_fars = cfg.rule_fars.c_str();
    scfg.max_num_sentences = std::max<int32_t>(1, cfg.max_num_sentences);
    scfg.silence_scale = cfg.silence_scale;

    sherpa_tts_ = SherpaOnnxCreateOfflineTts(&scfg);
    if (sherpa_tts_ == nullptr) {
      *err = "TtsSynthesize: SherpaOnnxCreateOfflineTts failed (check model/tokens/voices paths)";
      return false;
    }
    return true;
  }
#endif

  void DestroyEngine() {
#if LMFLOW_TTS_HAS_SHERPA_ONNX
    if (sherpa_tts_ != nullptr) {
      SherpaOnnxDestroyOfflineTts(sherpa_tts_);
      sherpa_tts_ = nullptr;
    }
#endif
  }

  void ResetRunState() {
    text_accum_.clear();
    has_accum_trigger_ = false;
    accum_trigger_ts_us_ = 0;
    pending_clauses_.clear();
    active_samples_.clear();
    active_offset_ = 0;
    active_chunk_index_ = 0;
    active_utterance_id_ = -1;
    next_utterance_id_ = 0;
    active_ttfa_ms_ = 0.0;
    active_rtf_ = 0.0;
    has_last_emitted_ts_ = false;
    last_emitted_ts_us_ = 0;
    has_published_bound_ = false;
    published_bound_us_ = 0;
    active_cursor_ts_us_ = 0;
  }

  int64_t NextMonotonicTs(int64_t requested_ts_us) {
    int64_t ts = requested_ts_us;
    if (has_published_bound_ && ts < published_bound_us_) {
      ts = published_bound_us_;
    }
    if (has_last_emitted_ts_ && ts <= last_emitted_ts_us_) {
      ts = last_emitted_ts_us_ + 1;
    }
    return ts;
  }

  void IngestText(const std::string& incoming, int64_t ts_us,
                  std::chrono::steady_clock::time_point arrival_tp,
                  bool force_flush) {
    if (!cfg_.sentence_buffering) {
      const std::string trimmed = detail::TrimWhitespace(incoming);
      if (!trimmed.empty()) {
        pending_clauses_.push_back(PendingClause{trimmed, ts_us, arrival_tp});
      }
      return;
    }

    if (!incoming.empty()) {
      if (!has_accum_trigger_) {
        has_accum_trigger_ = true;
        accum_trigger_ts_us_ = ts_us;
        accum_arrival_tp_ = arrival_tp;
      }
      text_accum_ += incoming;
    }

    while (!text_accum_.empty()) {
      size_t split_end = 0;
      for (size_t i = 0; i < text_accum_.size(); ) {
        const size_t dlen = detail::MatchSentenceDelimiterLen(text_accum_, i);
        if (dlen > 0 &&
            static_cast<int32_t>(i + dlen) >= cfg_.min_clause_chars) {
          split_end = i + dlen;
          break;
        }
        ++i;
      }

      if (split_end == 0 &&
          static_cast<int32_t>(text_accum_.size()) >= cfg_.max_clause_chars) {
        split_end = detail::SafeUtf8CutPos(
            text_accum_, static_cast<size_t>(cfg_.max_clause_chars));
      }

      if (split_end == 0) {
        break;
      }

      const std::string raw_clause = text_accum_.substr(0, split_end);
      text_accum_.erase(0, split_end);
      const std::string clause = detail::TrimWhitespace(raw_clause);
      if (!clause.empty()) {
        pending_clauses_.push_back(PendingClause{
            clause,
            ts_us,
            has_accum_trigger_ ? accum_arrival_tp_ : arrival_tp,
        });
      }
      if (!text_accum_.empty()) {
        accum_trigger_ts_us_ = ts_us;
        accum_arrival_tp_ = arrival_tp;
      } else {
        has_accum_trigger_ = false;
      }
    }

    if (force_flush && !text_accum_.empty()) {
      const std::string clause = detail::TrimWhitespace(text_accum_);
      text_accum_.clear();
      if (!clause.empty()) {
        pending_clauses_.push_back(PendingClause{
            clause,
            ts_us,
            has_accum_trigger_ ? accum_arrival_tp_ : arrival_tp,
        });
      }
      has_accum_trigger_ = false;
    }
  }

  bool SynthesizeClause(lmflow::Context& cc, const PendingClause& clause) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> samples;

    if (resolved_backend_ == "sherpa_onnx") {
#if LMFLOW_TTS_HAS_SHERPA_ONNX
      SherpaOnnxGenerationConfig gcfg;
      std::memset(&gcfg, 0, sizeof(gcfg));
      gcfg.sid = cfg_.speaker_id;
      gcfg.speed = cfg_.speed;
      gcfg.silence_scale = cfg_.silence_scale;

      const SherpaOnnxGeneratedAudio* audio =
          SherpaOnnxOfflineTtsGenerateWithConfig(sherpa_tts_,
                                                 clause.text.c_str(), &gcfg,
                                                 nullptr, nullptr);
      if (audio == nullptr) {
        cc.SetError(
            "TtsSynthesize: SherpaOnnxOfflineTtsGenerateWithConfig failed");
        return false;
      }
      if (audio->samples != nullptr && audio->n > 0) {
        samples.assign(audio->samples, audio->samples + audio->n);
      }
      if (audio->sample_rate > 0) {
        cfg_.sample_rate = audio->sample_rate;
      }
      SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
#else
      cc.SetError("TtsSynthesize: sherpa_onnx backend not compiled in");
      return false;
#endif
    } else {
      samples = detail::SynthesizeFormantSpeech(
          clause.text, cfg_.sample_rate, cfg_.speaker_id, cfg_.speed);
    }

    if (cfg_.gain != 1.0f) {
      for (float& s : samples) {
        s = std::clamp(s * cfg_.gain, -1.0f, 1.0f);
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const int64_t synth_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const int64_t ttfa_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 -
                                                              clause.arrival_tp)
            .count();

    const double audio_sec =
        static_cast<double>(samples.size()) /
        static_cast<double>(std::max<int32_t>(1, cfg_.sample_rate));
    active_ttfa_ms_ =
        static_cast<double>(std::max<int64_t>(0, ttfa_us)) / 1000.0;
    active_rtf_ = audio_sec > 0.0
                      ? (static_cast<double>(synth_us) / 1e6) / audio_sec
                      : 0.0;

    active_samples_ = std::move(samples);
    active_offset_ = 0;
    active_chunk_index_ = 0;
    active_utterance_id_ = next_utterance_id_++;
    active_cursor_ts_us_ = NextMonotonicTs(clause.trigger_ts_us);

    cc.CounterAdd("TtsSynthesize.utterances", 1);
    cc.CounterAdd("TtsSynthesize.samples_generated",
                  static_cast<int64_t>(active_samples_.size()));
    cc.CounterAdd("TtsSynthesize.synth_us_total", synth_us);
    return true;
  }

  void EmitAudioChunk(lmflow::Context& cc, const float* samples, size_t frames,
                      bool is_final) {
    const int64_t shape[2] = {static_cast<int64_t>(frames), 1};
    const int64_t emit_ts = NextMonotonicTs(active_cursor_ts_us_);
    LMFlowBuffer buf{};
    lmflow::Packet pkt =
        lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &buf).At(emit_ts);
    if (frames > 0 && buf.data != nullptr) {
      std::memcpy(buf.data, samples, frames * sizeof(float));
    }

    pkt.SetMetadata("audio.sample_rate", static_cast<int64_t>(cfg_.sample_rate));
    pkt.SetMetadata("audio.channels", static_cast<int64_t>(1));
    pkt.SetMetadata("audio.sample_format", "f32");

    pkt.SetMetadata("tts.backend", resolved_backend_.c_str());
    pkt.SetMetadata("tts.utterance_id", active_utterance_id_);
    pkt.SetMetadata("tts.chunk_index", active_chunk_index_);
    pkt.SetMetadata("tts.is_final", is_final);
    pkt.SetMetadata("tts.speaker_id", static_cast<int64_t>(cfg_.speaker_id));
    pkt.SetMetadata("tts.speed", static_cast<double>(cfg_.speed));
    pkt.SetMetadata("tts.generation", cfg_.barge_in_generation);
    if (active_chunk_index_ == 0) {
      pkt.SetMetadata("tts.ttfa_ms", active_ttfa_ms_);
    }
    if (is_final) {
      pkt.SetMetadata("tts.rtf", active_rtf_);
    }

    cc.Emit(0, std::move(pkt));
    cc.CounterAdd("TtsSynthesize.chunks_emitted", 1);

    last_emitted_ts_us_ = emit_ts;
    has_last_emitted_ts_ = true;
    const int64_t dur_us = std::max<int64_t>(
        1, (static_cast<int64_t>(frames) * 1000000LL) /
               std::max<int32_t>(1, cfg_.sample_rate));
    active_cursor_ts_us_ = emit_ts + dur_us;
    ++active_chunk_index_;
  }

  TtsConfig cfg_{};
  std::string resolved_backend_ = "synth";
  int32_t num_speakers_ = 0;

#if LMFLOW_TTS_HAS_SHERPA_ONNX
  const SherpaOnnxOfflineTts* sherpa_tts_ = nullptr;
#endif

  std::string text_accum_;
  bool has_accum_trigger_ = false;
  int64_t accum_trigger_ts_us_ = 0;
  std::chrono::steady_clock::time_point accum_arrival_tp_{};

  std::deque<PendingClause> pending_clauses_;
  std::vector<float> active_samples_;
  size_t active_offset_ = 0;
  int64_t active_chunk_index_ = 0;
  int64_t active_utterance_id_ = -1;
  int64_t next_utterance_id_ = 0;
  double active_ttfa_ms_ = 0.0;
  double active_rtf_ = 0.0;

  bool has_last_emitted_ts_ = false;
  int64_t last_emitted_ts_us_ = 0;
  bool has_published_bound_ = false;
  int64_t published_bound_us_ = 0;
  int64_t active_cursor_ts_us_ = 0;
};

}  // namespace lmflow_tts
