#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_tts {

// Lightweight RIFF/WAVE writer sink for LMFlow F32 [frames, channels] audio
// streams. Auto-discovers sample rate from packet metadata audio.sample_rate
// and writes PCM16 (default) or IEEE float32 WAV on EndRun.
class WavAudioSinkKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    output_path_ = cc.OptionStr("output_path", "");
    default_sample_rate_ =
        static_cast<int32_t>(cc.OptionI64("sample_rate", 24000));
    format_ = cc.OptionStr("format", "pcm16");
    if (format_ != "pcm16" && format_ != "f32") {
      return cc.Fail("WavAudioSink: format must be 'pcm16' or 'f32'");
    }
    if (default_sample_rate_ < 8000 || default_sample_rate_ > 192000) {
      return cc.Fail("WavAudioSink: sample_rate must be in [8000, 192000]");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    samples_.clear();
    sample_rate_ = default_sample_rate_;
    channels_ = 1;
    has_format_ = false;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    LMFlowBuffer buf{};
    if (!pkt.AsBuffer(&buf) || buf.dtype != LMFLOW_DTYPE_F32) {
      return cc.Fail("WavAudioSink: expected LMFLOW_DTYPE_F32 audio buffer");
    }
    if (buf.ndim < 1 || buf.ndim > 2) {
      return cc.Fail("WavAudioSink: expected 1D [frames] or 2D [frames, ch] buffer");
    }
    const int64_t frames = buf.shape[0];
    const int64_t ch = buf.ndim == 2 ? buf.shape[1] : 1;
    if (frames < 0 || ch < 1 || ch > 8) {
      return cc.Fail("WavAudioSink: invalid audio buffer shape");
    }

    int64_t sr_meta = 0;
    if (pkt.Metadata("audio.sample_rate", &sr_meta) && sr_meta >= 8000 &&
        sr_meta <= 192000) {
      if (!has_format_) {
        sample_rate_ = static_cast<int32_t>(sr_meta);
      }
    }
    if (!has_format_) {
      channels_ = static_cast<int32_t>(ch);
      has_format_ = true;
    } else if (ch != channels_) {
      return cc.Fail("WavAudioSink: channel count changed mid-stream");
    }

    const size_t total = static_cast<size_t>(frames * ch);
    if (total > 0 && buf.data != nullptr) {
      const float* src = static_cast<const float*>(buf.data);
      samples_.insert(samples_.end(), src, src + total);
    }

    cc.CounterAdd("WavAudioSink.chunks", 1);
    cc.CounterAdd("WavAudioSink.frames", frames);
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    if (output_path_.empty()) {
      return lmflow::Status::Ok();
    }
    if (!WriteWav(output_path_, samples_, sample_rate_, channels_,
                  format_ == "f32")) {
      return cc.Fail(
          ("WavAudioSink: failed to write WAV file '" + output_path_ + "'")
              .c_str());
    }
    return lmflow::Status::Ok();
  }

 private:
  static void PutLe16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  }
  static void PutLe32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  }

  static bool WriteWav(const std::string& path, const std::vector<float>& pcm,
                       int32_t sample_rate, int32_t channels, bool ieee_float) {
    const uint16_t audio_format = ieee_float ? 3u : 1u;
    const uint16_t bits_per_sample = ieee_float ? 32u : 16u;
    const uint16_t block_align =
        static_cast<uint16_t>(channels * (bits_per_sample / 8));
    const uint32_t byte_rate =
        static_cast<uint32_t>(sample_rate) * block_align;
    const uint32_t data_bytes =
        static_cast<uint32_t>(pcm.size() * (bits_per_sample / 8));

    std::vector<uint8_t> hdr;
    hdr.reserve(44);
    hdr.insert(hdr.end(), {'R', 'I', 'F', 'F'});
    PutLe32(hdr, 36u + data_bytes);
    hdr.insert(hdr.end(), {'W', 'A', 'V', 'E'});
    hdr.insert(hdr.end(), {'f', 'm', 't', ' '});
    PutLe32(hdr, 16u);
    PutLe16(hdr, audio_format);
    PutLe16(hdr, static_cast<uint16_t>(channels));
    PutLe32(hdr, static_cast<uint32_t>(sample_rate));
    PutLe32(hdr, byte_rate);
    PutLe16(hdr, block_align);
    PutLe16(hdr, bits_per_sample);
    hdr.insert(hdr.end(), {'d', 'a', 't', 'a'});
    PutLe32(hdr, data_bytes);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(hdr.data()),
              static_cast<std::streamsize>(hdr.size()));

    if (ieee_float) {
      if (!pcm.empty()) {
        ofs.write(reinterpret_cast<const char*>(pcm.data()),
                  static_cast<std::streamsize>(pcm.size() * sizeof(float)));
      }
    } else {
      std::vector<int16_t> s16(pcm.size());
      for (size_t i = 0; i < pcm.size(); ++i) {
        const float clamped = std::clamp(pcm[i], -1.0f, 1.0f);
        s16[i] = static_cast<int16_t>(std::lrint(clamped * 32767.0f));
      }
      if (!s16.empty()) {
        ofs.write(reinterpret_cast<const char*>(s16.data()),
                  static_cast<std::streamsize>(s16.size() * sizeof(int16_t)));
      }
    }
    return ofs.good();
  }

  std::string output_path_;
  int32_t default_sample_rate_ = 24000;
  std::string format_ = "pcm16";
  int32_t sample_rate_ = 24000;
  int32_t channels_ = 1;
  bool has_format_ = false;
  std::vector<float> samples_;
};

}  // namespace lmflow_tts
