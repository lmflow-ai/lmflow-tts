#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "text_stream_source.hpp"
#include "tts_synthesize.hpp"
#include "wav_audio_sink.hpp"

namespace {

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

void TestStreamingGraphAndWavOutput() {
  const std::string wav_path =
      (std::filesystem::temp_directory_path() / "lmflow_tts_test_out.wav").generic_string();
  std::remove(wav_path.c_str());

  const std::string yaml = R"(
output_ports:
  - audio_out
nodes:
  - name: src
    kernel: TextStreamSource
    output_ports: [tokens]
    options:
      text: "Hello world. Streaming audio works!"
      words_per_token: 1
      ts_step_us: 15000
  - name: tts
    kernel: TtsSynthesize
    input_ports: [tokens]
    output_ports: [audio_out]
    options:
      backend: synth
      sample_rate: 24000
      chunk_ms: 40
      speaker_id: 1
      speed: 1.25
      sentence_buffering: true
  - name: wav
    kernel: WavAudioSink
    input_ports: [audio_out]
    options:
      output_path: ")" + wav_path + R"("
      format: pcm16
)";

  auto graph = lmflow::Graph::from_yaml(yaml.c_str());
  auto poller = graph.add_poller("audio_out");
  CHECK(graph.start().ok());

  std::vector<int64_t> timestamps;
  int64_t total_frames = 0;
  int utterances_final = 0;
  int saw_ttfa = 0;

  while (auto opt = poller.next()) {
    const lmflow::Packet& pkt = *opt;
    LMFlowBuffer buf{};
    CHECK(pkt.AsBuffer(&buf));
    CHECK(buf.dtype == LMFLOW_DTYPE_F32);
    CHECK(buf.ndim == 2 && buf.shape[1] == 1 && buf.shape[0] > 0);
    total_frames += buf.shape[0];

    const int64_t ts = pkt.Timestamp();
    if (!timestamps.empty()) {
      CHECK(ts > timestamps.back());
    }
    timestamps.push_back(ts);

    int64_t sr = 0;
    int64_t ch = 0;
    CHECK(pkt.Metadata("audio.sample_rate", &sr) && sr == 24000);
    CHECK(pkt.Metadata("audio.channels", &ch) && ch == 1);
    const char* fmt = nullptr;
    CHECK(pkt.Metadata("audio.sample_format", &fmt) && std::strcmp(fmt, "f32") == 0);

    double ttfa = -1.0;
    if (pkt.Metadata("tts.ttfa_ms", &ttfa)) {
      CHECK(ttfa >= 0.0);
      ++saw_ttfa;
    }
    bool is_final = false;
    if (pkt.Metadata("tts.is_final", &is_final) && is_final) {
      ++utterances_final;
      double rtf = -1.0;
      CHECK(pkt.Metadata("tts.rtf", &rtf) && rtf >= 0.0);
    }
  }

  CHECK(graph.wait_done().ok());
  CHECK(timestamps.size() > 6);
  CHECK(total_frames > 10000);
  CHECK(utterances_final == 2);
  CHECK(saw_ttfa == 2);

  std::ifstream ifs(wav_path, std::ios::binary);
  CHECK(ifs.good());
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
  CHECK(bytes.size() == 44u + static_cast<size_t>(total_frames) * 2u);
  CHECK(std::memcmp(bytes.data(), "RIFF", 4) == 0);
  CHECK(std::memcmp(bytes.data() + 8, "WAVEfmt ", 8) == 0);
  CHECK(std::memcmp(bytes.data() + 36, "data", 4) == 0);
  std::remove(wav_path.c_str());

  CHECK(graph.reset().ok());
  CHECK(graph.start().ok());
  int rerun_chunks = 0;
  while (auto opt = poller.next()) {
    CHECK(!opt->IsEmpty());
    ++rerun_chunks;
  }
  CHECK(graph.wait_done().ok());
  CHECK(rerun_chunks == static_cast<int>(timestamps.size()));
  std::cout << "[PASS] TestStreamingGraphAndWavOutput (" << timestamps.size()
            << " chunks, " << total_frames << " frames)\n";
}

void TestCjkBufferingAndEndRunFlush() {
  const std::string yaml = R"(
input_ports:
  - text_in
output_ports:
  - audio_out
nodes:
  - name: tts
    kernel: TtsSynthesize
    input_ports: [text_in]
    output_ports: [audio_out]
    options:
      backend: synth
      sample_rate: 16000
      chunk_ms: 50
      sentence_buffering: true
)";
  auto graph = lmflow::Graph::from_yaml(yaml.c_str());
  auto poller = graph.add_poller("audio_out");
  CHECK(graph.start().ok());

  auto in = graph.input("text_in");
  CHECK(in.send(lmflow::Packet::FromStr("你好").At(1000)).ok());
  CHECK(in.send(lmflow::Packet::FromStr("世界。第二").At(2000)).ok());
  CHECK(in.send(lmflow::Packet::FromStr("句！尾段").At(3000)).ok());
  CHECK(graph.close_input("text_in").ok());

  int final_count = 0;
  int chunk_count = 0;
  int64_t prev_ts = -1;
  while (auto opt = poller.next()) {
    const lmflow::Packet& pkt = *opt;
    ++chunk_count;
    CHECK(pkt.Timestamp() > prev_ts);
    prev_ts = pkt.Timestamp();
    bool is_final = false;
    if (pkt.Metadata("tts.is_final", &is_final) && is_final) {
      ++final_count;
    }
  }
  CHECK(graph.wait_done().ok());
  CHECK(chunk_count >= 3);
  CHECK(final_count == 3);
  std::cout << "[PASS] TestCjkBufferingAndEndRunFlush (" << chunk_count
            << " chunks, 3 clauses incl. EndRun flush)\n";
}

void TestLiveOptionsRollbackAndBargeIn() {
  const std::string yaml = R"(
input_ports:
  - text_in
output_ports:
  - audio_out
nodes:
  - name: tts
    kernel: TtsSynthesize
    input_ports: [text_in]
    output_ports: [audio_out]
    options:
      backend: synth
      sample_rate: 24000
      chunk_ms: 40
      speaker_id: 0
      speed: 1.0
      barge_in_generation: 0
)";
  auto graph = lmflow::Graph::from_yaml(yaml.c_str());
  auto poller = graph.add_poller("audio_out");
  CHECK(graph.start().ok());

  uint64_t v1 = 0;
  CHECK(graph.update_node_options_ex(
      "tts", R"({"speaker_id": 3, "speed": 1.5, "gain": 0.8})",
      LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &v1).ok());
  CHECK(v1 >= 1);

  auto in = graph.input("text_in");
  auto p1 = lmflow::Packet::FromStr("First reply.").At(1000);
  p1.SetMetadata("llm.is_final", true);
  CHECK(in.send(std::move(p1)).ok());

  int64_t first_utt_chunks = 0;
  while (true) {
    auto opt = poller.next();
    CHECK(opt.has_value());
    const lmflow::Packet& pkt = *opt;
    ++first_utt_chunks;
    int64_t sid = -1;
    double spd = 0.0;
    CHECK(pkt.Metadata("tts.speaker_id", &sid) && sid == 3);
    CHECK(pkt.Metadata("tts.speed", &spd) && std::fabs(spd - 1.5) < 1e-3);
    bool fin = false;
    if (pkt.Metadata("tts.is_final", &fin) && fin) break;
  }
  CHECK(first_utt_chunks >= 2);

  // Immutable option change rolls back without breaking the stream.
  CHECK(graph.update_node_options("tts", R"({"sample_rate": 48000})").ok());
  auto p2 = lmflow::Packet::FromStr("Still ok.").At(500000);
  p2.SetMetadata("llm.is_final", true);
  CHECK(in.send(std::move(p2)).ok());

  while (true) {
    auto opt = poller.next();
    CHECK(opt.has_value());
    const lmflow::Packet& pkt = *opt;
    int64_t sr = 0;
    CHECK(pkt.Metadata("audio.sample_rate", &sr) && sr == 24000);
    bool fin = false;
    if (pkt.Metadata("tts.is_final", &fin) && fin) break;
  }
  CHECK(graph.close_input("text_in").ok());
  CHECK(graph.wait_done().ok());

  // Barge-in drops partial buffered text and bumps generation.
  auto g2 = lmflow::Graph::from_yaml(yaml.c_str());
  auto poll2 = g2.add_poller("audio_out");
  CHECK(g2.start().ok());
  auto in2 = g2.input("text_in");

  CHECK(in2.send(lmflow::Packet::FromStr("stale interrupted fragment").At(1000)).ok());
  CHECK(g2.wait_until_idle().ok());
  CHECK(g2.update_node_options("tts", R"({"barge_in_generation": 1, "speaker_id": 2})").ok());
  auto fresh = lmflow::Packet::FromStr("Fresh.").At(50000);
  fresh.SetMetadata("llm.is_final", true);
  CHECK(in2.send(std::move(fresh)).ok());
  CHECK(g2.close_input("text_in").ok());

  int fresh_utterances = 0;
  while (auto opt = poll2.next()) {
    const lmflow::Packet& pkt = *opt;
    int64_t gen = -1;
    int64_t sid = -1;
    CHECK(pkt.Metadata("tts.generation", &gen) && gen == 1);
    CHECK(pkt.Metadata("tts.speaker_id", &sid) && sid == 2);
    bool fin = false;
    if (pkt.Metadata("tts.is_final", &fin) && fin) ++fresh_utterances;
  }
  CHECK(g2.wait_done().ok());
  CHECK(fresh_utterances == 1);
  std::cout << "[PASS] TestLiveOptionsRollbackAndBargeIn\n";
}

void TestSherpaValidationErrorPath() {
  const char* bad_yaml = R"(
input_ports:
  - text_in
output_ports:
  - audio_out
nodes:
  - name: tts
    kernel: TtsSynthesize
    input_ports: [text_in]
    output_ports: [audio_out]
    options:
      backend: sherpa_onnx
      kokoro_model: /nonexistent/kokoro.onnx
)";
  auto g = lmflow::Graph::from_yaml(bad_yaml);
  CHECK(!g.start().ok());
  std::cout << "[PASS] TestSherpaValidationErrorPath\n";
}

}  // namespace

int main() {
  CHECK(lmflow::RegisterKernel<lmflow_tts::TtsSynthesizeKernel>("TtsSynthesize") == 0);
  CHECK(lmflow::RegisterKernel<lmflow_tts::TextStreamSourceKernel>("TextStreamSource") == 0);
  CHECK(lmflow::RegisterKernel<lmflow_tts::WavAudioSinkKernel>("WavAudioSink") == 0);

  TestStreamingGraphAndWavOutput();
  TestCjkBufferingAndEndRunFlush();
  TestLiveOptionsRollbackAndBargeIn();
  TestSherpaValidationErrorPath();
  std::cout << "All lmflow-tts C++ kernel tests passed!\n";
  return 0;
}
