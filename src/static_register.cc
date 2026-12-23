#include "lmflow_tts.hpp"
#include "text_stream_source.hpp"
#include "tts_synthesize.hpp"
#include "wav_audio_sink.hpp"

namespace lmflow_tts {

int RegisterStaticKernels() {
  if (lmflow::RegisterKernel<TtsSynthesizeKernel>("TtsSynthesize") != 0) {
    return -1;
  }
  if (lmflow::RegisterKernel<TextStreamSourceKernel>("TextStreamSource") != 0) {
    return -1;
  }
  if (lmflow::RegisterKernel<WavAudioSinkKernel>("WavAudioSink") != 0) {
    return -1;
  }
  return 0;
}

}  // namespace lmflow_tts
