#include <lmflow/plugin.hpp>

#include "text_stream_source.hpp"
#include "tts_synthesize.hpp"
#include "wav_audio_sink.hpp"

using lmflow_tts::TextStreamSourceKernel;
using lmflow_tts::TtsSynthesizeKernel;
using lmflow_tts::WavAudioSinkKernel;

LMFLOW_REGISTER_KERNEL_AS(TtsSynthesizeKernel, "TtsSynthesize");
LMFLOW_REGISTER_KERNEL_AS(TextStreamSourceKernel, "TextStreamSource");
LMFLOW_REGISTER_KERNEL_AS(WavAudioSinkKernel, "WavAudioSink");

LMFLOW_DEFINE_KERNEL_PLUGIN()
