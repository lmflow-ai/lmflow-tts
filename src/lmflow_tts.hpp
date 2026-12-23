#pragma once

namespace lmflow_tts {

// Registers TtsSynthesize, TextStreamSource, and WavAudioSink into the
// statically linked LMFlow Core registry (for Android/iOS/embedded C++ hosts).
// Returns 0 on success.
int RegisterStaticKernels();

}  // namespace lmflow_tts
