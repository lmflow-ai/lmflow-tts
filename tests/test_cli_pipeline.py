#!/usr/bin/env python3
"""End-to-end CLI smoke test for lmflow-tts Plugin ABI v3."""

import os
import pathlib
import struct
import subprocess
import sys
import tempfile


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: test_cli_pipeline.py <lmflow_bin> <plugin_dir> <pipeline_yaml>", file=sys.stderr)
        return 2
    lmflow_bin, plugin_dir, pipeline_yaml = sys.argv[1], sys.argv[2], sys.argv[3]
    env = os.environ.copy()
    env["LMFLOW_KERNEL_PATH"] = plugin_dir

    contracts = subprocess.run(
        [lmflow_bin, "kernels", "--contracts"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    for kernel_name in ("TtsSynthesize", "TextStreamSource", "WavAudioSink"):
        assert kernel_name in contracts.stdout, (
            f'missing {kernel_name} in lmflow kernels --contracts:\n{contracts.stdout}'
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_wav = pathlib.Path(tmpdir) / "speech.wav"
        run = subprocess.run(
            [
                lmflow_bin,
                "run",
                pipeline_yaml,
                "--",
                f"output_wav={out_wav.as_posix()}",
                "text=Hello LMFlow! Streaming TTS works smoothly.",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert out_wav.exists(), f'WAV output missing. stdout={run.stdout} stderr={run.stderr}'
        raw = out_wav.read_bytes()
        assert len(raw) > 4400, f'WAV too small: {len(raw)} bytes'
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
        channels, sample_rate = struct.unpack_from("<HI", raw, 22)
        assert channels == 1 and sample_rate == 24000, (
            f'unexpected WAV header channels={channels} sample_rate={sample_rate}'
        )
        print(f'[PASS] CLI smoke wrote {len(raw)} bytes WAV ({sample_rate}Hz mono)')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
