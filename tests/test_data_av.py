"""The clip stages, on clips whose frames and sound carry their own index.

Every frame of the synthesized clip is a flat grey of five times its index,
and the sound under frame f is the constant sample 100 f, so a record says
which frames it holds and which frames its sound is under. The clips are
muxed losslessly in AVI (ffv1 video, PCM sound at the reader's rate), where
ffmpeg's seek into the PCM track is sample-exact, so the sound comes back
sample for sample, beyond aligned. The readers need moviepy, the `av` extra,
and its bundled ffmpeg writes the fixtures, so nothing here depends on a
binary on PATH.
"""

import subprocess

import moviepy.config as moviepy_config
import numpy as np

FPS = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
CLIP_FRAMES = 50
# Small enough that a frame's grey survives ffv1 exactly, and an index
# recovered as round(grey / 5) is never ambiguous.
GREY_STEP = 5
SAMPLE_STEP = 100


def _mux(path, *, frames=CLIP_FRAMES, sound=CLIP_FRAMES, delay=0.0):
    """A clip of `frames` frames over `sound` frames' worth of sound starting `delay` seconds in;
    either count may be 0."""
    inputs, codecs = [], []
    if frames:
        pixels = np.stack([np.full((32, 32, 3), GREY_STEP * index, np.uint8) for index in range(frames)])
        path.with_suffix(".rgb").write_bytes(pixels.tobytes())
        inputs += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x32", "-r", str(FPS),
                   "-i", str(path.with_suffix(".rgb"))]
        codecs += ["-c:v", "ffv1"]
    if sound:
        samples = np.repeat(np.arange(sound, dtype=np.int16) * SAMPLE_STEP, SAMPLES_PER_FRAME)
        path.with_suffix(".pcm").write_bytes(samples.tobytes())
        inputs += ["-itsoffset", str(delay), "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                   "-i", str(path.with_suffix(".pcm"))]
        codecs += ["-c:a", "pcm_s16le"]
    subprocess.run([moviepy_config.FFMPEG_BINARY, "-y", "-loglevel", "error", *inputs, *codecs, str(path)],
                   check=True)
    return str(path)
