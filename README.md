# VelvetTTS Lite

Small 7M/18M REFL library: ONNX INT8 on CPU, Torch INT4 on GPU. Both support
reference voices and 24 kHz batch-one streaming. Default model: 18M.
The synthesis core stays small; voice_search.py adds optional local voice lookup.

Model filenames use the same scheme across Python, Web and C#:

| Files in models/ | Purpose |
| --- | --- |
| velvet7m.pt / velvet18m.pt | Torch GPU INT4 LM weights |
| velvet7m_onnx.vtts / velvet18m_onnx.vtts | CPU ONNX bundles with audio cloning |
| velvet7m_onnx_comp.vtts / velvet18m_onnx_comp.vtts | CPU ONNX bundles with embedded latent voices, without the audio encoder |
| velvet_codec_fp16.pt | Full FP16 Mimi codec checkpoint |
| velvet_presets.vpack | Optional standard voice states for full ONNX bundles |

velvet_voices.vpack beside the Python modules is the optional audio voice catalog.
The .pt files contain Torch checkpoints; .vtts files contain portable ONNX bundles.

Standard install: `pip install ./velvet_tts_lite`. It includes Pocket TTS, Torch,
ONNX Runtime, NumPy, SentencePiece, SciPy, SoundFile, tokenizers, AV and Pedalboard.
For CUDA, use the appropriate CUDA PyTorch 2.8 build for your system.

There are only two distribution profiles: `velvet-tts-lite` (standard) and
`velvet-tts-lite-light` (ONNX CPU, no Pocket TTS/Torch dependency or GPU weights).
Both expose `from velvet_tts_lite import VelvetTTS`; choose one distribution.
The light profile includes all other runtime dependencies and supports full and
compact CPU bundles. pip extras are additive, so `[light]` cannot remove Torch
from the standard distribution. These are separate distribution names, ready for
publication, rather than multiple feature extras.

To build a light wheel locally, install the `build` tool, then run
`python velvet_tts_onnx/build_light.py --out dist` and install the generated
`velvet_tts_lite_light-*.whl`. Publication to PyPI is a separate release step.

```python
from velvet_tts_lite import VelvetTTS

tts = VelvetTTS(model="18m", device="cpu", cpu_threads=8)  # or device="cuda", model="7m"
tts.use_voice("reference.wav")  # Optional; Alba is the default.
result = tts.generate("Hello! Welcome to Velvet TTS.", profile=True)
result.save("hello.wav")
print(result.timings)

for chunk in tts.stream("Hello! Welcome to Velvet TTS."):
    pass  # Mono float32 audio at tts.sample_rate; default chunks contain 320 ms.

# GPU batches run together; CPU lists run sequentially.
tts.generate(["First sentence.", "Second sentence."], batch_size=2).save("output")
```

Both distributions include dependencies for description lookup and reference
pitch/speed controls:

```python
tts.use_voice("A scary zombie voice", pitch=-3.0, speed=0.9)
tts.use_voice("reference.wav")
tts.use_voice("reference.wav", speed=1.1, pitch=2.0)
```

Descriptions select the nearest voice in the bundled velvet_voices.vpack; they do not
create a new voice. Search loads lazily and is cached. Pitch is in semitones;
speed is a reference playback factor (0.9 is slower). These controls transform
the reference once before encoding, with independent pitch/time adjustment and
formant preservation. They guide voice conditioning, not an exact output pitch
or speaking-rate guarantee. Generation/streaming code and per-call cost are unchanged.
Plain reference files need no optional voice dependencies.

CPU uses ONNX Runtime, NumPy and SentencePiece without importing Torch. All CPU
assets (including voice encoder/tokenizer) are in models/velvet7m_onnx.vtts or
models/velvet18m_onnx.vtts. Floating assets use FP16 storage and FP32 computation;
quantized LM matrix operations use INT8. No CPU model downloads are needed.
CPU reference input: a file path or mono float32 PCM plus sample_rate.

GPU keeps the existing INT4 LM, FP16 codec, frozen TorchScript fusion and CUDA
graphs. No Triton, custom CUDA builds, GPU-specific tile sizes or CPU-specific
instruction code. GPU INT4 needs CUDA/BF16 support. Upstream Pocket TTS model,
configuration and preset voice assets can download on first GPU use; cached runs
work offline. quantized=False enables the GPU floating LM; codec_fp16=False uses
the FP32 GPU codec.

Initialization automatically warms offline and streaming paths. `tts.warmup_seconds`
records that work; `tts.load_seconds` records model loading. Explicit `warmup()`
remains available for new GPU voice/batch shapes.

Methods on an instance serialize access. Finish/close a stream before changing
voice or generating again. CPU streaming uses chunk_frames=4; GPU can warm other
chunk sizes. CPU outputs/chunks are NumPy arrays; GPU returns CPU Torch tensors.
result.audio is for one input; result.waveforms is a list for batches. Seed defaults
to 101 and temperature to 0.3. The two backends use different RNGs and INT8/INT4
math, so identical seeds need not produce identical waveforms. CPU capacity is
512; long text is split into sentences, and overly long references are rejected.
All CPU instances share the first configured ORT thread-pool size.

Warm 18M end-to-end measurements on this machine (RTX 4070 Ti SUPER / i7-13700KF):

| Backend | Offline BS1 | Offline BS32 | Streaming | First audio |
| --- | ---: | ---: | ---: | ---: |
| ONNX CPU, 8 threads | 34.5x | sequential | 30.9x | 16.7 ms |
| Torch INT4 GPU | 182.7x | 948.3x | 104.3x | 5.4 ms |

Streaming chunks contain 320 ms of audio. First-audio time includes text processing,
prefill and synthesis through the first chunk. Speeds exclude loading, warmup and
reference encoding. CPU load/warmup: approximately 0.46/0.13 seconds; GPU:
0.60/5.1 seconds for BS1 warmup. New GPU batch/codec shapes warm lazily. Text,
hardware and system load affect results; these numbers are not cross-device guarantees.

Source: cpu.py (ONNX inference), engine.py (GPU batches and streaming), runtime.py
(GPU execution), voice_search.py (catalog and reference transforms). __init__.py
contains dispatch, shared results and warmup. streaming.py retains compatibility
imports. Total Python source: **799 lines**, including __init__.py, comments,
blank lines and the compatibility module; **743** excluding __init__.py.
Conversion remains in ../velvet_tts_onnx/convert.py; the shared-weight
streaming bundle builder and quick checks are in ../experiments/onnx_integration.
Both model sizes passed cloning, streaming and list-input checks. CPU streaming
and offline decoding agree numerically. No training or model pruning was performed.

CPU adapters for other languages are in [web/](web/README.md) (JavaScript,
single-thread WASM) and [csharp/](csharp/README.md) (.NET ONNX Runtime). They read
the same 7M/18M bundles, support streaming, preset/catalog voices and reference
cloning, and omit reference pitch/speed shifting. Optional models/velvet_presets.vpack
contains ten standard English voice states for both models (~24.2 MB).
No changes to the Python synthesis implementation are needed.

## Encoder-free, self-contained ONNX bundles

`models/velvet7m_onnx_comp.vtts` (**18.08 MB**) and
`models/velvet18m_onnx_comp.vtts` (**30.02 MB**) include all 80 catalog voices,
ten standard presets, search metadata/model, tokenizer and decoder. The embedded
`voices_comp` section stores FP32 Mimi latents (32 channels, 12.5 Hz), not audio
files or LM KV caches. Voice selection runs only a small speaker projection and
LM prefill, then reuses the resulting cache. There is **no Mimi audio encoder**.

```sh
pip install ./velvet_tts_lite
```

```python
tts = VelvetTTS(device="cpu", model="18m", compact=True)  # or "7m"
tts.use_voice("azelma")
tts.use_voice("a noble queen")
tts.generate("My loyal subjects, welcome home.").save("queen.wav")
```

These two bundles need no separate velvet_voices.vpack/velvet_presets.vpack, PyTorch, AV or audio
encoder. They support names/descriptions, ordinary generation, sequential lists
and streaming. New raw-audio cloning and reference pitch/speed require the full
models; those models and the original voice packs are retained unchanged.

Catalog latents preserve the original full-model conditioning exactly in the
tested cases. Compact presets are re-encoded from the original voice references,
not reconstructed from the old KV caches. The search encoder uses FP16 weight
storage with FP32 computation; the speech-conditioning latents remain FP32.
Rebuild with `python -m velvet_tts_onnx.compact` using the conversion dependencies
and source reference assets. Conversion can fetch missing preset references;
runtime use is entirely local. Python, single-thread WASM (Node) and native C#
checks passed for both compact models, including streaming and encoder absence.

Python input text is normalized with WeText (English), including numbers, before tokenization on CPU and GPU, for batches and streaming.
