# VelvetTTS C# — CPU ONNX Runtime

Reference this small .NET 8 library from your application:

```sh
dotnet add YourApp.csproj reference ./velvet_tts_lite/csharp/VelvetTts.csproj
```

Restore NuGet dependencies once. Model/voice files are the existing local assets;
runtime inference uses no Python, Torch, GPU, FFmpeg or network downloads.

```csharp
using VelvetTts;

using var tts = new VelvetTTS("models/velvet18m_onnx.vtts", threads: 1); // or velvet7m_onnx.vtts
tts.LoadPresets("models/velvet_presets.vpack"); // optional standard English voices
tts.LoadVoices("velvet_voices.vpack");         // optional description/character catalog
tts.UseVoice("azelma");

var result = tts.Generate("Hello! Welcome to Velvet TTS.", profile: true);
result.Save("hello.wav");

tts.UseVoice("A scary zombie voice");
foreach (float[] chunk in tts.Stream("Hello! How are you today?"))
{
    // Queue mono float32 samples for playback at tts.SampleRate (24,000 Hz).
    // Each normal chunk contains 320 ms of audio.
}

tts.UseVoice("reference.wav");
// Or pass decoded mono samples at their original rate; they are resampled:
tts.UseVoice(monoPcm, sampleRate: 44100);
var batch = tts.Generate(new[] { "First sentence.", "Second sentence." });
var matches = tts.SearchVoices("a gentle female voice", topK: 3);
```

Alba is embedded in each model bundle. The optional preset pack contains Alba,
Marius, Javert, Jean, Fantine, Cosette, Eponine, Azelma, Jane and Peter Yearsley
for both models. Names are case-insensitive. Catalog names/aliases and English
descriptions select references from the original `velvet_voices.vpack`.

`UseVoice(string)` reads PCM/float WAV references, including stereo downmixing.
For MP3/FLAC or other containers, decode with your application's audio library
and pass the mono samples plus sample rate. Catalog Ogg Opus references are
decoded internally. No pitch/speed shifting is included.

Generation accepts `seed` and `temperature`; profiling returns seconds and realtime
speed. `Stream` supports `chunkFrames:4` (default) or `16`, plus a
`CancellationToken`. Lists run sequentially. Calls serialize on one instance;
dispose/break the active enumerator before changing voice. Use a background task
if you do not want synchronous CPU work on your application's UI thread.

Dispose the instance: ORT sessions and its private temporary model directory are
released. C# ORT resolves shared external weights from this temporary directory;
the `.vtts` distribution remains a single bundle. No extracted files are written
beside your source code or installed library.

The small tokenizer implementation uses the bundled SentencePiece normalization
and Unigram scores directly, preserving the byte-fallback IDs used by Pocket TTS.
This avoids a byte-offset difference in ML.Tokenizers 3.0's model reader.

Build and quick execution checks passed on Windows x64 with .NET 10 running the
.NET 8 target, ORT CPU 1.24.4, one thread. Both 7M/18M passed Unicode tokenizer and
sentence splitting checks, streaming/offline waveform comparison, standard voices,
description search, Aerith WAV cloning, sequential lists and stream early closure.
Other platforms were not executed; the code uses portable managed APIs and the
NuGet CPU runtime. On a host with only .NET 10 installed, enable major-version
roll-forward or install the .NET 8 runtime.

## One-file compact mode

```csharp
using var tts = new VelvetTTS("models/velvet18m_onnx_comp.vtts");
tts.UseVoice("azelma");
tts.UseVoice("a noble queen");
tts.Generate("My loyal subjects, welcome home.").Save("queen.wav");
```

Use `velvet7m_onnx_comp.vtts` for 7M. Do not call LoadVoices/LoadPresets: these files
already contain all 80 catalog voices and ten standard presets as FP32 codec
latents, plus the search model. HasAudioEncoder is false; there is no Mimi audio
encoder or raw-audio cloning in this mode. Standard generation, sequential lists,
names/descriptions and streaming use the same API. The original full bundles
remain available for raw reference files. Sizes: 18.08 MB (7M), 30.02 MB (18M).
Native C# checks passed for both compact files without Opus decoding or an audio
encoder graph.

Initialization automatically warms offline and streaming inference. Warmup duration
is available as `tts.WarmupSeconds`. Explicit warmup remains available.
