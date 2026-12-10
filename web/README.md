# VelvetTTS Web — CPU WebAssembly

Install this folder as a local package in your browser application:

```sh
npm install ./velvet_tts_lite/web
```

Serve the assets from `../models` and `../velvet_voices.vpack` with your application.
Copy the matching ONNX Runtime Web `.wasm`/`.mjs` runtime assets into `/ort/`.
Keep these local for offline use; no model downloads occur during inference.

```js
import { VelvetTTS } from 'velvet-tts-web';

const tts = await VelvetTTS.create({
  model: '/models/velvet18m_onnx.vtts', // or velvet7m_onnx.vtts
  voices: '/velvet_voices.vpack',       // optional character/description catalog
  presets: '/models/velvet_presets.vpack', // optional standard English voices
  wasmPaths: '/ort/',
});
await tts.useVoice('azelma');
const audio = await tts.generate('Hello! Welcome to Velvet TTS.');
// audio: mono Float32Array, 24,000 Hz. Play it with your application's audio queue.

await tts.useVoice('A scary zombie voice');
for await (const chunk of tts.stream('Hello! How are you today?')) {
  // Queue each float32 chunk for playback. Default chunk size: 320 ms.
}

await tts.useVoice(referenceFile); // File/Blob from <input type="file">
// Also accepts an audio URL, AudioBuffer, encoded ArrayBuffer, or:
await tts.useVoice(monoPcm, 24000);
const batch = await tts.generate(['First sentence.', 'Second sentence.']);
console.log(tts.lastTimings);
await tts.dispose();
```

The default Alba voice needs only the model bundle. `velvet_presets.vpack` contains Alba,
Marius, Javert, Jean, Fantine, Cosette, Eponine, Azelma, Jane and Peter Yearsley for
both model sizes. Preset names are case-insensitive; `peter_yearsley` and
`Peter Yearsley` both work. Exact catalog names/aliases also work. Descriptions
select existing catalog references; they do not create new characters.

`await tts.searchVoices('a gentle female voice', {topK:3})` returns matches.
`generate` accepts `{seed:101, temperature:0.3}`; `stream` additionally accepts
`{chunkFrames:4, signal:abortController.signal}`. Finish/close a stream before
changing voice or starting another call. Lists run sequentially. `lastTimings`
contains seconds and aggregate realtime speed. Pitch/speed shifting is omitted.

Single-thread WASM is the default: no SharedArrayBuffer/cross-origin isolation is
needed. SentencePiece, catalog search and audio encoding all run locally.
Web Audio handles encoded reference files supported by the browser, including
WAV and Ogg Opus. In Node, pass mono PCM; catalog decoding can be supplied through
`decodeAudio: async bytes => monoFloat32Pcm` in the creation options.

Use a browser bundler such as Vite. SentencePiece's unused Node `fs`/`module`
imports must be externalized/stubbed; Vite does this automatically. With Webpack,
set `resolve.fallback: {fs:false,module:false}`. The tokenizer model itself is
inside the `.vtts` bundle. Advanced callers may inject `{ort,
SentencePieceProcessor, unzipSync}` and pass asset bytes instead of URLs.

Quick checks passed on both 7M and 18M using ONNX Runtime Web 1.31.1, single-thread
WASM in Node: token IDs/chunking, matching streaming/offline waveforms, presets,
catalog ranking, description conditioning, Aerith PCM cloning and early stream
closure. Actual browser execution/performance has not been measured.

## One-file compact mode

```js
const tts = await VelvetTTS.create({
  model: '/models/velvet18m_onnx_comp.vtts', // or velvet7m_onnx_comp.vtts
  wasmPaths: '/ort/',
});
await tts.useVoice('azelma');
await tts.useVoice('a scary zombie voice');
const audio = await tts.generate('Hello! Welcome to Velvet TTS.');
```

No external voice packs are needed: all 80 catalog voices and ten presets are
embedded as FP32 codec latents, with the tokenizer and search model. The file
contains no Mimi audio encoder. Names/descriptions, lists and streaming work;
raw-file/PCM cloning requires the original full bundle. Sizes: 18.08 MB (7M),
30.02 MB (18M). Do not pass the original external voice pack in compact mode.
Single-thread Node WASM checks verify both sizes without loading an audio encoder
or using Web Audio/Opus decoding.

Initialization automatically warms offline and streaming inference. Warmup duration
is available as `tts.warmupSeconds`. Explicit warmup remains available.
