import json, math, re, struct, threading, time
from pathlib import Path
from . import Warmup, Result, normalize
import numpy as np, sentencepiece, onnxruntime as ort
class Bundle:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        if self.data[:8] != b"VTTSONX1": raise ValueError("Not a Velvet ONNX bundle")
        size = struct.unpack_from("<I", self.data, 8)[0]; self.manifest = json.loads(self.data[12:12+size])
        if self.manifest["version"] != 1: raise ValueError("Unsupported bundle version")
        self.start = 12+size
        for section in self.manifest["sections"].values():
            if section["offset"]<0 or self.start+section["offset"]+section["size"]>len(self.data): raise ValueError("Truncated bundle")
    def section(self, name):
        item = self.manifest["sections"][name]; offset = self.start+item["offset"]
        return memoryview(self.data)[offset:offset+item["size"]]
    def array(self, name):
        item = self.manifest["arrays"][name]; array = np.frombuffer(self.section(name), dtype=item["dtype"]).reshape(item["shape"])
        return array.astype(np.float32) if array.dtype==np.float16 else array
def prepare(text, options):
    text, replacements = text.strip(), options['replace_characters']
    if replacements:
        text = " ".join(text.translate(str.maketrans(replacements)).split())
        text = re.sub(r"([.!?\u2026])\s*[,;:]", r"\1", text)
    if not text: raise ValueError("Provide nonempty text")
    text = text.replace("\n", " ").replace("\r", " ").replace("  ", " ")
    if options["remove_semicolons"]: text = text.replace(";", ",")
    delay = 3 if len(text.split()) <= 4 else 1
    if options["capitalize_first_letter"] and not text[0].isupper(): text = text[0].upper()+text[1:]
    if options["append_terminal_punctuation"]:
        core = text.rstrip("\"'\u201d\u2019)]\u00bb "); closers = text[len(core):].strip()
        if core and core[-1] not in ".!?\u2026": text = core.rstrip(",;:-\u2013\u2014 ")+"."+closers if core[-1] in ",;:-\u2013\u2014" else text+"."
    if options["pad_with_spaces_for_short_inputs"] and len(text.split()) < 5: text = " "*8+text
    return text, delay
def split(text, tokenizer, options, maximum=50):
    text, _ = prepare(text, options); ids = tokenizer.encode(text.strip())
    def segments(tokens, marks, decimals=False):
        boundaries, previous = [0], False
        for i, token in enumerate(tokens):
            if previous and token not in marks:
                a, b = tokenizer.decode(tokens[:i]), tokenizer.decode(tokens[i:])
                decimal = decimals and len(a)>=2 and a[-1]=="." and a[-2].isdigit() and b and b[0].isdigit()
                if not decimal: boundaries.append(i)
            previous = token in marks
        boundaries.append(len(tokens))
        return [(b-a, tokenizer.decode(tokens[a:b])) for a,b in zip(boundaries, boundaries[1:])]
    sentences, refined = segments(ids, set(tokenizer.encode('.!...?')[1:]), True), []
    for count, sentence in sentences:
        parts = segments(tokenizer.encode(sentence.strip()), set(tokenizer.encode(",;:")[1:])) if count>maximum else []
        refined.extend(parts if len(parts)>1 else [(count, sentence)])
    chunks, current, size = [], "", 0
    for count, sentence in refined:
        if current and size+count>maximum:
            chunks.append(current.strip()); current, size = "", 0
        current = current+" "+sentence if current else sentence; size += count
    if current: chunks.append(current.strip())
    return chunks
_pool_lock, _pool_threads = threading.Lock(), None
class CPU(Warmup):
    """Load one bundle, optionally choose a reference voice, then generate text."""
    def __init__(self, device="cpu", batch_size=1, voice="alba", cpu_threads=8, capacity=512,
                 temperature=0.3, model="18m", codec_fp16=True, quantized=None, compact=False):
        global _pool_threads
        start, threads = time.perf_counter(), cpu_threads; variant = model.removesuffix("-refl")
        self.batch_size, self.temperature, self.backend = batch_size, temperature, "onnx-int8"; model = Path(__file__).parent/"models"/f"velvet{variant}_onnx{'_comp' if compact else ''}.vtts"
        if capacity!=512: raise ValueError("ONNX bundles use capacity=512")
        if quantized is False: raise ValueError("CPU uses the bundled INT8 LM")
        with _pool_lock:
            if _pool_threads is None:
                ort.set_global_thread_pool_sizes(threads, 1); _pool_threads = threads
            elif threads != _pool_threads: raise ValueError(f"The process-wide ONNX pool already uses {_pool_threads} threads")
        self.bundle = Bundle(model); self.config = self.bundle.manifest["config"]
        self.sample_rate, self._lock = self.config['sample_rate'], threading.RLock()
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_proto=bytes(self.bundle.section("tokenizer")))
        self.embedding = self.bundle.array("embedding"); self.mean, self.std = self.bundle.array("mean"), self.bundle.array("std")
        self.prefill, self.step, self.decoder = [self._session(name) for name in ("prefill", "step", "decoder")]
        self.encoder, self._voice = None, self.bundle.array('voice').copy()
        self._cache_names, self.stream_decoder = [f'cache_{i}' for i in range(len(self._voice))], self._session('stream_decoder')
        from .voice_search import VoiceSearch
        self.catalog=VoiceSearch(self.bundle.section('voices_comp')) if compact else None
        self.projector=self._session('voice_projection') if compact else None
        if compact or voice != "alba": self.use_voice(voice)
        self.load_seconds = time.perf_counter()-start
    def _session(self, name):
        options = ort.SessionOptions(); options.use_per_session_threads = False; options.log_severity_level = 3
        options.add_external_initializers_from_files_in_memory(
            ["weights.bin"], [self.bundle.section("weights")], [len(self.bundle.section("weights"))])
        return ort.InferenceSession(bytes(self.bundle.section(name)), options, providers=["CPUExecutionProvider"])
    def _cache(self):
        c = self.config
        return [np.zeros((1,c["capacity"],c["kv_heads"],c["head_dim"]), np.float32) for _ in self._cache_names]
    def _prefix(self, embeddings, cache, position):
        feed = dict(previous=np.empty((1,0,self.config["latent_dim"]), np.float32), text=embeddings,
                    noise=np.zeros((1,self.config["latent_dim"]),np.float32), position=np.array([position],np.int64))
        feed.update((name, array[:,:position]) for name,array in zip(self._cache_names,cache))
        outputs, end = self.prefill.run(None, feed), position + embeddings.shape[1]
        for array,value in zip(cache,outputs[2:]): array[:,position:end] = value
        return end
    def use_voice(self, audio, sample_rate=None, *, pitch=0.0, speed=1.0):
        """Condition on a file, description or PCM; pitch/speed modify the reference."""
        from .voice_search import reference
        with self._lock:
            if self.catalog is not None:
                if not isinstance(audio,str) or Path(audio).suffix.lower() in (".wav",".mp3",".flac",".ogg",".opus",".m4a") or pitch!=0 or speed!=1: raise ValueError('Compact models accept preset names/descriptions; use a full model for audio cloning or pitch/speed')
                prompt=self.projector.run(None,{'latent':self.catalog.latent(audio)})[0]
            else:
                if "encoder" not in self.bundle.manifest["sections"]: raise ValueError("This bundle was converted without the voice encoder")
                audio, sample_rate = reference(audio,sample_rate,pitch=pitch,speed=speed)
                # Match upstream prompt ending: trim quiet frames, fade 20 ms, append 80 ms.
                frame = self.sample_rate//50
                if len(audio)>=frame:
                    rms = np.sqrt((audio[:len(audio)//frame*frame].reshape(-1,frame)**2).mean(1))
                    db = 20*np.log10(rms+1e-12); end = (np.flatnonzero(db>db.max()-35)[-1]+1)*frame
                    audio, fade = audio[:end].copy(), min(frame, end); audio[-fade:] *= np.linspace(1,0,fade,dtype=np.float32)
                    audio = np.pad(audio,(0,self.sample_rate*8//100))
                if self.encoder is None: self.encoder = self._session("encoder")
                prompt = self.encoder.run(None,{"audio":audio[None,None]})[0]
            if self.config["voice_bos"]: prompt = np.concatenate((self.bundle.array("voice_bos"),prompt),1)
            if prompt.shape[1]+8>=self.config["capacity"]: raise ValueError("Reference is too long")
            cache = self._cache(); end = self._prefix(prompt,cache,0)
            self._voice = np.stack([a[:,:end].copy() for a in cache])
        return self
    def _chunks(self, text, frames, seed, stages):
        """Generate and decode incrementally; states live only for this utterance."""
        c, rng = self.config, np.random.default_rng(seed); session = self.decoder if frames==c["chunk_frames"] else self.stream_decoder
        names = {x.name for x in session.get_inputs()}
        for part in split(normalize(text),self.tokenizer,c["text"]):
            clean, delay = prepare(part,c["text"]); ids = self.tokenizer.encode(clean)
            limit, position = math.ceil((len(ids) / c['tokens_per_second'] + c['seconds_padding']) * c['frame_rate']), self._voice.shape[2]
            if position+len(ids)+limit+4>c["capacity"]: raise ValueError("Text/reference exceeds capacity")
            cache = self._cache()
            for array,voice in zip(cache,self._voice): array[:,:position] = voice
            begin, position = time.perf_counter(), self._prefix(self.embedding[ids][None], cache, position)
            stages["prefill"] += time.perf_counter()-begin; previous, pending, stop = np.full((1,1,c["latent_dim"]),np.nan,np.float32), [], None
            states = [np.zeros(s["shape"],dtype=s["dtype"]) for s in c["decoder_states"]]
            for i in range(limit):
                begin = time.perf_counter()
                feed = dict(previous=previous,position=np.array([position],np.int64),
                    noise=rng.standard_normal((1,c["latent_dim"]),dtype=np.float32)*np.float32(math.sqrt(self.temperature)))
                feed.update((name,array[:,:position]) for name,array in zip(self._cache_names,cache)); result = self.step.run(None,feed)
                for array,value in zip(cache,result[2:]): array[:,position:position+1] = value
                previous, position = result[0][:,None], position+1
                if stop is None and i>=c["minimum_frames"] and bool(result[1].item()):
                    stop = i+(delay+2 if c["eos_delay"] is None else c["eos_delay"])
                done = stop is not None and i>=stop
                if not done: pending.append(previous*self.std+self.mean)
                stages["lm"] += time.perf_counter()-begin
                if pending and (len(pending)==frames or done):
                    begin, latent = time.perf_counter(), np.zeros((1, frames, c['latent_dim']), np.float32)
                    latent[:,:len(pending)] = np.concatenate(pending,1); feed = dict(latent=latent,**{f"state_{j}":v for j,v in enumerate(states)})
                    decoded = session.run(None,{k:v for k,v in feed.items() if k in names})
                    audio, states = decoded[0][0,:len(pending)*c["samples_per_frame"]].copy(), decoded[1:]
                    pending.clear(); stages["codec"] += time.perf_counter()-begin
                    yield audio
                if done: break
            else: raise RuntimeError("No EOS before safety limit")
    def generate(self, texts, *, batch_size=None, profile=False, seed=101):
        texts = [texts] if isinstance(texts,str) else list(texts)
        if not texts or any(not isinstance(t,str) or not t.strip() for t in texts): raise ValueError("Provide text")
        with self._lock:
            start, stages = time.perf_counter(), dict(prefill=0.,lm=0.,codec=0.)
            waveforms = [np.concatenate(list(self._chunks(t,self.config["chunk_frames"],seed+i,stages))) for i,t in enumerate(texts)]
            seconds = time.perf_counter()-start; timing = dict(seconds=seconds,realtime=sum(a.size for a in waveforms)/self.sample_rate/seconds,stages=stages)
            return Result(waveforms,self.sample_rate,timing if profile else None)
    def stream(self, text, chunk_frames=4, seed=101):
        """Yield 320 ms mono NumPy chunks; no Torch dependency."""
        if chunk_frames!=4: raise ValueError("ONNX streaming uses chunk_frames=4")
        if not isinstance(text,str) or not text.strip(): raise ValueError("Provide text")
        with self._lock: yield from self._chunks(text,4,seed,dict(prefill=0.,lm=0.,codec=0.))
