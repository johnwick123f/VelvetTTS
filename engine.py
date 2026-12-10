import math, threading, time
from contextlib import contextmanager
from . import Warmup, Result, positive, normalize
from pathlib import Path
import torch
from torch.nn import functional as F
from pocket_tts import TTSModel
from pocket_tts.models.text_chunking import prepare_text_prompt, split_into_best_sentences
from pocket_tts.modules.attention import StreamingMultiheadAttention
from pocket_tts.modules.stateful_module import init_states
from .runtime import DecodeStep, capture, codec_state, optimize, prepare, rotate, trace
def reset(state, voice):
    for name, values in state.items():
        for key, value in values.items():
            value.zero_(); source = voice.get(name, {}).get(key)
            if source is not None:
                target = value[:, :, :source.shape[2]] if key == "cache" else value; target.copy_(torch.nan_to_num(source) if key == "cache" else source)
class VelvetTTS(Warmup):
    """Load once; generate strings or batches. Calls on one instance are serialized."""
    def __init__(self, device="auto", batch_size=1, voice="alba", cpu_threads=8, capacity=512,
                 temperature=0.3, model="18m-refl", codec_fp16=True, quantized=None):
        model, self.codec_fp16 = model + '-refl' if model in ('7m', '18m') else model, codec_fp16
        self.batch_size, self.capacity = batch_size, capacity; self.device = torch.device(device)
        if self.device.type!="cuda": raise ValueError("Use cpu, cuda, cuda:N, or auto")
        if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable; use a CUDA PyTorch build or cpu.")
        self._lock, self._workers = threading.Lock(), {}; start = time.perf_counter()
        with self._context(), torch.no_grad():
            self.model = TTSModel.load_model(language=f"english_{model.replace('-', '_')}_2026-10").to(self.device).eval(); self.model.temp = temperature
            if codec_fp16 and model == "7m-refl":
                self.model.mimi.load_state_dict(torch.load(Path(__file__).parent / "models/velvet_codec_fp16.pt", weights_only=True))
            self.sample_rate, m = self.model.sample_rate, self.model
            self.text_options = tuple(getattr(m, name) for name in (
                "pad_with_spaces_for_short_inputs", "remove_semicolons", "append_terminal_punctuation",
                "capitalize_first_letter", "replace_characters"))
            optimize(self.model); self.backend, self.voice = 'fp32' if quantized is False else prepare(self.model, model), self._voice(voice)
            if self._voice_end()+8>=capacity: raise ValueError("Reference exceeds capacity")
            self._sync()
        self.load_seconds = time.perf_counter() - start
    def _context(self): return torch.cuda.device(self.device)
    def _sync(self): torch.cuda.synchronize(self.device)
    def _voice(self, source):
        path = Path(source).expanduser()
        if path.is_file() and path.suffix.lower() in (".wav", ".flac"):
            from .voice_search import reference
            audio, _ = reference(path); source = torch.from_numpy(audio.copy())[None].to(self.device)
        elif path.is_file(): source = path
        return self.model.get_state_for_audio_prompt(source)
    def _voice_end(self): return max(int(v["offset"][0]) for v in self.voice.values() if "offset" in v)
    @torch.no_grad()
    def use_voice(self, source, *, pitch=0.0, speed=1.0, sample_rate=None):
        """Transform a reference or catalog match once; generation stays unchanged."""
        from .voice_search import reference
        with self._lock, self._context():
            audio, _ = reference(source,sample_rate,pitch=pitch,speed=speed)
            voice = self.model.get_state_for_audio_prompt(torch.from_numpy(audio)[None].to(self.device))
            end = max(int(v["offset"][0]) for v in voice.values() if "offset" in v)
            if end + 8 >= self.capacity: raise ValueError("Reference exceeds capacity; shorten it or increase capacity.")
            self.voice = voice; self._workers.clear()
        return self
    def _split(self, text): return split_into_best_sentences(self.model.flow_lm.conditioner.tokenizer, normalize(text), 50, *self.text_options)
    @torch.no_grad()
    def generate(self, texts, *, batch_size=None, profile=False, seed=101):
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts): raise ValueError("Provide nonempty text strings.")
        size = self.batch_size if batch_size is None else positive(batch_size, "batch_size")
        with self._lock, self._context():
            self._sync(); start, stages = time.perf_counter(), {}
            @contextmanager
            def measure(name):
                if profile: self._sync()
                begin = time.perf_counter(); yield
                if profile:
                    self._sync(); stages[name] = stages.get(name, 0) + time.perf_counter() - begin
            with measure("text"):
                split = {t: self._split(t) for t in dict.fromkeys(texts)}; jobs = [(row, part) for row, text in enumerate(texts) for part in split[text]]
            output = [[] for _ in texts]
            for number, first in enumerate(range(0, len(jobs), size)):
                batch = jobs[first : first + size]
                with measure("setup"):
                    if len(batch) not in self._workers: self._workers[len(batch)] = Worker(self, len(batch))
                    worker = self._workers[len(batch)]
                torch.manual_seed(seed + number)
                with measure("prefill"): delays, limits = worker.prefill([t for _, t in batch])
                with measure("lm"): encoded, lengths = worker.generate(delays, limits)
                with measure("decoder"): audio = worker.decode(encoded)
                with measure("transfer"):
                    host, frame = audio.cpu(), round(self.sample_rate / self.model.mimi.frame_rate)
                    for row, ((index, _), length) in enumerate(zip(batch, lengths)): output[index].append(host[row, : length * frame].clone())
            waveforms = [torch.cat(parts) for parts in output]; self._sync()
            elapsed = time.perf_counter() - start
            timings = dict(seconds=elapsed, stages=stages, realtime=sum(w.numel() for w in waveforms) / self.sample_rate / elapsed)
            return Result(waveforms, self.sample_rate, timings if profile else None)
    def stream(self, text, chunk_frames=4, seed=101):
        """Yield 24 kHz CPU tensors from GPU synthesis; each latent frame is 80 ms."""
        return stream_generate(self, text, chunk_frames, seed)
class Worker:
    def __init__(self, tts, batch):
        self.tts, self.m, self.batch = tts, tts.model, batch; self.state, self.voice_end = init_states(self.m.flow_lm, batch, tts.capacity), tts._voice_end()
        self.attention = {name: m for name, m in self.m.flow_lm.named_modules() if isinstance(m, StreamingMultiheadAttention)}
        position = next(iter(self.state.values()))["offset"]
        for values in self.state.values(): values["offset"] = position
        self.previous = torch.empty(batch, 1, self.m.flow_lm.ldim, device=tts.device)
        self.steps, self.graphs, self.codec_graphs, self.stream_decoders = 4, {}, {}, {}; self.step = self.kernel = DecodeStep(self.m, tts.capacity).eval()
        def restore():
            reset(self.state, tts.voice); self.previous.fill_(float("nan"))
        self.prompt = torch.zeros(batch, min(50, tts.capacity-self.voice_end), device=tts.device, dtype=torch.long)
        prompt_state = { n: {k: v[:, :1] if k == "cache" else v[:1] for k, v in s.items()} for n, s in self.state.items() }
        prefill = lambda: self.step.transformer(self.m.flow_lm.conditioner(self.prompt[:1]), prompt_state)
        self.prompt_graph, _ = capture(prefill, tts.device, restore)
        def generate():
            values, flags = zip(*(self.kernel(self.previous, self.state) for _ in range(self.steps)))
            return torch.cat(values, 1), torch.stack(flags, 1)
        first = (self.voice_end+self.steps).bit_length(); widths = [min(1 << p, tts.capacity) for p in range(first, (tts.capacity-1).bit_length()+1)]
        for width in widths:
            self.step.limit = width
            if batch == 1:
                self.kernel = trace(self.step, (self.previous, self.state))
                for _ in range(4):
                    restore(); self.kernel(self.previous, self.state)
            graph, (values, flags) = capture(generate, tts.device, restore); self.graphs[width] = graph, values, flags
    def prefill(self, texts):
        m, tts = self.m, self.tts; prepared = [prepare_text_prompt(text, *tts.text_options) for text in texts]
        tokens = {text: m.flow_lm.conditioner.prepare(text) for text, _ in prepared}; end = self.voice_end + max(t.shape[1] for t in tokens.values())
        limits = [m._estimate_max_gen_len(tokens[t].shape[1]) for t, _ in prepared]
        if end + max(limits) + self.steps > tts.capacity: raise ValueError("Text/reference exceeds capacity; increase capacity or shorten it.")
        if len(tokens) == 1:
            reset(self.state, tts.voice); token = next(iter(tokens.values()))
            if token.shape[1] <= self.prompt.shape[1]:
                self.prompt[:, : token.shape[1]].copy_(token); self.prompt_graph.replay()
                for values in self.state.values(): values["cache"][:, 1:, :end].copy_(values["cache"][:, :1, :end])
            else: self.step.transformer(m.flow_lm.conditioner(token).expand(self.batch, -1, -1), self.state)
            for values in self.state.values(): values["offset"].fill_(end)
        else:
            reset(self.state, {})
            # Each unique prompt is prefetched once; right-align RoPE keys for unequal lengths.
            for text, token in tokens.items():
                scratch = init_states(m.flow_lm, 1, tts.capacity); reset(scratch, tts.voice)
                self.step.transformer(m.flow_lm.conditioner(token), scratch); count = self.voice_end + token.shape[1]
                shift, rows = end - count, torch.tensor([r for r, (prompt, _) in enumerate(prepared) if prompt == text], device=tts.device)
                for name, module in self.attention.items():
                    keys, values = scratch[name]["cache"][:, :, :count].unbind(0)
                    if shift:
                        d = keys.shape[-1]; angle = shift * torch.exp(torch.arange(d // 2, device=tts.device) * (-2 * math.log(module.rope.max_period) / d))
                        keys = rotate(keys, angle.cos(), angle.sin())
                    dest = self.state[name]; dest["cache"][0, :, shift:end].index_copy_(0, rows, keys.expand(len(rows), -1, -1, -1))
                    dest["cache"][1, :, shift:end].index_copy_(0, rows, values.expand(len(rows), -1, -1, -1))
                    dest["offset"].index_fill_(0, rows, end); dest["pad"].index_fill_(0, rows, shift)
        self.previous.fill_(float("nan")); recommended = m.model_recommended_frames_after_eos
        delays, self.position = [delay + 2 if recommended is None else recommended for _, delay in prepared], end
        return delays, limits
    def generate(self, delays, limits):
        stops, lengths, done, blocks = list(limits), [0] * self.batch, [False] * self.batch, []; position = 0
        while not all(done):
            value, eos = self.advance(); flags = eos.cpu().tolist()
            blocks.append(value.clone()); next_position = position + self.steps
            for row in range(self.batch):
                if done[row]: continue
                if stops[row] == limits[row]:
                    for j, flag in enumerate(flags[row]):
                        if flag and position + j >= self.m._MIN_FRAMES_BEFORE_EOS:
                            stops[row] = position + j + delays[row]
                            break
                if stops[row] >= limits[row] and next_position >= limits[row]: raise RuntimeError(f"No EOS before safety limit for row {row}.")
                lengths[row] = min(next_position, stops[row]); done[row] = stops[row] < next_position
            position = next_position
        encoded = torch.cat(blocks, 1)[:, : max(lengths)]
        return encoded * self.m.flow_lm.emb_std + self.m.flow_lm.emb_mean, lengths
    def advance(self):
        """Replay four LM frames; shared by offline and streaming."""
        width = min(n for n in self.graphs if n >= self.position+self.steps); graph, value, eos = self.graphs[width]
        graph.replay(); self.position += self.steps
        return value, eos
    def decode(self, encoded):
        frames = 1 << (encoded.shape[1] - 1).bit_length() if self.batch == 1 else encoded.shape[1]
        if frames not in self.codec_graphs:
            if len(self.codec_graphs) >= 2: self.codec_graphs.clear()
            data = encoded.new_zeros(self.batch, frames, encoded.shape[2]); graph, audio = capture(lambda: self._decode(data), self.tts.device)
            self.codec_graphs[frames] = graph, data, audio
        graph, data, audio = self.codec_graphs[frames]; data[:, : encoded.shape[1]].copy_(encoded)
        graph.replay()
        return audio[:, : encoded.shape[1] * self.m.mimi.frame_size]
    def _decode(self, encoded):
        mimi, mimi._one_pass = self.m.mimi, True
        try:
            state = codec_state(mimi, self.batch, encoded.shape[1]*round(mimi.encoder_frame_rate/mimi.frame_rate))
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.tts.codec_fp16):
                audio = mimi.decode_from_latent(encoded, state)[:, 0].float()
        finally:
            mimi._one_pass = False
        fade = min(self.m.sample_rate // 200, audio.shape[-1]); audio[:, :fade] *= torch.linspace(0, 1, self.m.sample_rate // 200, device=audio.device)[:fade]
        return audio
class Decoder:
    def __init__(self, tts, frames):
        self.mimi, self.fp16 = tts.model.mimi, tts.codec_fp16; self.ratio = round(self.mimi.encoder_frame_rate/self.mimi.frame_rate)
        self.input = torch.zeros(1, frames, tts.model.flow_lm.ldim, device=tts.device)
        self.state = {n:v for n,v in codec_state(self.mimi, 1, frames*self.ratio).items() if "self_attn" not in n}
        self.position, layers = torch.zeros(1, device=tts.device, dtype=torch.long), self.mimi.decoder_transformer.transformer.layers
        head = layers[0].self_attn; self.history, dtype = head.context - 1, torch.float16 if self.fp16 else torch.float32
        self.cache = [torch.zeros(2, 1, self.history, head.num_heads, head.dim_per_head, device=tts.device, dtype=dtype) for _ in layers]
        steps = frames*self.ratio
        self.query, self.keys = torch.arange(steps, device=tts.device), torch.arange(steps + self.history, device=tts.device) - self.history
        delta = self.query[:, None]-self.keys[None]; self.mask = (delta >= 0) & (delta <= self.history)
        self.frequency = torch.exp(torch.arange(head.dim_per_head//2, device=tts.device)*(-2*math.log(head.rope.max_period)/head.dim_per_head))
        self.graph, self.audio = capture(self.run, tts.device, self.reset)
    def reset(self):
        buffers = [self.position, *self.cache, *(v for state in self.state.values() for v in state.values())]
        for buffer in buffers: buffer.zero_()
    def run(self):
        m = self.mimi
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            x, net = m.upsample(m.quantizer(self.input.transpose(1, 2)), self.state).transpose(1, 2), m.decoder_transformer
            if net.input_proj is not None: x = net.input_proj(x)
            angle = (self.query+self.position)[:, None, None]*self.frequency; cosine, sine = angle.cos(), angle.sin()
            mask = (self.mask & (self.keys+self.position >= 0))[None, None]
            for layer, cache in zip(net.transformer.layers, self.cache):
                a = layer.self_attn; b, t, _ = x.shape
                q, k, v = a.in_proj(layer.norm1(x)).reshape(b, t, 3, a.num_heads, a.dim_per_head).unbind(2)
                q, k = rotate(q, cosine, sine), rotate(k, cosine, sine); k, v = torch.cat((cache[0], k), 1), torch.cat((cache[1], v), 1)
                out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask)
                update = a.out_proj(out.transpose(1, 2).reshape(b, t, -1))
                x = layer._ff_block(x.to(update)+layer.layer_scale_1(update)); cache[0].copy_(k[:, -self.history:])
                cache[1].copy_(v[:, -self.history:])
            x = net.output_projs[0](x).transpose(1, 2); audio = m.decoder(x, self.state)[0, 0].float()
            self.position.add_(self.input.shape[1]*self.ratio)
            return audio
    def push(self, latent):
        self.input.zero_(); self.input[:, :latent.shape[1]].copy_(latent)
        self.graph.replay()
        return self.audio[:latent.shape[1]*self.mimi.frame_size].cpu()
@torch.no_grad()
def stream_generate(tts, text, chunk_frames, seed):
    positive(chunk_frames, "chunk_frames")
    if not isinstance(text, str) or not text.strip(): raise ValueError("Provide a nonempty text string.")
    with tts._lock, tts._context():
        for number, part in enumerate(tts._split(text)):
            if 1 not in tts._workers: tts._workers[1] = Worker(tts, 1)
            worker = tts._workers[1]; torch.manual_seed(seed+number)
            delays, limits = worker.prefill([part]); limit, stop = limits[0], limits[0]
            if chunk_frames not in worker.stream_decoders: worker.stream_decoders[chunk_frames] = Decoder(tts, chunk_frames)
            state = worker.stream_decoders[chunk_frames]; state.reset()
            pending = []; position, done = 0, False
            while position < limit and not done:
                values, flags = worker.advance()
                for j, flag in enumerate(flags.reshape(-1).cpu().tolist()):
                    if position >= limit: break
                    if stop == limit and position >= worker.m._MIN_FRAMES_BEFORE_EOS and flag: stop = position+delays[0]
                    if position < stop: pending.append(values[:, j:j+1].clone()*worker.m.flow_lm.emb_std+worker.m.flow_lm.emb_mean)
                    if len(pending) >= chunk_frames or (position >= stop and pending):
                        yield state.push(torch.cat(pending, 1)); pending = []
                    if position >= stop:
                        done = True
                        break
                    position += 1
            if not done: raise RuntimeError("No EOS before safety limit for row 0.")
