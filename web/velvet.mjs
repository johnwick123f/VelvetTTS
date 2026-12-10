// Portable bundle reader and BS1 host loop. Pass the onnxruntime-web module as `ort`.
const product = shape => shape.reduce((a,b)=>a*b,1);
import {VoiceCatalog,Presets,half} from './voices.mjs';
export function prepareText(text,o) {
  if (typeof text!=='string') throw Error('Text must be a string');
  text=text.trim();
  if (o.replace_characters && Object.keys(o.replace_characters).length) {
    text=Array.from(text,ch=>o.replace_characters[ch] ?? ch).join('').split(/\s+/u).join(' ');
    text=text.replace(/([.!?…])\s*[,;:]/gu,'$1');
  }
  if (!text) throw Error('Provide nonempty text');
  text=text.replace(/[\n\r]/g,' ').replace(/  /g,' ');
  if (o.remove_semicolons) text=text.replaceAll(';',',');
  const words=text.trim().split(/\s+/u).length, delay=words<=4?3:1;
  if (o.capitalize_first_letter) text=text[0].toUpperCase()+text.slice(1);
  if (o.append_terminal_punctuation) {
    const core=text.replace(/["'”’)\]» ]+$/u,''), closers=text.slice(core.length).trim();
    if (core && !/[.!?…]$/u.test(core)) text=/[,;:\-–—]$/u.test(core)?core.replace(/[,;:\-–— ]+$/u,'')+'.'+closers:text+'.';
  }
  return [o.pad_with_spaces_for_short_inputs && words<5?' '.repeat(8)+text:text,delay];
}
export function textChunks(text,sp,options,maximum=50) {
  const ids=sp.encodeIds(prepareText(text,options)[0].trim());
  const segments=(tokens,marks,decimals=false)=>{
    const boundaries=[0]; let previous=false;
    tokens.forEach((token,i)=>{
      if (marks.has(token)) previous=true;
      else {
        if (previous) {
          const a=sp.decodeIds(tokens.slice(0,i)), b=sp.decodeIds(tokens.slice(i));
          if (!(decimals && /\d\.$/u.test(a) && /^\d/u.test(b))) boundaries.push(i);
        }
        previous=false;
      }
    });
    boundaries.push(tokens.length);
    return boundaries.slice(1).map((end,i)=>[end-boundaries[i],sp.decodeIds(tokens.slice(boundaries[i],end))]);
  };
  const sentences=segments(ids,new Set(sp.encodeIds('.!...?').slice(1)),true), refined=[];
  for (const [count,sentence] of sentences) {
    const parts=count>maximum?segments(sp.encodeIds(sentence.trim()),new Set(sp.encodeIds(',;:').slice(1))):[];
    refined.push(...(parts.length>1?parts:[[count,sentence]]));
  }
  const chunks=[]; let current='',size=0;
  for (const [count,sentence] of refined) {
    if (current && size+count>maximum) { chunks.push(current.trim()); current=''; size=0; }
    current=current?current+' '+sentence:sentence; size+=count;
  }
  if (current) chunks.push(current.trim());
  return chunks;
}
export class Bundle {
  constructor(data) {
    this.bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const view = new DataView(this.bytes.buffer,this.bytes.byteOffset,this.bytes.byteLength);
    if (new TextDecoder().decode(this.bytes.subarray(0,8)) !== 'VTTSONX1') throw Error('Invalid Velvet bundle');
    const length = view.getUint32(8,true);
    this.manifest = JSON.parse(new TextDecoder().decode(this.bytes.subarray(12,12+length)));
    if (this.manifest.version !== 1) throw Error('Unsupported bundle version');
    this.start = 12+length;
  }
  section(name) {
    const s = this.manifest.sections[name];
    if (!s || this.start+s.offset+s.size>this.bytes.length) throw Error(`Missing/truncated section: ${name}`);
    return this.bytes.subarray(this.start+s.offset,this.start+s.offset+s.size);
  }
  array(name) {
    const meta = this.manifest.arrays[name], bytes = this.section(name);
    if (meta.dtype === '<f2') {
      const raw=new Uint16Array(bytes.buffer,bytes.byteOffset,product(meta.shape));
      return Float32Array.from(raw,half);
    }
    if (meta.dtype !== '<f4') throw Error(`Unsupported array dtype: ${meta.dtype}`);
    return new Float32Array(bytes.buffer,bytes.byteOffset,product(meta.shape));
  }
}

export class VelvetTTS {
  static async create({model,voices,presets,ort,wasmPaths,...options}) {
    ort??=await import('onnxruntime-web/wasm');ort.env.wasm.numThreads=1;
    if (wasmPaths) ort.env.wasm.wasmPaths=wasmPaths;
    const bytes=async value=>{
      if (typeof value!=='string') return value;
      const response=await fetch(value);if (!response.ok) throw Error(`Could not load ${value}`);return response.arrayBuffer();
    };
    const tts=await VelvetTTS.load(await bytes(model),ort,options);
    if (voices) await tts.loadVoices(await bytes(voices),options);
    if (presets) await tts.loadPresets(await bytes(presets),options);
    return tts;
  }
  async loadVoices(data,options={}) {
    if (this.busy) throw Error('Close the active stream first');
    const catalog=await VoiceCatalog.load(data,this.ort,options);await this.voices?.dispose();this.voices=catalog;return this;
  }
  async loadPresets(data,options={}) { if (this.busy) throw Error('Close the active stream first');this.presets=await Presets.load(data,options);return this; }
  async searchVoices(query,options={}) { if (!this.voices) throw Error('Load velvet_voices.vpack first');return this.voices.search(query,options); }
  static async load(data,ort,options={}) {
    const {SentencePieceProcessor}=options;
    const tts = new VelvetTTS();
    tts.ort = ort;
    tts.bundle = new Bundle(data);
    tts.config = tts.bundle.manifest.config;
    tts.sessions = {};
    tts.busy = false;
    for (const name of ['prefill','step','decoder']) tts.sessions[name] = await tts.session(name);
    tts.embedding = tts.bundle.array('embedding');
    tts.mean = tts.bundle.array('mean');
    tts.std = tts.bundle.array('std');
    tts.voiceFrames = tts.bundle.manifest.arrays.voice.shape[2];
    const dataVoice = tts.bundle.array('voice'), width = tts.config.kv_heads*tts.config.head_dim;
    const stride = tts.voiceFrames*width;
    tts.voice = Array.from({length:tts.bundle.manifest.arrays.voice.shape[0]},(_,i)=>dataVoice.slice(i*stride,(i+1)*stride));
    const Processor=SentencePieceProcessor ?? (await import('@sctg/sentencepiece-js')).SentencePieceProcessor;
    tts.tokenizer=new Processor();
    const bytes=tts.bundle.section('tokenizer');
    let binary='';
    for (let i=0;i<bytes.length;i+=8192) binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
    await tts.tokenizer.loadFromB64StringModel(btoa(binary));
    tts.defaultVoice=tts.voice.map(a=>a.slice());
    tts.defaultVoiceFrames=tts.voiceFrames;
    if (tts.bundle.manifest.sections.voices_comp) {
      await tts.loadVoices(tts.bundle.section('voices_comp'),options);await tts.useVoice('alba');
      tts.defaultVoice=tts.voice.map(a=>a.slice());tts.defaultVoiceFrames=tts.voiceFrames;
    }
    tts.warmupSeconds=await tts.warmup();
    return tts;
  }
  async useVoice(audio,sampleRate=this.config.sample_rate) {
    if (this.busy) throw Error('Finish or close the active stream first');
    if (typeof audio==='string' && !/[\\/]|\.(wav|mp3|flac|ogg|opus|m4a)$/i.test(audio)) {
      if (audio.toLowerCase()==='alba' && this.defaultVoiceFrames>0) {
        this.voice=this.defaultVoice.map(a=>a.slice()); this.voiceFrames=this.defaultVoiceFrames; return this;
      }
      if (this.presets && this.presets.has(this.config.model,audio)) {
        const state=this.presets.get(this.config.model,audio);
        this.voice=state.cache; this.voiceFrames=state.frames; return this;
      }
      if (!this.voices) throw Error('Load a voice pack to select a character or description');
      const exact=this.voices.preset(audio)??this.voices.rows.find(r=>[r.name,...r.aliases].some(n=>n.toLowerCase()===audio.toLowerCase()));
      const match=exact??(await this.voices.search(audio,{topK:1}))[0];
      if (!match) throw Error('No matching voice');
      this.selectedVoice=match.name; audio=await this.voices.audio(match);
    }
    if (audio?.latents) {
      this.sessions.voice_projection ??= await this.session('voice_projection');
      const session=this.sessions.voice_projection;
      const result=await session.run({latent:this.tensor('float32',audio.latents,[1,audio.latents.length/32,32])});
      return this.setPrompt(result.conditioning.data);
    }
    if (!this.bundle.manifest.sections.encoder) throw Error('Compact bundles use packed voices; choose a full bundle to clone new audio');
    // AudioBuffer, mono Float32Array, File/Blob, URL, or encoded audio ArrayBuffer.
    if (typeof audio==='string') {
      const response=await fetch(audio);
      if (!response.ok) throw Error(`Reference download failed: ${response.status}`);
      audio=await response.arrayBuffer();
    }
    if (typeof Blob!=='undefined' && audio instanceof Blob) audio=await audio.arrayBuffer();
    if (audio instanceof ArrayBuffer) {
      const Context=globalThis.AudioContext ?? globalThis.webkitAudioContext;
      if (!Context) throw Error('Encoded audio requires Web Audio; pass mono Float32Array in Node');
      const context=new Context();
      try { audio=await context.decodeAudioData(audio.slice(0)); }
      finally { await context.close(); }
    }
    if (audio && typeof audio.getChannelData==='function') {
      sampleRate=audio.sampleRate;
      const mono=new Float32Array(audio.length);
      for (let ch=0;ch<audio.numberOfChannels;ch++) {
        const channel=audio.getChannelData(ch);
        for (let i=0;i<mono.length;i++) mono[i]+=channel[i]/audio.numberOfChannels;
      }
      audio=mono;
    }
    if (!(audio instanceof Float32Array) || !audio.length || !audio.every(Number.isFinite) ||
        !Number.isInteger(sampleRate) || sampleRate<=0) throw Error('Provide finite mono PCM and a positive sample rate');
    const c=this.config;
    if (!this.bundle.manifest.sections.encoder) throw Error('Bundle has no voice encoder');
    if (sampleRate!==c.sample_rate) {
      // Windowed-sinc resampling: reference preprocessing only, never the generation loop.
      const input=audio, ratio=sampleRate/c.sample_rate, cutoff=Math.min(1,1/ratio)*0.95;
      const radius=Math.ceil(16/cutoff);
      audio=new Float32Array(Math.ceil(input.length/ratio));
      for (let i=0;i<audio.length;i++) {
        const position=i*ratio; let value=0,weight=0;
        for (let j=Math.max(0,Math.ceil(position-radius));j<=Math.min(input.length-1,Math.floor(position+radius));j++) {
          const distance=position-j, x=Math.PI*distance*cutoff;
          const w=(x===0?1:Math.sin(x)/x)*(0.5+0.5*Math.cos(Math.PI*distance/radius));
          value+=input[j]*w; weight+=w;
        }
        audio[i]=value/weight;
      }
    }
    const frame=c.sample_rate/50, levels=[];
    for (let start=0;start+frame<=audio.length;start+=frame) {
      let sum=0; for (let j=0;j<frame;j++) sum+=audio[start+j]**2;
      levels.push(20*Math.log10(Math.sqrt(sum/frame)+1e-12));
    }
    if (levels.length) {
      const threshold=Math.max(...levels)-35;
      let last=levels.length-1; while (levels[last]<=threshold) last--;
      const end=(last+1)*frame, padded=new Float32Array(end+c.sample_rate*0.08);
      padded.set(audio.subarray(0,end));
      for (let i=0;i<frame;i++) padded[end-frame+i]*=1-i/(frame-1);
      audio=padded;
    }
    this.sessions.encoder ??= await this.session('encoder');
    const result=await this.sessions.encoder.run({audio:this.tensor('float32',audio,[1,1,audio.length])});
    return this.setPrompt(result[this.sessions.encoder.outputNames[0]].data);
  }
  async setPrompt(conditioning) {
    const c=this.config,bos=c.voice_bos?this.bundle.array('voice_bos'):new Float32Array(0);
    const prompt=new Float32Array(bos.length+conditioning.length);
    prompt.set(bos); prompt.set(conditioning,bos.length);
    if (prompt.length/c.dimension+8>=c.capacity) throw Error('Reference is too long');
    const cache=this.cache(), end=await this.prefix(prompt,cache,0), width=c.kv_heads*c.head_dim;
    this.voice=cache.map(a=>a.slice(0,end*width));
    this.voiceFrames=end;
    return this;
  }
  async generate(text,options={}) {
    if (Array.isArray(text)) {
      const result=[]; for (const part of text) result.push(await this.generate(part,options)); return result;
    }
    const chunks=[];
    for await (const chunk of this.stream(text,{...options,chunkFrames:16})) chunks.push(chunk);
    return concatenate(chunks);
  }
  async *stream(text,{seed=101,temperature=0.3,chunkFrames=4,signal}={}) {
    if (this.busy) throw Error('Calls on an instance must be awaited sequentially');
    if (![4,16].includes(chunkFrames)) throw Error('chunkFrames must be 4 or 16');
    if (!Number.isFinite(temperature) || temperature<0) throw Error('Invalid temperature');
    this.busy=true;
    const start=performance.now(); let samples=0;
    try {
      const parts=textChunks(text,this.tokenizer,this.config.text);
      for (let i=0;i<parts.length;i++) {
        const [clean,delay]=prepareText(parts[i],this.config.text);
        for await (const chunk of this.synthesize(this.tokenizer.encodeIds(clean),{
          seed:seed+i,temperature,framesAfterEos:delay+2,chunkFrames,signal,
        })) { samples+=chunk.length; yield chunk; }
      }
    } finally {
      this.busy=false;
      const seconds=(performance.now()-start)/1000;
      this.lastTimings={seconds,realtime:samples/this.config.sample_rate/seconds};
    }
  }
  async warmup() {
    const start=performance.now();await this.generate('Hello, this is a warmup.');
    for await (const _ of this.stream('Hello, this is a warmup.')) {}
    return (performance.now()-start)/1000;
  }
  async dispose() { if (this.busy) throw Error('Close the active stream first'); for (const session of Object.values(this.sessions)) await session.release();await this.voices?.dispose(); }
  session(name) {
    return this.ort.InferenceSession.create(this.bundle.section(name),{
      executionProviders:['wasm'],graphOptimizationLevel:'all',
      externalData:[{path:'weights.bin',data:this.bundle.section('weights')}],
    });
  }
  tensor(type,data,shape) { return new this.ort.Tensor(type,data,shape); }
  cache() {
    const c = this.config;
    return this.voice.map(()=>new Float32Array(c.capacity*c.kv_heads*c.head_dim));
  }
  cacheInputs(cache,position) {
    const c=this.config, width=c.kv_heads*c.head_dim;
    return Object.fromEntries(cache.map((a,i)=>[`cache_${i}`,this.tensor('float32',a.subarray(0,position*width),[1,position,c.kv_heads,c.head_dim])]));
  }
  append(cache,output,position) {
    const width=this.config.kv_heads*this.config.head_dim;
    cache.forEach((a,i)=>a.set(output[`updated_${i}`].data,position*width));
  }
  async prefix(text,cache,position) {
    const c=this.config, length=text.length/c.dimension;
    const output=await this.sessions.prefill.run({
      previous:this.tensor('float32',new Float32Array(0),[1,0,c.latent_dim]),
      text:this.tensor('float32',text,[1,length,c.dimension]),
      noise:this.tensor('float32',new Float32Array(c.latent_dim),[1,c.latent_dim]),
      position:this.tensor('int64',BigInt64Array.of(BigInt(position)),[1]),...this.cacheInputs(cache,position),
    });
    this.append(cache,output,position);
    return position+length;
  }
  async generateTokens(ids,options={}) {
    const chunks=[]; for await (const chunk of this.synthesize(ids,{...options,chunkFrames:16})) chunks.push(chunk);
    return concatenate(chunks);
  }
  async *synthesize(ids,{seed=101,temperature=0.3,framesAfterEos=3,chunkFrames=4,signal}={}) {
    const c=this.config, limit=Math.ceil((ids.length/c.tokens_per_second+c.seconds_padding)*c.frame_rate);
    if (!ids.length || this.voiceFrames+ids.length+limit+4>c.capacity) throw Error('Text/reference exceeds capacity');
    const cache=this.cache(); cache.forEach((a,i)=>a.set(this.voice[i]));
    const text=new Float32Array(ids.length*c.dimension);
    ids.forEach((id,i)=>{
      if (!Number.isInteger(id) || id<0 || (id+1)*c.dimension>this.embedding.length) throw Error('Invalid token ID');
      text.set(this.embedding.subarray(id*c.dimension,(id+1)*c.dimension),i*c.dimension);
    });
    let position=await this.prefix(text,cache,this.voiceFrames), stop=null;
    let previous=new Float32Array(c.latent_dim).fill(NaN), state=seed>>>0;
    const uniform=()=>{
      state=(state+0x6D2B79F5)>>>0; let t=Math.imul(state^(state>>>15),1|state);
      t^=t+Math.imul(t^(t>>>7),61|t); return ((t^(t>>>14))>>>0)/4294967296;
    };
    const name=chunkFrames===4?'stream_decoder':'decoder';
    this.sessions[name] ??= await this.session(name);
    const decoder=this.sessions[name];
    let states=c.decoder_states.map(s=>this.tensor(s.dtype==='<i8'?'int64':'float32',
      s.dtype==='<i8'?new BigInt64Array(product(s.shape)):new Float32Array(product(s.shape)),s.shape));
    let pending=[];
    for (let i=0;i<limit;i++) {
      signal?.throwIfAborted();
      const noise=new Float32Array(c.latent_dim);
      for (let j=0;j<noise.length;j+=2) {
        const radius=Math.sqrt(-2*Math.log(Math.max(uniform(),1e-12))*temperature), angle=2*Math.PI*uniform();
        noise[j]=radius*Math.cos(angle); if (j+1<noise.length) noise[j+1]=radius*Math.sin(angle);
      }
      const output=await this.sessions.step.run({previous:this.tensor('float32',previous,[1,1,c.latent_dim]),
        noise:this.tensor('float32',noise,[1,c.latent_dim]),
        position:this.tensor('int64',BigInt64Array.of(BigInt(position)),[1]),...this.cacheInputs(cache,position)});
      this.append(cache,output,position++); previous=output.value.data;
      if (stop===null && i>=c.minimum_frames && output.eos.data[0]) stop=i+(c.eos_delay ?? framesAfterEos);
      const done=stop!==null && i>=stop;
      if (!done) pending.push(Float32Array.from(previous,(v,j)=>v*this.std[j]+this.mean[j]));
      if (pending.length && (pending.length===chunkFrames || done)) {
        const count=pending.length, latent=new Float32Array(chunkFrames*c.latent_dim);
        pending.forEach((a,j)=>latent.set(a,j*c.latent_dim));
        const feed={latent:this.tensor('float32',latent,[1,chunkFrames,c.latent_dim])};
        states.forEach((s,j)=>{if (decoder.inputNames.includes(`state_${j}`)) feed[`state_${j}`]=s;});
        const decoded=await decoder.run(feed);
        states=states.map((_,j)=>decoded[`next_${j}`]); pending=[];
        yield decoded.audio.data.slice(0,count*c.samples_per_frame);
      }
      if (done) return;
    }
    throw Error('No EOS before the generation safety limit');
  }
}
export function concatenate(chunks) {
  const output=new Float32Array(chunks.reduce((n,a)=>n+a.length,0));
  let offset=0; for (const chunk of chunks) { output.set(chunk,offset); offset+=chunk.length; } return output;
}
