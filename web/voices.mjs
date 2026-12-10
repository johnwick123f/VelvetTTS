// The original velvet_voices.vpack is a ZIP: metadata, vectors, WordPiece vocab and ONNX encoder.
const words=s=>s.toLowerCase().match(/[a-z0-9]+/g)??[];
const genders={male:['male','man','masculine','boy'],female:['female','woman','feminine','girl'],androgynous:['androgynous','nonbinary','neutral']};
const genderWords=new Set(Object.values(genders).flat());
const stop=new Set('a an the voice speaker speaks with in and of like sounding sound'.split(' '));
const json=b=>JSON.parse(new TextDecoder().decode(b));
const intersect=(a,b)=>[...a].filter(w=>b.has(w));
export const half=h=>((h&32768)?-1:1)*(((h>>>10)&31)===0?(h&1023)*2**-24:
  ((h>>>10)&31)===31?((h&1023)?NaN:Infinity):(1+(h&1023)/1024)*2**(((h>>>10)&31)-15));
function floats(bytes,fp16=false) {
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength), size=fp16?2:4;
  return Float32Array.from({length:bytes.length/size},(_,i)=>fp16?half(view.getUint16(i*2,true)):view.getFloat32(i*4,true));
}
async function unzip(data,options) {
  const fn=options.unzipSync??(await import('fflate')).unzipSync;
  return fn(data instanceof Uint8Array?data:new Uint8Array(data));
}
export class Presets {
  static async load(data,options={}) { const p=new Presets();p.files=await unzip(data,options);p.models=json(p.files['manifest.json']).models;return p; }
  has(model,name) { return Boolean(this.models[model.split('-')[0]]?.[name.toLowerCase().replaceAll(' ','_')]); }
  get(model,name) {
    const item=this.models[model.split('-')[0]][name.toLowerCase().replaceAll(' ','_')], data=floats(this.files[item.entry],true);
    const width=item.shape.slice(1).reduce((a,b)=>a*b,1);
    return {frames:item.shape[2],cache:Array.from({length:item.shape[0]},(_,i)=>data.slice(i*width,(i+1)*width))};
  }
}
export class VoiceCatalog {
  static async load(data,ort,options={}) {
    const catalog=new VoiceCatalog();catalog.files=await unzip(data,options);
    catalog.manifest=json(catalog.files['manifest.json']);catalog.rows=catalog.manifest.voices;
    if (![1,2].includes(catalog.manifest.version) || catalog.manifest.encoder!=='onnx') throw Error('Unsupported voice pack');
    catalog.vocab=json(catalog.files['model/tokenizer.json']).model.vocab;
    const npy=catalog.files['vectors.npy'], view=new DataView(npy.buffer,npy.byteOffset,npy.byteLength);
    const header=npy[6]===1?10+view.getUint16(8,true):12+view.getUint32(8,true);
    catalog.vectors=floats(npy.subarray(header));catalog.ort=ort;
    catalog.session=await ort.InferenceSession.create(catalog.files['model/encoder.onnx'],{executionProviders:['wasm']});
    catalog.decodeAudio=options.decodeAudio;
    return catalog;
  }
  tokenize(text) {
    // Search inputs have already been normalized to lowercase ASCII words.
    const ids=[];
    for (const word of words(text)) {
      const pieces=[];let start=0;
      while (start<word.length && word.length<=100) {
        let end=word.length;
        while (end>start && this.vocab[(start?'##':'')+word.slice(start,end)]===undefined) end--;
        if (end===start) break;
        pieces.push(this.vocab[(start?'##':'')+word.slice(start,end)]);start=end;
      }
      if (start===word.length) ids.push(...pieces.filter(i=>i!==this.manifest.unk_token_id));
    }
    return ids.slice(0,this.manifest.max_length);
  }
  async search(query,{topK=3,gender=null}={}) {
    if (typeof query!=='string' || !query.trim() || !Number.isInteger(topK) || topK<1) throw Error('Invalid voice query/topK');
    const tokens=new Set(words(query)), inferred=Object.entries(genders).filter(([,terms])=>terms.some(w=>tokens.has(w))).map(([g])=>g);
    if (inferred.length>1 || (gender && inferred.length && gender!==inferred[0]) || (gender && !genders[gender])) throw Error('Conflicting/invalid voice gender');
    gender??=inferred[0];
    const terms=new Set([...tokens].filter(w=>!stop.has(w)&&!genderWords.has(w)));
    const semantic=words(query).filter(w=>!genderWords.has(w)).join(' ')||query;
    const ids=this.tokenize(semantic), width=Math.max(1,ids.length);
    const input=new BigInt64Array(width);ids.forEach((id,i)=>input[i]=BigInt(id));
    const result=await this.session.run({input_ids:new this.ort.Tensor('int64',input,[1,width]),
      attention_mask:new this.ort.Tensor('float32',Float32Array.from({length:width},(_,i)=>i<ids.length?1:0),[1,width])});
    const vector=result.embeddings.data;
    return this.rows.flatMap((row,i)=>{
      if (gender && row.gender!==gender) return [];
      let similarity=0;for (let j=0;j<vector.length;j++) similarity+=vector[j]*this.vectors[i*vector.length+j];
      const overlap=intersect(terms,new Set(words(this.manifest.documents[i])));
      return [{...row,score:0.75*similarity+0.25*overlap.length/Math.max(1,terms.size)}];
    }).sort((a,b)=>b.score-a.score||a.name.localeCompare(b.name)).slice(0,topK);
  }
  async audio(match) {
    const bytes=this.files[match.audio_entry];
    if (this.manifest.version===2) return {latents:floats(bytes)};
    if (this.decodeAudio) return this.decodeAudio(bytes);
    return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  }
  preset(name) { return this.manifest.presets?.[name.toLowerCase().replaceAll(' ','_')]; }
  async dispose() { await this.session.release(); }
}
