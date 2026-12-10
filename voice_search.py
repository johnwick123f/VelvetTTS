from pathlib import Path
import argparse, io, json, math, re, zipfile
import numpy as np
import onnxruntime as ort
from functools import lru_cache
ROOT, MODEL = Path(__file__).resolve().parent, 'minishlab/potion-base-2M'
GENDERS = {'male': {'male', 'man', 'masculine', 'boy'},
           'female': {'female', 'woman', 'feminine', 'girl'},
           'androgynous': {'androgynous', 'nonbinary', 'neutral'}}
GENDER_WORDS = set().union(*GENDERS.values()); STOP = {'a','an','the','voice','speaker','speaks','with','in','and','of','like','sounding','sound'}
def words(text): return set(re.findall(r'[a-z0-9]+', text.lower()))
def requested_gender(text):
    tokens = words(text); found = [gender for gender, terms in GENDERS.items() if tokens & terms]
    if len(found) > 1: raise ValueError('Specify one voice gender, or omit gender to search all voices.')
    return found[0] if found else None
class OnnxEncoder:
    """Tokenize locally, execute embedding lookup/pooling/normalization in ORT."""
    def __init__(self, model_bytes, tokenizer_bytes, unk_id, max_length):
        from tokenizers import Tokenizer
        import sys
        options, cpu = ort.SessionOptions(), sys.modules.get(f'{__package__}.cpu')
        if cpu is not None and cpu._pool_threads is not None: options.use_per_session_threads = False
        else: options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model_bytes, sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_str(tokenizer_bytes.decode('utf-8')); self.tokenizer.no_padding()
        self.tokenizer.no_truncation(); self.unk_id, self.max_length = unk_id, max_length
    def encode(self, sentences, normalize=True):
        if not normalize: raise ValueError('This encoder returns normalized vectors only.')
        ids = [[i for i in item.ids if i != self.unk_id][:self.max_length]
               for item in self.tokenizer.encode_batch(sentences, add_special_tokens=False)]
        if not ids: return np.empty((0,64),dtype=np.float32)
        width = max(1,max(map(len,ids))); tokens, mask = np.zeros((len(ids), width), np.int64), np.zeros((len(ids), width), np.float32)
        for index,row in enumerate(ids):
            tokens[index,:len(row)] = row; mask[index,:len(row)] = 1
        return self.session.run(['embeddings'],{'input_ids':tokens,'attention_mask':mask})[0]
class VoiceSearch:
    """Local catalog search with optional gender filters and decoded/encoded audio."""
    def __init__(self, bundle=ROOT/'velvet_voices.vpack'):
        self.bundle = io.BytesIO(bundle) if isinstance(bundle,(bytes,bytearray,memoryview)) else Path(bundle).resolve()
        with zipfile.ZipFile(self.bundle) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            if manifest.get('version') not in (1,2): raise ValueError('Unsupported voice pack version.')
            self.presets = manifest.get('presets',{})
            self.rows, self.documents = manifest['voices'], manifest['documents']
            self.vectors = np.load(io.BytesIO(archive.read('vectors.npy')), allow_pickle=False)
            if manifest.get('encoder') != 'onnx': raise ValueError('The voice pack must contain an ONNX encoder.')
            self.model = OnnxEncoder(archive.read('model/encoder.onnx'),
                                     archive.read('model/tokenizer.json'),
                                     manifest['unk_token_id'], manifest['max_length'])
        if self.vectors.shape[0] != len(self.rows) or len(self.documents) != len(self.rows): raise ValueError('Invalid voice pack index.')
    def audio(self, name):
        """Return encoded Ogg Opus bytes by character name."""
        row = next((r for r in self.rows if r['name'].casefold()==name.casefold()), None)
        if row is None: raise KeyError(name)
        with zipfile.ZipFile(self.bundle) as archive: return archive.read(row['audio_entry'])
    def latent(self, query):
        """Resolve a compact preset, catalog name or description without decoding audio."""
        row=self.presets.get(query.casefold().replace(' ','_')) or next((r for r in self.rows if query.casefold() in [n.casefold() for n in [r['name'],*r['aliases']]]),None)
        if row is None: row=self.search(query,top_k=1,load_audio=False)[0]
        with zipfile.ZipFile(self.bundle) as archive: return np.frombuffer(archive.read(row['audio_entry']),dtype='<f4').reshape(1,-1,32)
    @staticmethod
    def decode(audio_bytes):
        """Return (mono float32 NumPy samples, 24000 Hz), requires av."""
        import av
        resampler, chunks = av.AudioResampler(format='fltp', layout='mono', rate=24000), []
        with av.open(io.BytesIO(audio_bytes)) as container:
            for frame in container.decode(audio=0): chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        if not chunks: raise ValueError('Audio contains no decoded samples.')
        return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32), 24000
    def search(self, query, top_k=3, gender=None, load_audio=True, audio_format='numpy'):
        """Rank voices; return metadata and optionally mono PCM or encoded Ogg."""
        if audio_format not in {'numpy', 'ogg'}: raise ValueError("audio_format must be 'numpy' or 'ogg'.")
        if not query.strip(): raise ValueError('Query cannot be empty.')
        if top_k < 1: raise ValueError('top_k must be positive.')
        inferred = requested_gender(query)
        if gender and gender not in GENDERS: raise ValueError('gender must be male, female, or androgynous.')
        if gender and inferred and gender != inferred: raise ValueError('Query and explicit gender filter conflict.')
        gender, query_words = gender or inferred, words(query) - STOP - GENDER_WORDS
        # Gender is handled by the filter; do not let it dominate semantic ranking.
        semantic_query = ' '.join(w for w in re.findall(r'[a-z0-9]+', query.lower()) if w not in GENDER_WORDS)
        vector = self.model.encode([semantic_query or query], normalize=True)[0]; semantic, matches = self.vectors @ vector, []
        for i,row in enumerate(self.rows):
            if gender and row['gender'] != gender: continue
            indexed_words=words(self.documents[i]); overlap=len(query_words & indexed_words)/max(1,len(query_words))
            score, identity_words = 0.75 * float(semantic[i]) + 0.25 * overlap, words(' '.join([row['name'], *row['aliases']]))
            identity_terms=query_words & identity_words
            matches.append(dict(identity_match=bool(identity_terms),name=row['name'],description=row['description'],gender=row['gender'],
                                audio_entry=row['audio_entry'],mime_type='audio/ogg; codecs=opus',score=round(score,5),semantic_score=round(float(semantic[i]),5),
                                matched_terms=sorted(query_words & indexed_words),
                                note=None if identity_terms else 'Approximate voice/style match; no character-name or alias match.'))
        results = sorted(matches,key=lambda r:(-r['score'],r['name']))[:top_k]
        if load_audio:
            with zipfile.ZipFile(self.bundle) as archive:
                for result in results:
                    encoded = archive.read(result['audio_entry']); result['audio_format'] = audio_format
                    if audio_format == 'numpy':
                        result['audio'], result['sample_rate'] = self.decode(encoded); result.pop('mime_type', None)
                    else: result['audio'] = encoded
        return results
class VoiceCreator(VoiceSearch):
    """Search existing voices and transform them; does not synthesize new speech."""
    def create(self, query, speed=1.0, pitch=0.0, top_k=3, gender=None):
        """Return catalog matches transformed by speed factor and semitone pitch."""
        speed, pitch = controls(speed, pitch); matches = self.search(query, top_k=top_k, gender=gender)
        for match in matches:
            match['audio'] = transform(match['audio'], match['sample_rate'], speed, pitch); match.update(speed=speed, pitch=pitch)
        return matches
@lru_cache(maxsize=1)
def _catalog(): return VoiceSearch()
def reference(source, sample_rate=None, *, pitch=0.0, speed=1.0):
    """Resolve file/description/mono PCM, then transform the reference once."""
    speed, pitch = controls(speed, pitch)
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_file():
            import soundfile as sf
            source, sample_rate = sf.read(path, dtype='float32', always_2d=True); source = source.mean(axis=1)
        elif isinstance(source, Path) or path.suffix.lower() in {'.wav','.mp3','.flac','.ogg','.opus','.m4a'} or '/' in str(source) or '\\' in str(source):
            raise FileNotFoundError(path)
        else:
            matches = _catalog().search(source, top_k=1)
            if not matches: raise ValueError('No matching voice in velvet_voices.vpack.')
            source, sample_rate = matches[0]['audio'], matches[0]['sample_rate']
    audio = np.asarray(source, dtype=np.float32)
    if audio.ndim!=1 or not audio.size or not np.isfinite(audio).all(): raise ValueError('Provide finite, nonempty mono PCM.')
    sample_rate = 24000 if sample_rate is None else sample_rate
    if not isinstance(sample_rate,int) or isinstance(sample_rate,bool) or sample_rate<=0: raise ValueError('sample_rate must be a positive integer.')
    if sample_rate!=24000:
        from scipy.signal import resample_poly
        divisor = math.gcd(sample_rate,24000); audio = resample_poly(audio,24000//divisor,sample_rate//divisor)
    return transform(audio, 24000, speed, pitch), 24000
def controls(speed, pitch):
    """Validate the shared reference transform controls."""
    try:
        speed, pitch = float(speed), float(pitch)
    except (TypeError, ValueError): raise ValueError('speed and pitch must be finite numbers.') from None
    if not np.isfinite(speed) or speed <= 0: raise ValueError('speed must be finite and greater than zero.')
    if not np.isfinite(pitch): raise ValueError('pitch must be finite (in semitones).')
    return speed, pitch
def transform(audio, sample_rate, speed, pitch):
    """Adjust the reference once; no processing is added to generated chunks."""
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if speed != 1.0 or pitch != 0.0:
        from pedalboard import time_stretch
        audio = time_stretch(audio, sample_rate, stretch_factor=speed,
                             pitch_shift_in_semitones=pitch, high_quality=True,
                             preserve_formants=True)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('query')
    parser.add_argument('--bundle',type=Path,default=ROOT/'velvet_voices.vpack'); parser.add_argument('--output',type=Path,help='Save top match as an Ogg Opus file')
    parser.add_argument('--top',type=int,default=3); parser.add_argument('--gender',choices=list(GENDERS))
    args=parser.parse_args(); matches=VoiceSearch(args.bundle).search(args.query,args.top,args.gender,audio_format='ogg')
    if args.output and matches: args.output.write_bytes(matches[0]['audio'])
    print(json.dumps([{k:v for k,v in r.items() if k!='audio'} for r in matches],indent=2))
