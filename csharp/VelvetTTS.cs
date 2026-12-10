using System.Diagnostics;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace VelvetTts;

public sealed record AudioResult(float[] Audio,int SampleRate,Dictionary<string,double>? Timings=null)
{
    public void Save(string path) => AudioFiles.SaveWav(path,Audio,SampleRate);
}

/// <summary>CPU-only 7M/18M ONNX inference. Dispose streams before changing voice.</summary>
public sealed class VelvetTTS : IDisposable
{
    readonly Bundle bundle;
    readonly JsonElement config;
    readonly TextProcessor text;
    readonly Dictionary<string,InferenceSession> sessions=[];
    readonly SemaphoreSlim gate=new(1,1);
    readonly string folder;
    readonly int threads;
    readonly float[] embedding,mean,std;
    readonly float[][] defaultVoice;
    readonly int defaultFrames;
    float[][] voice;
    int voiceFrames;
    bool disposed;
    VoiceCatalog? catalog;
    Presets? presets;
    public int SampleRate => I("sample_rate");
    public Dictionary<string,double>? LastTimings { get; private set; }
    public string? SelectedVoice { get; private set; }
    public int VoiceFrames => voiceFrames;
    public double WarmupSeconds { get; }
    public bool HasAudioEncoder => bundle.Manifest.GetProperty("sections").TryGetProperty("encoder",out _);
    int I(string name) => config.GetProperty(name).GetInt32();
    int Width => I("kv_heads")*I("head_dim");

    public VelvetTTS(string modelPath,int threads=1)
    {
        if(threads<1) throw new ArgumentOutOfRangeException(nameof(threads));
        this.threads=threads;bundle=new Bundle(modelPath);config=bundle.Config;
        text=new TextProcessor(bundle.Section("tokenizer"),config.GetProperty("text"));
        embedding=bundle.Array("embedding");mean=bundle.Array("mean");std=bundle.Array("std");
        defaultFrames=voiceFrames=bundle.Manifest.GetProperty("arrays").GetProperty("voice").GetProperty("shape")[2].GetInt32();
        var raw=bundle.Array("voice");int stride=voiceFrames*Width;
        int caches=bundle.Manifest.GetProperty("arrays").GetProperty("voice").GetProperty("shape")[0].GetInt32();
        defaultVoice=voice=Enumerable.Range(0,caches).Select(i=>raw[(i*stride)..((i+1)*stride)]).ToArray();
        // ORT's C# API resolves external initializers beside the model graph.
        // One private temporary directory is removed by Dispose; no model downloads occur.
        folder=Path.GetFullPath(Path.Combine(Path.GetTempPath(),"velvet-"+Guid.NewGuid().ToString("N")));Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllBytes(Path.Combine(folder,"weights.bin"),bundle.Section("weights"));
            foreach(string name in new[]{"prefill","step","decoder","stream_decoder","encoder","voice_projection"})
                if(bundle.Manifest.GetProperty("sections").TryGetProperty(name,out _)) File.WriteAllBytes(Path.Combine(folder,name+".onnx"),bundle.Section(name));
            foreach(string name in new[]{"prefill","step","decoder","stream_decoder"}) Session(name);
            if(bundle.Manifest.GetProperty("sections").TryGetProperty("voices_comp",out _))
            {
                catalog=new VoiceCatalog(bundle.Section("voices_comp"),threads);UseVoice("alba");
                defaultVoice=voice;defaultFrames=voiceFrames;
            }
            WarmupSeconds=Warmup();
        }
        catch { Dispose();throw; }
    }
    InferenceSession Session(string name)
    {
        if(!sessions.TryGetValue(name,out var session))
        {
            using var options=new SessionOptions { IntraOpNumThreads=threads,InterOpNumThreads=1,GraphOptimizationLevel=GraphOptimizationLevel.ORT_ENABLE_ALL,LogSeverityLevel=OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR };
            sessions[name]=session=new InferenceSession(Path.Combine(folder,name+".onnx"),options);
        }
        return session;
    }
    static NamedOnnxValue F(string name,float[] data,params int[] shape) => NamedOnnxValue.CreateFromTensor(name,new DenseTensor<float>(data,shape));
    static NamedOnnxValue L(string name,long[] data,params int[] shape) => NamedOnnxValue.CreateFromTensor(name,new DenseTensor<long>(data,shape));
    float[][] Cache() => voice.Select(_=>new float[I("capacity")*Width]).ToArray();
    IEnumerable<NamedOnnxValue> CacheInputs(float[][] cache,int position) => cache.Select((a,i)=>
        NamedOnnxValue.CreateFromTensor($"cache_{i}",new DenseTensor<float>(a.AsMemory(0,position*Width),[1,position,I("kv_heads"),I("head_dim")])));
    void Append(float[][] cache,IDisposableReadOnlyCollection<DisposableNamedOnnxValue> output,int position)
    {
        for(int i=0;i<cache.Length;i++) output.First(x=>x.Name==$"updated_{i}").AsTensor<float>().ToArray().CopyTo(cache[i],position*Width);
    }
    int Prefix(float[] prompt,float[][] cache,int position)
    {
        var feed=new[]{F("previous",[],1,0,I("latent_dim")),F("text",prompt,1,prompt.Length/I("dimension"),I("dimension")),
            F("noise",new float[I("latent_dim")],1,I("latent_dim")),L("position",[position],1)}.Concat(CacheInputs(cache,position)).ToList();
        using var output=Session("prefill").Run(feed);Append(cache,output,position);
        return position+prompt.Length/I("dimension");
    }
    public VelvetTTS LoadVoices(string path) { gate.Wait();try { ObjectDisposedException.ThrowIf(disposed,this);catalog?.Dispose();catalog=new VoiceCatalog(path,threads);return this; } finally { gate.Release(); } }
    public VelvetTTS LoadPresets(string path) { gate.Wait();try { ObjectDisposedException.ThrowIf(disposed,this);presets=new Presets(path);return this; } finally { gate.Release(); } }
    public IReadOnlyList<VoiceMatch> SearchVoices(string query,int topK=3,string? gender=null)
    { gate.Wait();try { return (catalog??throw new InvalidOperationException("Load velvet_voices.vpack first")).Search(query,topK,gender); } finally { gate.Release(); } }
    public VelvetTTS UseVoice(string source)
    {
        gate.Wait();try
        {
            ObjectDisposedException.ThrowIf(disposed,this);
            if(File.Exists(source))
            {
                var (audio,rate)=AudioFiles.ReadWav(source);EncodeVoice(audio,rate);
            }
            else if(source.Equals("alba",StringComparison.OrdinalIgnoreCase) && defaultFrames>0) { voice=defaultVoice;voiceFrames=defaultFrames; }
            else if(presets?.TryGet(config.GetProperty("model").GetString()!,source,out var cache,out int frames)==true) { voice=cache!;voiceFrames=frames; }
            else
            {
                if(Path.HasExtension(source) || source.Contains('/') || source.Contains('\\')) throw new FileNotFoundException("Reference file not found",source);
                var match=(catalog??throw new InvalidOperationException("Load velvet_voices.vpack for character descriptions")).Resolve(source);
                if(catalog.IsLatent)
                {
                    var latent=catalog.Latent(match);
                    using var result=Session("voice_projection").Run([F("latent",latent,1,latent.Length/32,32)]);
                    Condition(result.First().AsTensor<float>().ToArray());
                }
                else EncodeVoice(catalog.Audio(match),24000);
                SelectedVoice=match.Name;
            }
            return this;
        } finally { gate.Release(); }
    }
    public VelvetTTS UseVoice(float[] audio,int sampleRate=24000)
    { gate.Wait();try { ObjectDisposedException.ThrowIf(disposed,this);EncodeVoice(audio,sampleRate);return this; } finally { gate.Release(); } }
    void EncodeVoice(float[] audio,int rate)
    {
        if(!HasAudioEncoder) throw new NotSupportedException("Compact bundles use packed voices; choose a full bundle to clone new audio");
        if(rate<1 || audio.Length==0 || audio.Any(x=>!float.IsFinite(x))) throw new ArgumentException("Provide finite, nonempty mono PCM and sample rate");
        audio=AudioFiles.Resample(audio,rate,SampleRate);int frame=SampleRate/50;
        if(audio.Length>=frame)
        {
            var levels=Enumerable.Range(0,audio.Length/frame).Select(i=>20*Math.Log10(Math.Sqrt(audio.AsSpan(i*frame,frame).ToArray().Average(x=>(double)x*x))+1e-12)).ToArray();
            double threshold=levels.Max()-35;int end=(Array.FindLastIndex(levels,x=>x>threshold)+1)*frame;
            var padded=new float[end+SampleRate*8/100];audio.AsSpan(0,end).CopyTo(padded);
            for(int i=0;i<frame;i++) padded[end-frame+i]*=1-(float)i/(frame-1);
            audio=padded;
        }
        using var result=Session("encoder").Run([F("audio",audio,1,1,audio.Length)]);
        var encoded=result.First().AsTensor<float>().ToArray();
        Condition(encoded);
    }
    void Condition(float[] encoded)
    {
        float[] bos=config.GetProperty("voice_bos").GetBoolean()?bundle.Array("voice_bos"):[];
        var prompt=bos.Concat(encoded).ToArray();
        if(prompt.Length/I("dimension")+8>=I("capacity")) throw new ArgumentException("Reference is too long");
        var cache=Cache();int endPosition=Prefix(prompt,cache,0);
        voice=cache.Select(a=>a[..(endPosition*Width)]).ToArray();voiceFrames=endPosition;
    }
    public int[] Tokenize(string value) => text.Encode(text.Prepare(value).Text);
    public IReadOnlyList<string> SplitText(string value) => text.Split(value).ToArray();
    public AudioResult Generate(string value,int seed=101,float temperature=.3f,bool profile=false)
    {
        var audio=Stream(value,seed,temperature,chunkFrames:16).SelectMany(x=>x).ToArray();
        return new(audio,SampleRate,profile?LastTimings:null);
    }
    public IReadOnlyList<AudioResult> Generate(IEnumerable<string> values,int seed=101,float temperature=.3f,bool profile=false) =>
        values.Select((value,i)=>Generate(value,seed+i,temperature,profile)).ToArray();
    public IEnumerable<float[]> Stream(string value,int seed=101,float temperature=.3f,int chunkFrames=4,CancellationToken cancellation=default)
    {
        if(!float.IsFinite(temperature) || temperature<0 || chunkFrames is not(4 or 16)) throw new ArgumentException("Invalid temperature or chunkFrames (4/16)");
        gate.Wait(cancellation);var watch=Stopwatch.StartNew();long samples=0;
        try
        {
            ObjectDisposedException.ThrowIf(disposed,this);int number=0;
            foreach(string part in text.Split(value))
            {
                var prepared=text.Prepare(part);
                foreach(var chunk in Synthesize(text.Encode(prepared.Text),seed+number++,temperature,prepared.Delay+2,chunkFrames,cancellation))
                { samples+=chunk.Length;yield return chunk; }
            }
        }
        finally { LastTimings=new(){["seconds"]=watch.Elapsed.TotalSeconds,["realtime"]=samples/(double)SampleRate/watch.Elapsed.TotalSeconds};gate.Release(); }
    }
    IEnumerable<float[]> Synthesize(int[] ids,int seed,float temperature,int eosDelay,int frames,CancellationToken cancellation)
    {
        int dim=I("dimension"),latent=I("latent_dim"),limit=(int)Math.Ceiling((ids.Length/config.GetProperty("tokens_per_second").GetDouble()+config.GetProperty("seconds_padding").GetDouble())*config.GetProperty("frame_rate").GetDouble());
        if(voiceFrames+ids.Length+limit+4>I("capacity")) throw new ArgumentException("Text/reference exceeds capacity");
        var cache=Cache();for(int i=0;i<cache.Length;i++) voice[i].CopyTo(cache[i],0);
        var prompt=new float[ids.Length*dim];for(int i=0;i<ids.Length;i++) Array.Copy(embedding,ids[i]*dim,prompt,i*dim,dim);
        int position=Prefix(prompt,cache,voiceFrames);int? stop=null;
        var previous=Enumerable.Repeat(float.NaN,latent).ToArray();var sampler=new Sampler((uint)seed);
        var decoder=Session(frames==4?"stream_decoder":"decoder");
        var specs=config.GetProperty("decoder_states").EnumerateArray().ToArray();
        var states=specs.Select((s,i)=>ZeroState($"state_{i}",s)).ToArray();var pending=new List<float[]>();
        for(int i=0;i<limit;i++)
        {
            cancellation.ThrowIfCancellationRequested();var noise=sampler.Noise(latent,temperature);
            using var output=Session("step").Run(new[]{F("previous",previous,1,1,latent),F("noise",noise,1,latent),L("position",[position],1)}.Concat(CacheInputs(cache,position)).ToList());
            Append(cache,output,position++);previous=output.First(x=>x.Name=="value").AsTensor<float>().ToArray();
            if(stop is null && i>=I("minimum_frames") && output.First(x=>x.Name=="eos").AsTensor<bool>().First())
                stop=i+(config.GetProperty("eos_delay").ValueKind==JsonValueKind.Null?eosDelay:I("eos_delay"));
            bool done=stop is not null && i>=stop;
            if(!done) pending.Add(previous.Select((v,j)=>v*std[j]+mean[j]).ToArray());
            if(pending.Count>0 && (pending.Count==frames || done))
            {
                var input=new float[frames*latent];for(int j=0;j<pending.Count;j++) pending[j].CopyTo(input,j*latent);
                var feed=new[]{F("latent",input,1,frames,latent)}.Concat(states.Where(s=>decoder.InputMetadata.ContainsKey(s.Name))).ToList();
                using var decoded=decoder.Run(feed);
                states=specs.Select((s,j)=>CopyState($"state_{j}",decoded.First(x=>x.Name==$"next_{j}"),s)).ToArray();
                var audio=decoded.First(x=>x.Name=="audio").AsTensor<float>().ToArray()[..(pending.Count*I("samples_per_frame"))];
                pending.Clear();yield return audio;
            }
            if(done) yield break;
        }
        throw new InvalidOperationException("No EOS before generation safety limit");
    }
    static int[] Shape(JsonElement s) => s.GetProperty("shape").EnumerateArray().Select(x=>x.GetInt32()).ToArray();
    static NamedOnnxValue ZeroState(string name,JsonElement s)
    { var shape=Shape(s);int n=shape.Aggregate(1,(a,b)=>a*b);return s.GetProperty("dtype").GetString()=="<i8"?L(name,new long[n],shape):F(name,new float[n],shape); }
    static NamedOnnxValue CopyState(string name,DisposableNamedOnnxValue output,JsonElement s) =>
        s.GetProperty("dtype").GetString()=="<i8"?L(name,output.AsTensor<long>().ToArray(),Shape(s)):F(name,output.AsTensor<float>().ToArray(),Shape(s));
    public double Warmup() { var watch=Stopwatch.StartNew();Generate("Hello, this is a warmup.");foreach(var _ in Stream("Hello, this is a warmup.")){}return watch.Elapsed.TotalSeconds; }
    public void Dispose()
    {
        gate.Wait();try
        {
            if(disposed) return;disposed=true;foreach(var session in sessions.Values) session.Dispose();catalog?.Dispose();
            if(!folder.StartsWith(Path.GetFullPath(Path.GetTempPath()),StringComparison.Ordinal)) throw new InvalidOperationException("Unexpected temporary directory");
            if(Directory.Exists(folder)) Directory.Delete(folder,true);
        }
        finally { gate.Release(); }
    }
    sealed class Sampler(uint state)
    {
        double Uniform()
        {
            unchecked { state+=0x6D2B79F5;uint t=(state^(state>>15))*(1|state);t^=t+(t^(t>>7))*(61|t);return (t^(t>>14))/4294967296.0; }
        }
        public float[] Noise(int n,float temperature)
        {
            var output=new float[n];
            for(int j=0;j<n;j+=2) { double r=Math.Sqrt(-2*Math.Log(Math.Max(Uniform(),1e-12))*temperature),a=2*Math.PI*Uniform();output[j]=(float)(r*Math.Cos(a));if(j+1<n) output[j+1]=(float)(r*Math.Sin(a)); }
            return output;
        }
    }
}
