using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;
using System.Text.RegularExpressions;
using Concentus;
using Concentus.Oggfile;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace VelvetTts;

public sealed record VoiceMatch(string Name,string Description,string Gender,double Score,double SemanticScore,
    string AudioEntry,string[] Aliases,string[] MatchedTerms,bool IdentityMatch,string? Note);

internal sealed class Presets
{
    readonly string path;
    readonly JsonElement models;
    public Presets(string path)
    {
        this.path=path;using var zip=ZipFile.OpenRead(path);
        models=JsonDocument.Parse(Bundle.Read(zip,"manifest.json")).RootElement.GetProperty("models").Clone();
    }
    public bool TryGet(string model,string name,out float[][]? cache,out int frames)
    {
        cache=null;frames=0;name=name.ToLowerInvariant().Replace(' ','_');
        if(!models.GetProperty(model.Split('-')[0]).TryGetProperty(name,out var item)) return false;
        using var zip=ZipFile.OpenRead(path);var raw=Bundle.Floats(Bundle.Read(zip,item.GetProperty("entry").GetString()!),true);
        var shape=item.GetProperty("shape").EnumerateArray().Select(x=>x.GetInt32()).ToArray();
        frames=shape[2];int stride=raw.Length/shape[0];cache=Enumerable.Range(0,shape[0]).Select(i=>raw[(i*stride)..((i+1)*stride)]).ToArray();
        return true;
    }
}

/// <summary>Original velvet_voices.vpack, without Python or network model downloads.</summary>
internal sealed class VoiceCatalog : IDisposable
{
    readonly ZipArchive zip;
    readonly JsonElement[] rows;
    readonly string[] documents;
    readonly Dictionary<string,int> vocab;
    readonly float[] vectors;
    readonly InferenceSession encoder;
    readonly int unknown,maxLength;
    readonly JsonElement presets;
    public bool IsLatent { get; }
    static readonly Dictionary<string,string[]> Genders=new() {
        ["male"]=["male","man","masculine","boy"],["female"]=["female","woman","feminine","girl"],
        ["androgynous"]=["androgynous","nonbinary","neutral"]};
    static readonly HashSet<string> GenderWords=Genders.Values.SelectMany(x=>x).ToHashSet();
    static readonly HashSet<string> Stop="a an the voice speaker speaks with in and of like sounding sound".Split(' ').ToHashSet();
    static string[] Words(string text) => Regex.Matches(text.ToLowerInvariant(),"[a-z0-9]+").Select(m=>m.Value).ToArray();
    static string S(JsonElement row,string name) => row.GetProperty(name).GetString()!;
    static string[] Aliases(JsonElement row) => row.GetProperty("aliases").EnumerateArray().Select(x=>x.GetString()!).ToArray();
    public VoiceCatalog(string path,int threads) : this(ZipFile.OpenRead(path),threads) { }
    public VoiceCatalog(byte[] data,int threads) : this(new ZipArchive(new MemoryStream(data),ZipArchiveMode.Read),threads) { }
    VoiceCatalog(ZipArchive archive,int threads)
    {
        zip=archive;
        var manifest=JsonDocument.Parse(Bundle.Read(zip,"manifest.json")).RootElement;
        int version=manifest.GetProperty("version").GetInt32();IsLatent=version==2;
        if(version is not (1 or 2) || S(manifest,"encoder")!="onnx") throw new InvalidDataException("Unsupported voice pack");
        presets=manifest.TryGetProperty("presets",out var stored)?stored.Clone():default;
        rows=manifest.GetProperty("voices").EnumerateArray().Select(x=>x.Clone()).ToArray();
        documents=manifest.GetProperty("documents").EnumerateArray().Select(x=>x.GetString()!).ToArray();
        unknown=manifest.GetProperty("unk_token_id").GetInt32();maxLength=manifest.GetProperty("max_length").GetInt32();
        var tokenizer=JsonDocument.Parse(Bundle.Read(zip,"model/tokenizer.json")).RootElement;
        vocab=tokenizer.GetProperty("model").GetProperty("vocab").EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value.GetInt32());
        byte[] npy=Bundle.Read(zip,"vectors.npy");
        int header=npy[6]==1?10+BinaryPrimitives.ReadUInt16LittleEndian(npy.AsSpan(8)):12+BinaryPrimitives.ReadInt32LittleEndian(npy.AsSpan(8));
        vectors=Bundle.Floats(npy[header..]);
        using var options=new SessionOptions { IntraOpNumThreads=threads,InterOpNumThreads=1 };
        encoder=new InferenceSession(Bundle.Read(zip,"model/encoder.onnx"),options);
    }
    int[] Tokenize(string text)
    {
        var ids=new List<int>();
        foreach(string word in Words(text))
        {
            var pieces=new List<int>();int start=0;
            while(start<word.Length && word.Length<=100)
            {
                int end=word.Length;
                while(end>start && !vocab.ContainsKey((start>0?"##":"")+word[start..end])) end--;
                if(end==start) break;
                pieces.Add(vocab[(start>0?"##":"")+word[start..end]]);start=end;
            }
            if(start==word.Length) ids.AddRange(pieces.Where(id=>id!=unknown));
        }
        return ids.Take(maxLength).ToArray();
    }
    public IReadOnlyList<VoiceMatch> Search(string query,int topK=3,string? gender=null)
    {
        if(string.IsNullOrWhiteSpace(query) || topK<1) throw new ArgumentException("Provide a nonempty voice query and positive topK");
        var words=Words(query).ToHashSet();var inferred=Genders.Where(g=>g.Value.Any(words.Contains)).Select(g=>g.Key).ToArray();
        if(inferred.Length>1 || gender is not null && (!Genders.ContainsKey(gender) || inferred.Length>0 && gender!=inferred[0])) throw new ArgumentException("Conflicting/invalid gender");
        gender??=inferred.FirstOrDefault();var terms=words.Except(Stop).Except(GenderWords).ToHashSet();
        string semantic=string.Join(' ',Words(query).Where(w=>!GenderWords.Contains(w)));
        var ids=Tokenize(semantic.Length>0?semantic:query);int width=Math.Max(1,ids.Length);
        var input=new long[width];var mask=new float[width];for(int i=0;i<ids.Length;i++) { input[i]=ids[i];mask[i]=1; }
        using var result=encoder.Run([NamedOnnxValue.CreateFromTensor("input_ids",new DenseTensor<long>(input,[1,width])),
            NamedOnnxValue.CreateFromTensor("attention_mask",new DenseTensor<float>(mask,[1,width]))]);
        var vector=result.First(x=>x.Name=="embeddings").AsTensor<float>().ToArray();var matches=new List<VoiceMatch>();
        for(int i=0;i<rows.Length;i++)
        {
            var row=rows[i];if(gender is not null && S(row,"gender")!=gender) continue;
            double similarity=0;for(int j=0;j<vector.Length;j++) similarity+=(double)vector[j]*vectors[i*vector.Length+j];
            var overlap=terms.Intersect(Words(documents[i])).Order().ToArray();var aliases=Aliases(row);
            bool identity=terms.Intersect(Words(string.Join(' ',new[]{S(row,"name")}.Concat(aliases)))).Any();
            double score=.75*similarity+.25*overlap.Length/Math.Max(1,terms.Count);
            matches.Add(new(S(row,"name"),S(row,"description"),S(row,"gender"),Math.Round(score,5),Math.Round(similarity,5),
                S(row,"audio_entry"),aliases,overlap,identity,identity?null:"Approximate voice/style match; no character-name or alias match."));
        }
        return matches.OrderByDescending(m=>m.Score).ThenBy(m=>m.Name,StringComparer.Ordinal).Take(topK).ToArray();
    }
    public VoiceMatch Resolve(string query)
    {
        string key=query.ToLowerInvariant().Replace(' ','_');
        if(presets.ValueKind==JsonValueKind.Object && presets.TryGetProperty(key,out var preset))
            return new(S(preset,"name"),"Standard voice","unknown",1,1,S(preset,"audio_entry"),[],[],true,null);
        var exact=rows.FirstOrDefault(r=>new[]{S(r,"name")}.Concat(Aliases(r)).Any(n=>n.Equals(query,StringComparison.OrdinalIgnoreCase)));
        if(exact.ValueKind!=JsonValueKind.Undefined) return new(S(exact,"name"),S(exact,"description"),S(exact,"gender"),1,1,S(exact,"audio_entry"),Aliases(exact),[],true,null);
        return Search(query,1).FirstOrDefault()??throw new ArgumentException("No matching voice");
    }
    public float[] Latent(VoiceMatch match) => Bundle.Floats(Bundle.Read(zip,match.AudioEntry));
    public float[] Audio(VoiceMatch match)
    {
        var bytes=Bundle.Read(zip,match.AudioEntry);using var stream=new MemoryStream(bytes);
        var decoder=OpusCodecFactory.CreateDecoder(48000,1);var ogg=new OpusOggReadStream(decoder,stream);
        var audio=new List<float>();
        while(ogg.HasNextPacket) { var packet=ogg.DecodeNextPacket();if(packet is not null) audio.AddRange(packet.Select(s=>s/32768f)); }
        if(audio.Count==0) throw new InvalidDataException("Empty voice audio");
        // Ogg granules and Opus pre-skip are measured at 48 kHz, independent of
        // the reference's original input sample rate. Honor both before resampling.
        int head=bytes.AsSpan().IndexOf("OpusHead"u8);
        int skip=head>=0?BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(head+10)):0;
        int end=(int)Math.Min(audio.Count,ogg.GranuleCount);
        return AudioFiles.Resample(audio.Skip(skip).Take(end-skip).ToArray(),48000);
    }
    public void Dispose() { encoder.Dispose();zip.Dispose(); }
}
