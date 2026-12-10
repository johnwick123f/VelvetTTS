using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML.Tokenizers;
using Google.Protobuf;

namespace VelvetTts;

// Both language adapters consume the same .vtts, .vpack and preset files.
internal sealed class Bundle
{
    readonly byte[] bytes;
    readonly int start;
    public JsonElement Manifest { get; }
    public JsonElement Config => Manifest.GetProperty("config");
    public Bundle(string path)
    {
        bytes=File.ReadAllBytes(path);
        if (bytes.Length<12 || Encoding.ASCII.GetString(bytes,0,8)!="VTTSONX1") throw new InvalidDataException("Invalid Velvet bundle");
        int length=BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(8)); start=12+length;
        Manifest=JsonDocument.Parse(bytes.AsMemory(12,length)).RootElement.Clone();
        if (Manifest.GetProperty("version").GetInt32()!=1) throw new InvalidDataException("Unsupported bundle version");
    }
    public byte[] Section(string name)
    {
        var s=Manifest.GetProperty("sections").GetProperty(name);
        return bytes.AsSpan(start+s.GetProperty("offset").GetInt32(),s.GetProperty("size").GetInt32()).ToArray();
    }
    public float[] Array(string name) => Floats(Section(name),Manifest.GetProperty("arrays").GetProperty(name).GetProperty("dtype").GetString()=="<f2");
    public static float[] Floats(byte[] data,bool half=false)
    {
        var output=new float[data.Length/(half?2:4)];
        for(int i=0;i<output.Length;i++) output[i]=half?(float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(i*2))):BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i*4)));
        return output;
    }
    public static byte[] Read(ZipArchive zip,string name)
    {
        using var input=(zip.GetEntry(name)??throw new InvalidDataException($"Missing {name}")).Open();
        using var output=new MemoryStream();input.CopyTo(output);return output.ToArray();
    }
}

internal sealed class TextProcessor
{
    readonly SentencePieceTokenizer tokenizer;
    readonly Dictionary<string,(int Id,float Score)> pieces=[];
    readonly List<string> vocabulary=[];
    readonly HashSet<int> regular=[];
    readonly JsonElement options;
    readonly int maxPiece;
    readonly float unknownScore;
    public TextProcessor(byte[] model,JsonElement options)
    {
        using var stream=new MemoryStream(model);
        tokenizer=SentencePieceTokenizer.Create(stream,addBeginningOfSentence:false,addEndOfSentence:false);
        this.options=options;
        // Keep the model's original byte-piece IDs. ML.Tokenizers 3.0's Unigram byte
        // fallback uses a different offset for this model; normalization is shared.
        using var input=new CodedInputStream(model);
        uint tag;
        while((tag=input.ReadTag())!=0)
        {
            if(tag!=10) { input.SkipLastField();continue; }
            using var piece=new CodedInputStream(input.ReadBytes().ToByteArray());
            string value="";float score=0;int kind=1;uint field;
            while((field=piece.ReadTag())!=0)
                switch(field) { case 10:value=piece.ReadString();break;case 21:score=piece.ReadFloat();break;case 24:kind=piece.ReadInt32();break;default:piece.SkipLastField();break; }
            int id=vocabulary.Count;vocabulary.Add(value);
            if(kind is 1 or 4 or 6) pieces[value]=(id,score);
            if(kind is 1 or 4) regular.Add(id);
        }
        maxPiece=pieces.Keys.Max(p=>p.Length);
        unknownScore=pieces.Values.Where(p=>regular.Contains(p.Id)).Min(p=>p.Score)-10;
    }
    public int[] Encode(string text)
    {
        string normalized=tokenizer.Normalizer!.Normalize(text).Replace(' ','▁');
        if(normalized.Length>0 && normalized[0]!='▁') normalized="▁"+normalized;
        // Unigram Viterbi: maximize summed piece scores, then emit UTF-8 byte IDs
        // for uncovered Unicode characters. No model-specific token-ID adjustment.
        int n=normalized.Length;
        var scores=Enumerable.Repeat(float.NegativeInfinity,n+1).ToArray();scores[0]=0;
        var previous=new int[n+1];var token=Enumerable.Repeat(-1,n+1).ToArray();
        void Update(int end,int start,float score,int id)
        { if(score>scores[end]) { scores[end]=score;previous[end]=start;token[end]=id; } }
        for(int start=0;start<n;start++)
        {
            if(float.IsNegativeInfinity(scores[start])) continue;
            int runeLength=Rune.GetRuneAt(normalized,start).Utf16SequenceLength;bool single=false;
            for(int length=1;length<=Math.Min(maxPiece,n-start);length++)
                if(pieces.TryGetValue(normalized.Substring(start,length),out var entry) && regular.Contains(entry.Id))
                {
                    Update(start+length,start,scores[start]+entry.Score,entry.Id);
                    if(length==runeLength) single=true;
                }
            if(!single) Update(start+runeLength,start,scores[start]+unknownScore,-1);
        }
        var path=new List<(int Start,int End,int Id)>();
        for(int end=n;end>0;end=previous[end]) path.Add((previous[end],end,token[end]));
        path.Reverse();var ids=new List<int>();
        foreach(var part in path)
            if(part.Id>=0) ids.Add(part.Id);
            else foreach(byte b in Encoding.UTF8.GetBytes(normalized[part.Start..part.End])) ids.Add(pieces[$"<0x{b:X2}>"].Id);
        return ids.ToArray();
    }
    string Decode(IEnumerable<int> ids)
    {
        var output=new StringBuilder();var bytes=new List<byte>();
        void Flush() { if(bytes.Count>0) { output.Append(Encoding.UTF8.GetString(bytes.ToArray()));bytes.Clear(); } }
        foreach(int id in ids)
        {
            string piece=vocabulary[id];
            if(piece.Length==6 && piece.StartsWith("<0x",StringComparison.Ordinal)) bytes.Add(Convert.ToByte(piece.Substring(3,2),16));
            else { Flush();output.Append(piece); }
        }
        Flush();string text=output.ToString().Replace('▁',' ');return text.StartsWith(' ')?text[1..]:text;
    }
    public (string Text,int Delay) Prepare(string text)
    {
        text=text.Trim();var replacements=options.GetProperty("replace_characters");
        if (replacements.EnumerateObject().Any())
        {
            text=string.Concat(text.Select(c=>replacements.TryGetProperty(c.ToString(),out var v)?v.GetString():c.ToString()));
            text=Regex.Replace(text,@"\s+"," ");text=Regex.Replace(text,@"([.!?…])\s*[,;:]","$1");
        }
        if(text.Length==0) throw new ArgumentException("Provide nonempty text");
        text=text.Replace('\n',' ').Replace('\r',' ').Replace("  "," ");
        if(options.GetProperty("remove_semicolons").GetBoolean()) text=text.Replace(';',',');
        int words=Regex.Split(text.Trim(),@"\s+").Length;
        if(options.GetProperty("capitalize_first_letter").GetBoolean()) text=char.ToUpperInvariant(text[0])+text[1..];
        if(options.GetProperty("append_terminal_punctuation").GetBoolean())
        {
            string core=text.TrimEnd('"','\'','”','’',')',']','»',' '),closers=text[core.Length..].Trim();
            if(core.Length>0 && !".!?…".Contains(core[^1])) text=",;:-–—".Contains(core[^1])?core.TrimEnd(",;:-–— ".ToCharArray())+"."+closers:text+".";
        }
        if(options.GetProperty("pad_with_spaces_for_short_inputs").GetBoolean() && words<5) text=new string(' ',8)+text;
        return (text,words<=4?3:1);
    }
    public IEnumerable<string> Split(string text,int maximum=50)
    {
        List<(int Count,string Text)> Segments(int[] ids,HashSet<int> marks,bool decimals=false)
        {
            var boundaries=new List<int>{0};bool previous=false;
            for(int i=0;i<ids.Length;i++)
            {
                if(previous && !marks.Contains(ids[i]))
                {
                    string a=Decode(ids[..i]),b=Decode(ids[i..]);
                    bool number=decimals && a.Length>=2 && a[^1]=='.' && char.IsDigit(a[^2]) && b.Length>0 && char.IsDigit(b[0]);
                    if(!number) boundaries.Add(i);
                }
                previous=marks.Contains(ids[i]);
            }
            boundaries.Add(ids.Length);
            return boundaries.Zip(boundaries.Skip(1),(a,b)=>(b-a,Decode(ids[a..b]))).ToList();
        }
        var sentences=Segments(Encode(Prepare(text).Text.Trim()),Encode(".!...?").Skip(1).ToHashSet(),true);
        var refined=new List<(int Count,string Text)>();
        foreach(var sentence in sentences)
        {
            var parts=sentence.Count>maximum?Segments(Encode(sentence.Text.Trim()),Encode(",;:").Skip(1).ToHashSet()):[];
            refined.AddRange(parts.Count>1?parts:[sentence]);
        }
        string current="";int size=0;
        foreach(var part in refined)
        {
            if(current.Length>0 && size+part.Count>maximum) { yield return current.Trim();current="";size=0; }
            current=current.Length>0?current+" "+part.Text:part.Text;size+=part.Count;
        }
        if(current.Length>0) yield return current.Trim();
    }
}

public static class AudioFiles
{
    public static (float[] Audio,int SampleRate) ReadWav(string path)
    {
        using var r=new BinaryReader(File.OpenRead(path));
        if(new string(r.ReadChars(4))!="RIFF") throw new InvalidDataException("Provide a RIFF WAV file or decoded mono PCM");
        r.ReadUInt32();if(new string(r.ReadChars(4))!="WAVE") throw new InvalidDataException("Invalid WAV");
        int format=0,channels=0,rate=0,bits=0;byte[]? data=null;
        while(r.BaseStream.Position+8<=r.BaseStream.Length)
        {
            string id=new(r.ReadChars(4));int size=r.ReadInt32();long end=r.BaseStream.Position+size;
            if(size<0 || end>r.BaseStream.Length) throw new InvalidDataException("Truncated WAV");
            if(id=="fmt ") { format=r.ReadUInt16();channels=r.ReadUInt16();rate=r.ReadInt32();r.ReadInt32();r.ReadUInt16();bits=r.ReadUInt16(); }
            if(id=="data") data=r.ReadBytes(size);
            r.BaseStream.Position=end+(size&1);
        }
        if(data is null || channels<1 || rate<1 || !(format==1 && new[]{8,16,24,32}.Contains(bits) || format==3 && bits==32)) throw new NotSupportedException("Use PCM 8/16/24/32-bit or float32 WAV");
        int width=bits/8;var output=new float[data.Length/(width*channels)];
        for(int i=0;i<output.Length;i++) for(int ch=0;ch<channels;ch++)
        {
            int j=(i*channels+ch)*width;
            float v=format==3?BitConverter.ToSingle(data,j):bits switch {
                8=>(data[j]-128)/128f,16=>BinaryPrimitives.ReadInt16LittleEndian(data.AsSpan(j))/32768f,
                24=>((data[j]|data[j+1]<<8|data[j+2]<<16)<<8>>8)/8388608f,
                _=>BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(j))/2147483648f};
            output[i]+=v/channels;
        }
        return(output,rate);
    }
    public static void SaveWav(string path,float[] audio,int sampleRate=24000)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var w=new BinaryWriter(File.Create(path));
        w.Write(Encoding.ASCII.GetBytes("RIFF"));w.Write(36+audio.Length*2);w.Write(Encoding.ASCII.GetBytes("WAVEfmt "));
        w.Write(16);w.Write((short)1);w.Write((short)1);w.Write(sampleRate);w.Write(sampleRate*2);w.Write((short)2);w.Write((short)16);
        w.Write(Encoding.ASCII.GetBytes("data"));w.Write(audio.Length*2);
        foreach(float value in audio) w.Write((short)Math.Round(Math.Clamp(value,-1,1)*32767));
    }
    internal static float[] Resample(float[] input,int from,int to=24000)
    {
        if(from==to) return input;
        double ratio=(double)from/to,cutoff=Math.Min(1,1/ratio)*.95;int radius=(int)Math.Ceiling(16/cutoff);
        var output=new float[(int)Math.Ceiling(input.Length/ratio)];
        for(int i=0;i<output.Length;i++)
        {
            double position=i*ratio,value=0,weight=0;
            for(int j=Math.Max(0,(int)Math.Ceiling(position-radius));j<=Math.Min(input.Length-1,(int)Math.Floor(position+radius));j++)
            {
                double distance=position-j,x=Math.PI*distance*cutoff;
                double w=(x==0?1:Math.Sin(x)/x)*(.5+.5*Math.Cos(Math.PI*distance/radius));
                value+=input[j]*w;weight+=w;
            }
            output[i]=(float)(value/weight);
        }
        return output;
    }
}
