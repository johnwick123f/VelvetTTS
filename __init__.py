"""ONNX CPU or Torch INT4 GPU, behind the same small API."""
from dataclasses import dataclass
from pathlib import Path
import math, re, time
from functools import lru_cache

@lru_cache(maxsize=1)
def normalizer():
    from wetext import Normalizer
    return Normalizer(lang="en", operator="tn")

@lru_cache(maxsize=256)
def normalize(text):
    """Expand numbers and symbols before either backend tokenizes English text."""
    text = re.sub(r"(?<!\w)\d{3}[- ]\d{3}[- ]\d{3,4}(?!\w)", lambda m: " ".join(c for c in m[0] if c.isdigit()), text)
    return normalizer().normalize(text)
def positive(value,name):
    if not isinstance(value,int) or isinstance(value,bool) or value<1: raise ValueError(f"{name} must be a positive integer")
    return value
@dataclass
class Result:
    """Mono CPU arrays/tensors, one per input; timings are optional seconds."""
    waveforms: list; sample_rate: int; timings: dict | None = None
    @property
    def audio(self):
        if len(self.waveforms)!=1: raise ValueError("Use waveforms for a batch")
        return self.waveforms[0]
    def save(self,path):
        import numpy as np
        import wave
        path=Path(path)
        if path.suffix.lower()==".wav" and len(self.waveforms)!=1: raise ValueError("Use a directory for a batch")
        paths=[path] if path.suffix.lower()==".wav" else [path/f"audio_{i:03d}.wav" for i in range(len(self.waveforms))]
        for target,audio in zip(paths,self.waveforms):
            target.parent.mkdir(parents=True,exist_ok=True)
            with wave.open(str(target),"wb") as output:
                output.setparams((1,2,self.sample_rate,0,"NONE","not compressed"))
                output.writeframes((np.clip(np.asarray(audio),-1,1)*32767).astype("<i2").tobytes())
        return paths
class Warmup:
    def _ready(self):
        self.warmup_seconds=self.warmup(streaming=True); return self
    def warmup(self, streaming=False, chunk_frames=4):
        start = time.perf_counter(); count = 1 if self.backend == "onnx-int8" else self.batch_size
        self.generate(["Hello, this is a warmup."] * count)
        if streaming:
            stream = self.stream("Hello, this is a warmup.", chunk_frames); next(stream); stream.close()
        return time.perf_counter() - start
class VelvetTTS:
    def __new__(cls, device="auto", **options):
        for name,default in (("batch_size",1),("cpu_threads",8),("capacity",512)): positive(options.setdefault(name,default),name)
        model=options.setdefault("model","18m").removesuffix("-refl")
        if model not in ("7m","18m"): raise ValueError("model must be 7m or 18m")
        temperature=options.setdefault("temperature",0.3)
        if not math.isfinite(temperature) or temperature<0: raise ValueError("Invalid temperature")
        if device=="auto" and (Path(__file__).parent/"models"/f"velvet{model}.pt").is_file():
            try:
                import torch
                device="cuda" if torch.cuda.is_available() else "cpu"
            except ImportError: device="cpu"
        if device=="auto": device="cpu"
        if device=="cpu":
            from .cpu import CPU
            return CPU(device=device,**options)._ready()
        if options.pop('compact',False): raise ValueError('Compact ONNX bundles require device="cpu"')
        from .engine import VelvetTTS as GPU
        return GPU(device=device,**options)._ready()
__version__, __all__ = '0.7.0', ['VelvetTTS']
