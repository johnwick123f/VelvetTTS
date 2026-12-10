import math, types, warnings
from pathlib import Path
import torch
from torch.nn import functional as F
from pocket_tts.modules.stateful_module import StatefulModule
def trace(module, args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        return torch.jit.freeze(torch.jit.trace(module, args, check_trace=False, strict=False))
def capture(function, device, reset=None):
    stream = torch.cuda.Stream(device=device); stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        if reset: reset()
        function()
    torch.cuda.current_stream(device).wait_stream(stream)
    if reset: reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): output = function()
    return graph, output
def codec_state(mimi, batch, frames, rolling=False):
    return {name: module.init_state(batch, module.context-1 if rolling and name.startswith("decoder_transformer") else frames)
        for name, module in mimi.named_modules()
        if name.startswith(("upsample", "decoder_transformer", "decoder")) and isinstance(module, StatefulModule)
        and not (name.startswith("decoder_transformer") and getattr(mimi, "_one_pass", False))}
def rotate(x, cosine, sine):
    real, imaginary = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cosine - imaginary * sine, imaginary * cosine + real * sine), -1).flatten(-2).to(x.dtype)
@torch.jit.script
def grouped_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor):
    b, heads, t, d = q.shape; kv = k.shape[1]
    groups = heads // kv; q = q.reshape(b * kv, groups, t, d)
    k, v = k.reshape(b * kv, 1, -1, d), v.reshape(b * kv, 1, -1, d); mask = mask.repeat_interleave(kv, dim=0) if kv > 1 else mask
    out = F.scaled_dot_product_attention(q, k.expand(-1, groups, -1, -1), v.expand(-1, groups, -1, -1), mask)
    return out.reshape(b, heads, t, d)
def local_attention(q, k, v, context, history=0, block=32):
    """Exact sliding-window attention; work scales with the window, not sequence squared."""
    b, h, t, d = q.shape; chunks = (t + block - 1) // block
    right = chunks * block - t; q = F.pad(q, (0, 0, 0, right)).reshape(b * h, chunks, block, d)
    def windows(x):
        x = F.pad(x, (0, 0, context - 1 - history, right))
        return x.unfold(2, block + context - 1, block).transpose(-1, -2).reshape(b * h, chunks, block + context - 1, d)
    qi, ki = torch.arange(block, device=q.device)[:, None] + context - 1, torch.arange(block + context - 1, device=q.device)[None]
    causal = (qi >= ki) & (qi - ki < context); valid = torch.arange(chunks, device=q.device)[:, None, None] * block + ki - context + 1 + history >= 0
    out = F.scaled_dot_product_attention(q, windows(k), windows(v), causal & valid)
    return out.reshape(b, h, chunks * block, d)[:, :, :t]
def codec_attention(self, query, state, attn_mask=None):
    # Streaming has its own bounded-cache decoder; this handles offline sliding attention.
    if not self._one_pass() or torch.is_grad_enabled() or attn_mask is not None: return self._original_attention(query,state,attn_mask)
    b,t,_ = query.shape; h,d = self.num_heads,self.dim_per_head
    q,k,v = self.in_proj(query).reshape(b,t,3,h,d).unbind(2); q,k = self.rope(q,k,offset=0)
    out = local_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),self.context)
    return self.out_proj(out.transpose(1,2).reshape(b,t,h*d))
def optimize(model):
    for layer in model.mimi.decoder_transformer.transformer.layers:
        attention = layer.self_attn; attention._original_attention, attention._one_pass = attention.forward, lambda: getattr(model.mimi, '_one_pass', False)
        attention.forward = types.MethodType(codec_attention, attention)
    pack_sampler(model.flow_lm.flow_net)
def pack_sampler(net):
    """Pack independent conditioning projections into one GEMM per sample."""
    if net.num_time_conds: return
    for block in net.res_blocks:
        old = block.in_ln; block.in_ln = torch.nn.LayerNorm(net.model_channels, eps=old.eps, device=old.weight.device)
        block.in_ln.load_state_dict(old.state_dict())
    net.final_layer.norm_final = torch.nn.LayerNorm(net.model_channels, eps=net.final_layer.norm_final.eps, elementwise_affine=False)
    layers = [b.adaLN_modulation[1] for b in net.res_blocks]; layers.append(net.final_layer.adaLN_modulation[1])
    weight, bias = torch.cat([l.weight.detach() for l in layers]), torch.cat([l.bias.detach() for l in layers])
    net.modulation = torch.nn.Linear(weight.shape[1], weight.shape[0], device=weight.device)
    net.modulation.weight.data.copy_(weight); net.modulation.bias.data.copy_(bias)
    for layer in list(net.res_blocks) + [net.final_layer]: layer.adaLN_modulation[1] = torch.nn.Identity()
    def forward(self, condition, noise):
        x, width = self.input_proj(noise), self.model_channels; modulation = self.modulation(F.silu(self.cond_embed(condition)))
        for i, block in enumerate(self.res_blocks):
            shift, scale, gate = modulation[..., i * 3 * width : (i + 1) * 3 * width].chunk(3, -1)
            hidden = torch.addcmul(shift, block.in_ln(x), 1 + scale); x = torch.addcmul(x, gate, block.mlp(hidden))
        shift, scale = modulation[..., len(self.res_blocks) * 3 * width :].chunk(2, -1)
        return self.final_layer.linear(torch.addcmul(shift, self.final_layer.norm_final(x), 1 + scale))
    net.forward = types.MethodType(forward, net)
class DecodeStep(torch.nn.Module):
    """Explicit LM cache, shared RoPE/mask and fused residual matrix operations."""
    def __init__(self, model, capacity):
        super().__init__(); self.lm = model.flow_lm
        self.std, self.clamp, self.threshold = model.temp**0.5, model.noise_clamp, model.eos_threshold
        self.limit, self.pointwise = capacity, self.lm.flow_type == 'pointwise'; head = self.lm.transformer.layers[0].self_attn
        dimensions = torch.arange(head.dim_per_head//2, device=model.device)
        frequency = torch.exp(dimensions * (-2*math.log(head.rope.max_period)/head.dim_per_head))
        positions = torch.arange(capacity, device=model.device); angles = positions[:, None, None] * frequency
        self.register_buffer("positions", positions); self.register_buffer("rope", torch.polar(torch.ones_like(angles), angles))
    def transformer(self, x, state):
        b, t, _ = x.shape; single, values = torch.jit.is_tracing() or t == 1, next(iter(state.values()))
        position = values["offset"][:1]
        if not single: position = position + self.positions[:t]
        rotation, active = self.rope.index_select(0, position), self.limit if single else self.positions.shape[0]; keys = self.positions[:active]
        mask = (keys >= values["pad"][:, None])[:, None, None] & (keys[None] <= position[:, None])[None, None]
        for layer in self.lm.transformer.layers:
            attention = layer.self_attn; h, kv, d = attention.num_heads, attention.num_kv_heads, attention.dim_per_head
            projected = attention.in_proj(layer.norm1(x)); pairs = projected[..., : (h + kv) * d].reshape(b, t, h + kv, d // 2, 2)
            qk = torch.view_as_real(torch.view_as_complex(pairs.float()) * rotation).flatten(-2).to(projected.dtype)
            q, key = qk.split((h, kv), dim=2); value, cache = projected[..., (h + kv) * d:].reshape(b, t, kv, d), attention.get_state(state)['cache']
            cache[0].index_copy_(1, position, key); cache[1].index_copy_(1, position, value)
            k, v = cache[:, :, :active].unbind(0); k, v = k.transpose(1, 2), v.transpose(1, 2)
            if single and b < 4:
                scores = q.reshape(b, kv, h // kv, d) @ k.transpose(-1, -2) * d**-0.5
                out = (scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v).reshape(b, h, t, d)
            else: out = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, mask) if h == kv else grouped_attention(q.transpose(1, 2), k, v, mask)
            out = out.transpose(1, 2).reshape(b * t, h * d)
            if isinstance(attention.out_proj, torch.nn.Linear): x = x.reshape(b * t, -1).addmm_(out, attention.out_proj.weight.T).reshape(b, t, -1)
            else: x = x + attention.out_proj(out.reshape(b, t, h * d))
            x = layer._ff_block(x)
        return x
    def forward(self, previous, state):
        lm = self.lm; x = lm.input_linear(torch.where(torch.isnan(previous), lm.bos_emb, previous))
        condition = lm.z_proj(lm.out_norm(self.transformer(x, state)))[:, 0]
        eos, noise = lm.out_eos(condition) > self.threshold, torch.empty_like(previous[:, 0])
        if self.clamp is None: noise.normal_(std=self.std)
        else: torch.nn.init.trunc_normal_(noise, std=self.std, a=-self.clamp, b=self.clamp)
        value = lm.flow_net(condition, noise); value = (noise + value if self.pointwise else value)[:, None]
        next(iter(state.values()))["offset"].add_(1); previous.copy_(value)
        return value, eos.reshape(-1)
class Int4Linear(torch.nn.Module):
    def __init__(self, entry, bias, device):
        super().__init__(); self.out_features, self.in_features = entry["shape"]
        packed = torch.ops.aten._convert_weight_to_int4pack(entry["weight"].to(device), 2)
        self.register_buffer("packed", packed); self.register_buffer("scales", entry["scales"].to(device))
        self.register_buffer("bias", None if bias is None else bias.detach())
        self.register_buffer("weight", torch.empty(0, device=device))  # KV-cache device/dtype marker
    def forward(self, x):
        shape = x.shape[:-1] + (self.out_features,)
        if not x.numel(): return x.new_empty(shape, dtype=self.weight.dtype)
        out = torch.ops.aten._weight_int4pack_mm(x.reshape(-1, self.in_features).bfloat16(), self.packed, 32, self.scales)
        out = out.reshape(shape).to(self.weight.dtype)
        return out if self.bias is None else out + self.bias
def prepare(model, variant="7m-refl"):
    device, lm = model.device, model.flow_lm; path = Path(__file__).parent / "models" / f"velvet{variant.removesuffix('-refl')}.pt"
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if not torch.cuda.is_bf16_supported(): raise RuntimeError("GPU INT4 requires BF16 support; use quantized=False on this device.")
    missing, unexpected = lm.load_state_dict(checkpoint["remaining"], strict=False)
    assert set(missing) == {n + ".weight" for n in checkpoint["packed"]} and not unexpected
    for name, entry in checkpoint["packed"].items():
        parent, _, key = name.rpartition("."); setattr(lm.get_submodule(parent), key, Int4Linear(entry, lm.get_submodule(name).bias, device))
    lm.bfloat16(); original_run = model._run_flow_lm_and_increment_step
    def encode_audio(self, audio):
        raw = self.mimi.encode_to_latent(audio).to(self.flow_lm.speaker_proj_weight.dtype)
        return F.linear(raw, self.flow_lm.speaker_proj_weight)
    def run_prefix(self, model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None):
        if audio_conditioning is None or text_tokens is not None or backbone_input_latents is not None:
            return original_run(model_state, text_tokens, backbone_input_latents, audio_conditioning)
        hidden = self.flow_lm.transformer(audio_conditioning, model_state)
        for values in model_state.values(): values["offset"].add_(audio_conditioning.shape[1])
        return hidden, None
    model._encode_audio, model._run_flow_lm_and_increment_step = types.MethodType(encode_audio, model), types.MethodType(run_prefix, model)
    return "int4"
