#!/usr/bin/env python3
"""Converts a Hunyuan3D-2mv shape checkpoint (tencent/Hunyuan3D-2mv, subfolder
hunyuan3d-dit-v2-mv or hunyuan3d-dit-v2-mv-turbo) into one gufo safetensors file for the
`hunyuan3d_mv` object_generation provider (model ids hunyuan3d-2mv / hunyuan3d-2mv-turbo).

    python -I convert_to_gufo.py <...>/hunyuan3d-dit-v2-mv/model.fp16.safetensors OUT.safetensors
    python -I convert_to_gufo.py <...>/hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors OUT.safetensors
    python -I convert_to_gufo.py SOURCE --dry-run

The variant is read from the config.yaml next to the source (guidance_embed: true and the
ConsistencyFlowMatchEulerDiscreteScheduler = turbo); --variant overrides it. The checkpoint
holds three state dicts with the prefixes "model." (Hunyuan3DDiT), "vae." (ShapeVAE) and
"conditioner." (DINOv2-giant with view embedding). Tensors are streamed one at a time.

What the converter writes
  * model.* -> dit.*  names kept (double_blocks.N.img_attn.qkv, single_blocks.N.linear1, ...),
    except the QK RMSNorm scales `*.norm.{query,key}_norm.scale` -> `*.weight` (the HIP
    runtime's norm naming) and the final_layer.adaLN_modulation.1 Linear.
  * conditioner.main_image_encoder.model.* -> dino.*   (HF Dinov2Model, SwiGLU FFN)
      embeddings.cls_token -> dino.cls [W]; patch projection -> dino.patch (Linear [W, 3*14*14]);
      position_embeddings -> dino.pos [1 + g*g, W] (518 px: no resampling);
      layer i: norm1/norm2, attention q|k|v fused -> attn.qkv, attention.output.dense with
      layer_scale1 folded in -> attn.proj, mlp.weights_in split into mlp.gate (first half,
      SiLU) / mlp.up (second half), mlp.weights_out with layer_scale2 folded in -> mlp.down;
      layernorm -> dino.norm.
  * vae.* -> vae.*  decoder only, TripoSG naming (the same mapping as
    tools/hunyuan3d/convert_to_gufo.py for Hunyuan3D-2.1: the 2.0 ShapeVAE decoder has the same
    layout, 16 heads x 64, per-head q/k LayerNorm; only scale_factor and the 3072 latents differ).
  * matrices (2-D, both dims >= 64) BF16, everything else F32 (--keep-f32: all F32).

Licence: Tencent Hunyuan 3D 2.0 Community License (its territory excludes the EU, UK and
South Korea). The converted file is a derivative of the weights - do not redistribute it.
AI-assisted (Claude Code), 2026-12-21.
"""

import argparse
import math
import os
import re
import sys

def _core_tools_dir():
    """Finds tools/triposg of the gufo3d core package (convert_hf_to_gufo.py lives there).

    Order: the environment variable GUFO3D_TOOLS (the core package's tools directory), then a
    tools/triposg next to this package's tools (both packages in one tree), then a checkout of the
    core package beside this one (gufo3d or 3d-gufo-extension)."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    env = os.environ.get("GUFO3D_TOOLS")
    if env:
        candidates.append(os.path.join(env, "triposg"))
    candidates.append(os.path.join(here, "..", "triposg"))
    for name in ("gufo3d", "3d-gufo-extension"):
        candidates.append(os.path.join(here, "..", "..", "..", name, "tools", "triposg"))
    for c in candidates:
        if os.path.isfile(os.path.join(c, "convert_hf_to_gufo.py")):
            return os.path.normpath(c)
    sys.exit("convert_to_gufo.py needs tools/triposg/convert_hf_to_gufo.py of the gufo3d core package: "
             "set GUFO3D_TOOLS to the tools directory of a gufo3d checkout")


sys.path.insert(0, _core_tools_dir())
import convert_hf_to_gufo as tp  # noqa: E402  (SafetensorsIn, Plan, write_safetensors)

np = tp.np
SCALE_FACTOR = 0.9990943042622529
PCM_TIMESTEPS = 100
DINO = "conditioner.main_image_encoder.model."


def split_heads(w, heads, parts):
    """Upstream views a fused projection [parts*W, in] as [tokens, heads, parts*d]; returns the
    `parts` plain matrices whose rows h*d..(h+1)*d belong to head h (VAE c_qkv / c_kv)."""
    width = w.shape[0] // parts
    d = width // heads
    s = w.reshape(heads, parts, d, w.shape[1])
    return tuple(np.ascontiguousarray(s[:, i].reshape(width, -1)) for i in range(parts))


def cached(fn):
    box = [None]

    def get():
        if box[0] is None:
            box[0] = fn()
        return box[0]
    return get


def count_layers(names, pattern):
    rx = re.compile(pattern)
    found = {int(m.group(1)) for n in names for m in [rx.match(n)] if m}
    return max(found) + 1 if found else 0


def read_variant(source):
    """'turbo' or 'normal' from the config.yaml next to `source` (None when there is none)."""
    cfg = os.path.join(os.path.dirname(os.path.abspath(source)), "config.yaml")
    if not os.path.isfile(cfg):
        return None
    with open(cfg, "r", encoding="utf-8") as f:
        text = f.read()
    embed = re.search(r"^\s*guidance_embed:\s*true\b", text, re.M) is not None
    consistency = "ConsistencyFlowMatchEulerDiscreteScheduler" in text
    if embed != consistency:
        raise SystemExit(f"{cfg}: guidance_embed and scheduler disagree (unknown variant)")
    return "turbo" if embed else "normal"


def build_plan(src, keep_f32, vae_heads=16):
    plan = tp.Plan(keep_f32)
    names = set(src.names())
    used = set()

    def need(n):
        if n not in names:
            raise SystemExit(f"missing tensor {n}")
        used.add(n)
        return n

    def copy(dst, s, force_f32=False):
        need(s)
        plan.add(dst, src.shape(s), lambda s=s: src.read(s), force_f32)

    def linear(dst, s, bias=True, force_f32=False):
        copy(dst + ".weight", s + ".weight", force_f32)
        if bias:
            copy(dst + ".bias", s + ".bias")

    # ---- DiT (Hunyuan3DDiT, Flux-style double / single stream blocks)
    m, d = "model.", "dit."
    depth = count_layers(names, r"model\.double_blocks\.(\d+)\.")
    single = count_layers(names, r"model\.single_blocks\.(\d+)\.")
    guidance = (m + "guidance_in.in_layer.weight") in names
    for n in ("latent_in", "cond_in", "time_in.in_layer", "time_in.out_layer", "final_layer.linear"):
        linear(d + n, m + n)
    if guidance:
        linear(d + "guidance_in.in_layer", m + "guidance_in.in_layer")
        linear(d + "guidance_in.out_layer", m + "guidance_in.out_layer")
    linear(d + "final_layer.adaLN_modulation", m + "final_layer.adaLN_modulation.1")
    for i in range(depth):
        b = f"double_blocks.{i}."
        for s in ("img", "txt"):
            linear(d + b + f"{s}_mod.lin", m + b + f"{s}_mod.lin")
            linear(d + b + f"{s}_attn.qkv", m + b + f"{s}_attn.qkv")
            linear(d + b + f"{s}_attn.proj", m + b + f"{s}_attn.proj")
            copy(d + b + f"{s}_attn.norm.query_norm.weight", m + b + f"{s}_attn.norm.query_norm.scale")
            copy(d + b + f"{s}_attn.norm.key_norm.weight", m + b + f"{s}_attn.norm.key_norm.scale")
            linear(d + b + f"{s}_mlp.0", m + b + f"{s}_mlp.0")
            linear(d + b + f"{s}_mlp.2", m + b + f"{s}_mlp.2")
    for i in range(single):
        b = f"single_blocks.{i}."
        for n in ("linear1", "linear2", "modulation.lin"):
            linear(d + b + n, m + b + n)
        copy(d + b + "norm.query_norm.weight", m + b + "norm.query_norm.scale")
        copy(d + b + "norm.key_norm.weight", m + b + "norm.key_norm.scale")

    # ---- DINOv2-giant (SwiGLU FFN, layer scale folded into the output projections)
    p = DINO
    layers = count_layers(names, re.escape(p) + r"encoder\.layer\.(\d+)\.")
    cls = need(p + "embeddings.cls_token")
    plan.add("dino.cls", (src.shape(cls)[-1],), lambda: src.read(cls).reshape(-1), force_f32=True)
    pw = need(p + "embeddings.patch_embeddings.projection.weight")
    ps = src.shape(pw)
    plan.add("dino.patch.weight", (ps[0], ps[1] * ps[2] * ps[3]), lambda: src.read(pw).reshape(ps[0], -1), True)
    copy("dino.patch.bias", p + "embeddings.patch_embeddings.projection.bias")
    pos = need(p + "embeddings.position_embeddings")
    pos_shape = src.shape(pos)
    plan.add("dino.pos", (pos_shape[1], pos_shape[2]), lambda: src.read(pos)[0], force_f32=True)
    if p + "embeddings.mask_token" in names:
        used.add(p + "embeddings.mask_token")  # training only
    for i in range(layers):
        b, o = f"{p}encoder.layer.{i}.", f"dino.layers.{i}."
        att = b + "attention.attention."
        ws = [need(att + c + ".weight") for c in ("query", "key", "value")]
        bs = [need(att + c + ".bias") for c in ("query", "key", "value")]
        width = src.shape(ws[0])[0]
        plan.add(o + "attn.qkv.weight", (3 * width, src.shape(ws[0])[1]),
                 lambda ws=ws: np.concatenate([src.read(n) for n in ws], axis=0))
        plan.add(o + "attn.qkv.bias", (3 * width,), lambda bs=bs: np.concatenate([src.read(n) for n in bs], axis=0))
        ls1, ls2 = need(b + "layer_scale1.lambda1"), need(b + "layer_scale2.lambda1")
        ow, ob = need(b + "attention.output.dense.weight"), need(b + "attention.output.dense.bias")
        plan.add(o + "attn.proj.weight", src.shape(ow), lambda ow=ow, ls=ls1: src.read(ls)[:, None] * src.read(ow))
        plan.add(o + "attn.proj.bias", src.shape(ob), lambda ob=ob, ls=ls1: src.read(ls) * src.read(ob))
        for n in ("norm1", "norm2"):
            copy(o + n + ".weight", b + n + ".weight")
            copy(o + n + ".bias", b + n + ".bias")
        wi, bi = need(b + "mlp.weights_in.weight"), need(b + "mlp.weights_in.bias")
        hidden = src.shape(wi)[0] // 2
        plan.add(o + "mlp.gate.weight", (hidden, src.shape(wi)[1]), lambda wi=wi, h=hidden: src.read(wi)[:h])
        plan.add(o + "mlp.gate.bias", (hidden,), lambda bi=bi, h=hidden: src.read(bi)[:h])
        plan.add(o + "mlp.up.weight", (hidden, src.shape(wi)[1]), lambda wi=wi, h=hidden: src.read(wi)[h:])
        plan.add(o + "mlp.up.bias", (hidden,), lambda bi=bi, h=hidden: src.read(bi)[h:])
        wo, bo = need(b + "mlp.weights_out.weight"), need(b + "mlp.weights_out.bias")
        plan.add(o + "mlp.down.weight", src.shape(wo), lambda wo=wo, ls=ls2: src.read(ls)[:, None] * src.read(wo))
        plan.add(o + "mlp.down.bias", src.shape(bo), lambda bo=bo, ls=ls2: src.read(ls) * src.read(bo))
    copy("dino.norm.weight", p + "layernorm.weight")
    copy("dino.norm.bias", p + "layernorm.bias")

    # ---- VAE decoder (TripoSG naming, as for Hunyuan3D-2.1)
    v_ = "vae."
    vae_layers = count_layers(names, r"vae\.transformer\.resblocks\.(\d+)\.")
    if vae_layers:
        linear(v_ + "post_quant", v_ + "post_kl")
        for i in range(vae_layers):
            b, o = f"{v_}transformer.resblocks.{i}.", f"{v_}decoder.blocks.{i}."
            linear(o + "norm1", b + "ln_1")
            linear(o + "norm3", b + "ln_2")
            qkv = need(b + "attn.c_qkv.weight")
            f = cached(lambda n=qkv: split_heads(src.read(n), vae_heads, 3))
            width = src.shape(qkv)[0] // 3
            for j, c in enumerate("qkv"):
                plan.add(o + f"attn1.to_{c}.weight", (width, src.shape(qkv)[1]), lambda j=j, f=f: f()[j])
            linear(o + "attn1.to_out.0", b + "attn.c_proj")
            linear(o + "attn1.norm_q", b + "attn.attention.q_norm")
            linear(o + "attn1.norm_k", b + "attn.attention.k_norm")
            linear(o + "ff.net.0.proj", b + "mlp.c_fc")
            linear(o + "ff.net.2", b + "mlp.c_proj")
        g_, o = v_ + "geo_decoder.", f"{v_}decoder.blocks.{vae_layers}."
        c_ = g_ + "cross_attn_decoder."
        linear(v_ + "decoder.proj_query", g_ + "query_proj", force_f32=True)
        linear(o + "norm2", c_ + "ln_1")
        linear(o + "attn2.norm_cross", c_ + "ln_2")
        linear(o + "norm3", c_ + "ln_3")
        linear(o + "attn2.to_q", c_ + "attn.c_q", bias=False)
        kv = need(c_ + "attn.c_kv.weight")
        f = cached(lambda n=kv: split_heads(src.read(n), vae_heads, 2))
        width = src.shape(kv)[0] // 2
        for j, c in enumerate("kv"):
            plan.add(o + f"attn2.to_{c}.weight", (width, src.shape(kv)[1]), lambda j=j, f=f: f()[j])
        linear(o + "attn2.to_out.0", c_ + "attn.c_proj")
        linear(o + "attn2.norm_q", c_ + "attn.attention.q_norm")
        linear(o + "attn2.norm_k", c_ + "attn.attention.k_norm")
        linear(o + "ff.net.0.proj", c_ + "mlp.c_fc")
        linear(o + "ff.net.2", c_ + "mlp.c_proj")
        linear(v_ + "decoder.norm_out", g_ + "ln_post")
        linear(v_ + "decoder.proj_out", g_ + "output_proj", force_f32=True)

    skipped = sorted(n for n in names - used
                     if not (n.startswith("vae.encoder.") or n.startswith("vae.pre_kl.")))
    info = {"depth": depth, "single": single, "dino_layers": layers, "vae_layers": vae_layers,
            "guidance_embed": guidance}
    return plan, skipped, info


def metadata_for(variant, info, source_name, dino_heads):
    turbo = variant == "turbo"
    return {
        "format": "pt",
        "gufo.hunyuan3d_mv.format": "1",
        "gufo.hunyuan3d_mv.variant": variant,
        "gufo.hunyuan3d_mv.source": f"tencent/Hunyuan3D-2mv {source_name}",
        "gufo.hunyuan3d_mv.license": "Tencent Hunyuan 3D 2.0 Community License (territory excludes EU, UK, KR)",
        "gufo.hunyuan3d_mv.scale_factor": repr(SCALE_FACTOR),
        "gufo.hunyuan3d_mv.guidance_embed": "1" if info["guidance_embed"] else "0",
        "gufo.hunyuan3d_mv.scheduler": "consistency" if turbo else "flow",
        "gufo.hunyuan3d_mv.pcm_timesteps": str(PCM_TIMESTEPS),
        "gufo.hunyuan3d_mv.depth": str(info["depth"]),
        "gufo.hunyuan3d_mv.depth_single": str(info["single"]),
        "gufo.hunyuan3d_mv.dino_layers": str(info["dino_layers"]),
        "gufo.hunyuan3d_mv.dino_heads": str(dino_heads),
    }


def convert(source, output, variant, keep_f32=False, quiet=False, dino_heads=24):
    src = tp.SafetensorsIn(source)
    plan, skipped, info = build_plan(src, keep_f32)
    if variant == "turbo" and not info["guidance_embed"]:
        raise SystemExit("variant turbo needs the guidance_in tensors (guidance-distilled DiT)")
    if variant == "normal" and info["guidance_embed"]:
        raise SystemExit("variant normal but the DiT has guidance_in tensors")
    for n in skipped:
        print("not converted:", n, file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    source_name = os.path.basename(os.path.dirname(os.path.abspath(source)))
    if quiet:
        devnull = open(os.devnull, "w")
        old, sys.stderr = sys.stderr, devnull
        try:
            tp.write_safetensors(output, plan, metadata_for(variant, info, source_name, dino_heads))
        finally:
            sys.stderr = old
            devnull.close()
    else:
        tp.write_safetensors(output, plan, metadata_for(variant, info, source_name, dino_heads))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="model.fp16.safetensors of hunyuan3d-dit-v2-mv(-turbo)")
    ap.add_argument("output", nargs="?", help="output safetensors (omit with --dry-run)")
    ap.add_argument("--variant", choices=("normal", "turbo"), help="default: from config.yaml next to the source")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-f32", action="store_true")
    ap.add_argument("--dino-heads", type=int, default=24, help="DINOv2 attention heads (giant: 24)")
    args = ap.parse_args()
    variant = args.variant or read_variant(args.source)
    if variant is None:
        ap.error("no config.yaml next to the source: give --variant")
    if args.dry_run:
        src = tp.SafetensorsIn(args.source)
        plan, skipped, info = build_plan(src, args.keep_f32)
        for n in skipped:
            print("not converted:", n, file=sys.stderr)
        width = max(len(n) for n, _, _, _ in plan.entries)
        for name, shape, dtype, _ in plan.entries:
            print(f"{name:<{width}}  {dtype:<4}  {str(list(shape)):<24}  {math.prod(shape) * tp.DTYPE_SIZE[dtype]:>12,d}")
        params = sum(math.prod(s) for _, s, _, _ in plan.entries)
        print(f"variant {variant}, {info}, {len(plan.entries)} tensors, {params:,d} parameters, "
              f"{plan.nbytes() / 2**30:.2f} GiB output", file=sys.stderr)
        return 0
    if not args.output:
        ap.error("output path required unless --dry-run")
    info = convert(args.source, args.output, variant, args.keep_f32, dino_heads=args.dino_heads)
    print(f"wrote {args.output} (variant {variant}, {info})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
