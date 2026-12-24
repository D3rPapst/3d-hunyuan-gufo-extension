# Hunyuan3D-2mv shape (1-4 views to 3D)

`gufo serve object-generation --model FILE` with a file from `tools/hunyuan3d_mv/convert_to_gufo.py`
turns one to four views of the same object into an untextured, closed GLB mesh with the multi-view
shape model of Tencent Hunyuan3D-2mv (provider `hunyuan3d_mv`):

| Model id | Source | Sampling | Default steps |
| --- | --- | --- | --- |
| `hunyuan3d-2mv` | `hunyuan3d-dit-v2-mv` | flow matching, Euler on `linspace(0, 1, steps)`, CFG (default 5) | 50 |
| `hunyuan3d-2mv-turbo` | `hunyuan3d-dit-v2-mv-turbo` | consistency flow matching (100 PCM steps), guidance 5 as an input of the distilled DiT, no CFG | 5 |

The variant is stored in the converted file (`gufo.hunyuan3d_mv.variant`); one server runs one file.

Part of gufo3d_hunyuan (first shipped in the gufo3d 0.4.0 worker). gufo-studio-windows 2.2.32 offers the normal variant; the turbo variant has
run in the CPU checks and in the benchmark ([docs/benchmarks](../benchmarks/README.md): time and
memory only, the quality of its results was not assessed).

## Request

```json
{"model": "hunyuan3d-2mv-turbo", "image": "data:image/png;base64,<front>", "seed": 12345,
 "gufo": {"view_left": "data:image/png;base64,...", "view_back": "data:image/png;base64,...",
          "resolution": 384}}
```

- `image` is the view named by `gufo.image_view` (default `front`).
- Further views by name: `gufo.view_front`, `view_left`, `view_back`, `view_right`; or positional
  `gufo.view_2`, `view_3`, `view_4` = left, back, right (the reference's order front, left, back,
  right; the same field names TRELLIS.2 uses). Each side at most once, 1-4 views in all; the
  reference names "left" the front turned 90 degrees clockwise and "right" 270 degrees.
- `steps`, `guidance`, `seed`, `gufo.resolution` 256 / 384 / 512 (default 512), `gufo.max_faces`,
  print fields: as for [Hunyuan3D-2.1](hunyuan3d.md).
- Every image needs an alpha channel (cut-out), like Hunyuan3D-2.1.
- Telemetry `multiview`: `views` (the tags used, sorted), `model_calls`, `variant`, `inner_parts_removed`,
  `floaters_removed`.

## Architecture (from config.yaml and hy3dgen/shapegen of Tencent/Hunyuan3D-2)

- Per view: Hunyuan3D preprocessing (recentre with a 15 % margin, 512 px, DINO transform to 518 px;
  `src/models/hunyuan3d/preprocess`), DINOv2-giant (40 layers, width 1536, 24 heads, SwiGLU FFN 4096,
  layer scale), 1370 tokens, plus a fixed 1-D sin|cos embedding of the view index (front 0, left 1,
  back 2, right 3). Views are sorted by index and concatenated: 1370 x views image tokens.
- DiT `Hunyuan3DDiT` (Flux-like, 1.1 B): 16 double stream blocks (separate latent / image weights,
  joint attention), 32 single stream blocks (parallel attention + GELU-tanh MLP), adaLN modulation,
  QK RMSNorm, no positional encoding, 3072 latent tokens x 64.
- VAE decoder: the Hunyuan3D-2.1 decoder layout (ShapeVAE of 2.0 and 2.1 are the same code; only
  `num_latents` 3072 and `scale_factor` 0.9990943 differ), run by `src/models/triposg/vae` with
  `hunyuan3d::vae_shape()`; hierarchical grid, marching cubes (Lewiner, as the original), removal of enclosed parts
  (`triposg::remove_inner_parts`, parts at least 95 % inside the largest part; `GUFO_HY3D_INNER=0` switches it off, shared
  with Hunyuan3D-2.1), floater removal and decimation as Hunyuan3D-2.1.
- The checkpoint holds DiT, VAE and DINO (4.93 GB F16); nothing else is needed.

## Files

`tools/hunyuan3d_mv/convert_to_gufo.py` (numpy) writes one file per variant with the prefixes
`dino.*` (q|k|v fused, layer scale folded into the output projections, SwiGLU split into gate / up),
`dit.*` (checkpoint names, QK norm `scale` -> `weight`) and `vae.*` (TripoSG naming): 1517 tensors,
2.46 B parameters, 4.60 GiB (matrices BF16).

## Differences to the reference

- BF16 weights and activations on the GPU (the reference runs in float16); the latents, `t` and
  the velocity are rounded to float16 between steps like the reference.
- Head dim 64 attention runs on the fused 128 kernel with zero-padded heads once there are >= 512
  keys (`GUFO_HY3DMV_PAD_HEADS=0` uses the plain GEMM + softmax path).
- The reference's FlashVDM decoding and `octree_resolution` 380 are replaced by the Hunyuan3D-2.1
  hierarchical grid (256 / 384 / 512).

## Measured

CPU reference against the official PyTorch modules (tiny random instances, data in
`tests/models/hunyuan3d_mv/data`, written by `tools/hunyuan3d_mv/make_reference.py` through the
converter): see `gufo3d_hunyuan.mv_cpu` - both schedules bit-exact, DINOv2 SwiGLU + view
embedding and the DiT (normal and guidance-distilled) at FP32 rounding level.

GPU (gfx1151, Windows, 2026-12-22, `hunyuan3d-2mv`, three views, 512, 50 steps, through the
provider route): 186 s (encode 2.0 s, denoise 157 s, decode 20.6 s, mesh 4.6 s), 8.3 GB of GPU
memory, 560,586 faces before and 200,000 after decimation, closed. A request with `view_2` and
`view_left` together answers 400. `hunyuan3d_mv_gpu_test tiny | real FILE | generate FILE OUT
front=... left=...` runs the GPU path without the server.

## Licence

Tencent Hunyuan 3D 2.0 Community License. **Its territory excludes the European Union, the United
Kingdom and South Korea**; check that before use. Licensees with more than 1 million monthly active
users need a separate licence from Tencent (section 4). The converted file is a derivative of the
weights and is not published. The job telemetry carries the notice text (`attribution`).
