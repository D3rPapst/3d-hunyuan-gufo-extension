# Hunyuan3D-2.1 Paint (texturing an existing mesh)

Written with AI assistance (Claude Code), 2026-12-20.

Native C++/HIP port of the paint half of [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
(`hy3dpaint`, weights `tencent/Hunyuan3D-2.1` `hunyuan3d-paintpbr-v2-1`, `facebook/dinov2-giant`,
`RealESRGAN_x4plus`). A GLB and 1..4 reference images go in; the same triangles with xatlas UVs, a
2048 baseColor texture and a metallicRoughness texture come out. The remesh step of the original is
left out: positions are copied bit for bit and the triangle order stays, UV seams duplicate vertices.

## Request

Provider `hy3dpaint` (object_generation), model directory from `tools/hy3dpaint/convert.py`
(`hy3dpaint_unet`, `_vae`, `_dino`, `_esrgan` .safetensors, ~6 GB on the GPU):

    gufo serve object-generation --model <models>\tencent\Hunyuan3D-2.1-paint\gufo --max-request-bytes 134217728

- local fork route: `POST /v1/3d/paint {"model":"hunyuan3d-2.1-paint","mesh":"data:model/gltf-binary;base64,...",
  "images":["data:image/png;base64,...", ...],"seed":42}`, then `GET /v1/3d/paint/{id}` and `/content` (GLB)
- or `POST /v1/3d/generations` with `image` and `gufo.mesh` (+ `gufo.view_2..4`)
- `gufo.views` 6 (default) .. 9, `gufo.resolution` 512 (default) / 768, `steps` (15), `guidance` (3.0),
  `gufo.super_resolution` (true), `gufo.pbr` (true), `gufo.all_references` (true; false = only the first
  image goes into the reference attention, as in the original pipeline).
- defaults follow the original `demo.py` (`max_num_view=6`, `resolution=512`); the original gradio app
  uses 8 views at 768. With 6 views the greedy view selection is skipped (only front, sides, back, top,
  bottom); `gufo.views` 8 adds the +-20 degree views that see armpits and hem undersides.
- `gufo.views` is an upper limit ("up to"), not a count: beyond the six fixed views the greedy
  selection of the reference adds a candidate view only while it shows more than 1 % new surface.
  `paint.view_count` in the telemetry is the number actually rendered; on the test mesh a request
  with `gufo.views` 8 rendered 6 views (GPU, 2026-12-22).
- telemetry: the top-level `views` counts the input images; `paint.view_count` / `paint.views` are the
  rendered views of the multiview diffusion, `paint.unseen_texels` the triangle texels no view covered.
- texels no view covers are filled from the surrounding surface in 3D (`Renderer::inpaint_mesh`): seam-welded
  vertex colours from the covered texels, propagated over the mesh and interpolated into the triangles;
  only the chart gutter goes to cv2.inpaint (NS). The original fills them with cv2.inpaint in UV space,
  which pulls colours of unrelated neighbouring charts in (grey patches, light specks). `PaintOptions::mesh_fill
  = false` restores the original.

## Stages and checks

See `work\hy3d-paint-port\PLAN.md` for the stage table, the parity numbers against
the original (`tools/hy3dpaint/ref/run_ref.py`, `gufo3d_hunyuan_paint_gpu_test parity`) and timings.
