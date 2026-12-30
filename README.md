# gufo3d_hunyuan

> **Not for the European Union, the United Kingdom and South Korea.** The model code in this
> package is derived from Tencent's Hunyuan3D sources and is licensed under the **Tencent Hunyuan
> 3D 2.1 Community License Agreement** and the **Tencent Hunyuan 3D 2.0 Community License
> Agreement**, not under MIT. Both agreements say that they do "not apply in the European Union,
> United Kingdom and South Korea"; their territory is the rest of the world, and outside it they
> grant no right to use, reproduce, modify, distribute or display the code, the weights or their
> output (section 5(c)). Read [LICENSE](LICENSE) before you use or pass on anything from here.

The Hunyuan3D ports for [gufo3d](https://github.com/D3rPapst/3d-gufo-extension), the image-to-3D
extension of [Gufo](https://github.com/gufo-org/gufo): native C++/HIP ports of the Hunyuan3D-2.1
shape model, Hunyuan3D-2mv (multi-view shape) and Hunyuan3D-2.1 Paint. No Python and no PyTorch at
run time.

> Written with AI assistance (Claude Code). The code comes from the
> [gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows) fork. Until gufo3d 0.3.0
> the shape port was part of the gufo3d package; it was split off because of its licence.

**Status: development, version 0.4.0 (December 2026).** The models are providers of Gufo's
experimental `object_generation` capability (`gufo serve object-generation`,
`POST /v1/3d/generations`).

| Item | Value |
| --- | --- |
| Name | `gufo3d_hunyuan`: providers `hunyuan3d`, `hunyuan3d_mv`, `hy3dpaint` (capability `object_generation`, experimental) |
| Needs | the `gufo3d` package 0.4.0 at revision `780c5295d967cf634598a213784b3bbeb20f3421` (`"depends": ["gufo3d"]`), compiled into the same Gufo; gufo3d has its own licence, including a Hi3D part (see [Build](#build)) |
| Extension API | `>= 0.3.82` |
| Platforms | windows (AMD Strix Halo, `gfx1151`); Linux untested, not claimed |
| Weights | converted safetensors, not bundled, not published (see [Models](#models)) |
| License | `LicenseRef-Tencent-Hunyuan-3D-2.1-Community AND LicenseRef-Tencent-Hunyuan-3D-2.0-Community AND MIT AND Apache-2.0 AND BSD-3-Clause`, see [LICENSE](LICENSE); **not valid in the EU, UK and South Korea** |

## Build

This package cannot be installed on its own. It uses the TripoSG classes, the BF16 HIP runtime, the
GLB reader, xatlas and the object runner of `gufo3d` through that package's `gufo::gufo3d_*`
exports, so both have to be compiled into Gufo together.

**The gufo3d revision this package needs** is
[`780c5295d967cf634598a213784b3bbeb20f3421`](https://github.com/D3rPapst/3d-gufo-extension/commit/780c5295d967cf634598a213784b3bbeb20f3421)
(gufo3d 0.4.0, tag `v0.4.0-core-r2`). The package is built and tested against exactly that tree. Its
headers and `gufo::gufo3d_*` targets are not a stable interface: another gufo3d revision may not
compile with this package, so check out that commit.

```powershell
git -C D:/path/to/3d-gufo-extension checkout 780c5295d967cf634598a213784b3bbeb20f3421
cmake --preset windows-release -DBUILD_TESTING=ON "-DGUFO_EXTENSIONS=gufo3d;gufo3d_hunyuan" "-DGUFO_EXTENSION_DIRS=D:/path/to/3d-gufo-extension;D:/path/to/gufo3d-hunyuan"
cmake --build build/windows-release --target gufo gufo3d_hunyuan_shape_cpu_test gufo3d_hunyuan_shape_preprocess_test gufo3d_hunyuan_mv_cpu_test gufo3d_hunyuan_paint_fill_test gufo3d_hunyuan_probe_test
ctest --test-dir build/windows-release -L gufo3d_hunyuan --output-on-failure
```

**What of gufo3d's licence concerns you.** gufo3d is MIT apart from the parts its `LICENSE`
lists. This package includes and links only MIT code of gufo3d (TripoSG classes, BF16 HIP runtime,
general HIP building blocks, GLB reader, PNG writer, object runner), xatlas (MIT) and the Lewiner
marching cubes (BSD-3-Clause). It does not include or call gufo3d's Hi3D port (`src/models/hi3d`,
Hi3D Open License Agreement 1.0), so using the three Hunyuan3D providers does not run Hi3D code.
But gufo3d has no switch to leave its `hi3d` provider out: a gufo built from both packages
contains it. If you pass such a build on, gufo3d's licence applies to it, including the Hi3D
conditions described in gufo3d's README (distribution terms, "Powered by Hi3D 1.0" for commercial
products that integrate it, the scale threshold).

`gufo extension install` builds an extension as a loadable module, and Gufo's modules can depend
only on extensions inside Gufo's own tree (none at all on Windows). So `gufo extension install`
refuses this package; use the build above.

## Serve

```powershell
gufo serve object-generation --model <models>\hunyuan3d-2.1-shape.safetensors
gufo serve object-generation --model <models>\hunyuan3d-2mv-turbo.safetensors --max-request-bytes 134217728
gufo serve object-generation --model <models>\hy3dpaint --max-request-bytes 134217728
```

The job API and the common fields (`image`, `seed`, `steps`, `response_format`,
`gufo.max_faces`, the print step) are those of gufo3d; see its README. Fields of these models:

| Field | Models | Meaning |
| --- | --- | --- |
| `steps` | hunyuan3d-2.1, hunyuan3d-2mv | sampler steps (default 50) |
| `guidance` | hunyuan3d-2.1, hunyuan3d-2mv, hunyuan3d-2.1-paint | CFG scale (shape default 5, 0..30); hunyuan3d-2mv-turbo: the guidance input of the distilled DiT (default 5, no CFG) |
| `gufo.resolution` | hunyuan3d-2.1, hunyuan3d-2mv | decoding grid 256 / 384 / 512 (default) |
| `gufo.image_view` | hunyuan3d-2mv | which view `image` shows: `front` (default), `left`, `back`, `right` |
| `gufo.view_front` / `view_left` / `view_back` / `view_right` | hunyuan3d-2mv | a further view from that side (1..4 views in all, each side once) |
| `gufo.view_2` .. `gufo.view_4` | hunyuan3d-2mv | positional form: left, back, right |
| `gufo.mesh` | hunyuan3d-2.1-paint, required | the mesh to paint, base64 GLB or data URL (positions and triangles are kept) |
| `gufo.view_2` .. `gufo.view_4` | hunyuan3d-2.1-paint | further reference images |
| `gufo.views`, `gufo.resolution` | hunyuan3d-2.1-paint | views of the multiview diffusion (6 default .. 9, an upper limit) and their size (512 default or 768) |
| `gufo.super_resolution`, `gufo.pbr`, `gufo.all_references` | hunyuan3d-2.1-paint | RealESRGAN x4 on the views (default on), metallic / roughness (default on), all reference images in the reference attention (default on) |

`GET /v1/models` lists the fields each model accepts. The job's `gufo.telemetry` carries the
attribution text the licence asks for.

## Models

| Model ID | What it does | Original | Licence | Converted weights |
| --- | --- | --- | --- | --- |
| `hunyuan3d-2.1` | image → closed coarse shape | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |
| `hunyuan3d-2mv`, `hunyuan3d-2mv-turbo` | 1-4 tagged views (front / left / back / right) → closed shape | [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) | Tencent Hunyuan 3D 2.0 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |
| `hunyuan3d-2.1-paint` | mesh (GLB) + 1-4 reference images → the same mesh with baseColor and metallicRoughness textures | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (`hunyuan3d-paintpbr-v2-1`) | Tencent Hunyuan 3D 2.1 Community License (**not valid in the EU, UK and South Korea**) | convert yourself, not published |

Converters use the Python standard library and numpy; nothing from a model folder is executed.
Check the licence territory first. The two shape converters reuse `tools/triposg/convert_hf_to_gufo.py`
of the gufo3d core package: they find it in a gufo3d checkout beside this one, otherwise set
`GUFO3D_TOOLS` to the `tools` directory of that checkout.

```powershell
python -I tools\hunyuan3d\convert_to_gufo.py <Hunyuan3D-2.1>\hunyuan3d-dit-v2-1\model.fp16.ckpt <models>\hunyuan3d-2.1-shape.safetensors
# normal or turbo; the variant comes from the config.yaml beside the file
python -I tools\hunyuan3d_mv\convert_to_gufo.py <Hunyuan3D-2mv>\hunyuan3d-dit-v2-mv\model.fp16.safetensors <models>\hunyuan3d-2mv.safetensors
python -I tools\hunyuan3d_mv\convert_to_gufo.py <Hunyuan3D-2mv>\hunyuan3d-dit-v2-mv-turbo\model.fp16.safetensors <models>\hunyuan3d-2mv-turbo.safetensors
# paint: see docs/models/hunyuan3d-paint.md
python -I tools\hy3dpaint\convert.py --help
```

Per-model notes: [hunyuan3d](docs/models/hunyuan3d.md),
[hunyuan3d-2mv](docs/models/hunyuan3d-2mv.md), [hunyuan3d-paint](docs/models/hunyuan3d-paint.md).

## Measurements

Benchmarks of this tree (2026-12-24, gfx1151, Windows), per test object:
[docs/benchmarks/README.md](docs/benchmarks/README.md). In short, mean wall time of one request:
Hunyuan3D-2.1 shape 171.3 s, Hunyuan3D-2mv with four views 260.9 s, its turbo variant 69.2 s,
Hunyuan3D-2.1 Paint 156.3 s. The turbo variant is measured there for time and memory only; the
quality of its results was not assessed.

After the split the same requests were sent to the worker from before the split and to one built
from this tree: the Hunyuan3D-2.1 shape gave a bit-identical file; the paint results differ
slightly between two starts of the same worker already (PSNR 50 to 51 dB), before and after alike.

Earlier figures, from builds in which these ports were still part of the gufo3d package:
Hunyuan3D-2.1 shape at 512, seed 42: 623,688 faces in the test program of that time, 166 to 169 s; Hunyuan3D-2mv
with three views: 186 s and 8.3 GB of GPU memory; Paint: 185 to 222 s, 16.6 to 17.2 GB. Texels no
view sees are filled from the neighbouring mesh surface (CPU test `gufo3d_hunyuan.paint_fill`).

## Release notes

**0.4.0.** First release as a package of its own. Needs gufo3d 0.4.0 at revision
`780c5295d967cf634598a213784b3bbeb20f3421` (tag `v0.4.0-core-r2`). Changes since this package was first submitted (still 0.4.0,
since no 0.4.0 has been listed):

- gufo3d's UniRig provider left gufo3d. The paint pipeline and its GPU test now read GLB meshes
  with gufo3d's GLB scene reader (`src/core/mesh/glb_scene.hpp`, target `gufo::gufo3d_mesh_print`)
  instead of `src/models/unirig/glb_rig.hpp` and `gufo::gufo3d_unirig_cpu`. Because of this
  change the package no longer builds against the older gufo3d revision `83718ba5`.
- Fixed: the image preprocessing of `hunyuan3d` and `hunyuan3d_mv` wrote past an empty buffer when
  the visible area of the request image was so thin that its scaled size had zero rows (for
  example two full rows of a 1000 x 1000 image). Such an image is now rejected with
  "input image is too thin", in both directions, as the reference does (`cv2.resize` does not take
  an empty target size). The resize functions return nothing for an empty source or target size.
- New limit: the longer side of a request image may be at most 16384 pixels for these two models.
  The preprocessing builds a square of that side, which was unbounded before.
- New CPU test `gufo3d_hunyuan.shape_preprocess`: thin shapes in both directions, one visible
  pixel, empty and full alpha planes, long images.
- All four models were measured again on the code of this release (see
  [docs/benchmarks](docs/benchmarks/README.md)).

## Layout

| Path | Content |
| --- | --- |
| `src/models/hunyuan3d` | Hunyuan3D-2.1 shape: preprocessing, sampler, mixture-of-experts feed-forward, hierarchical decoding, floater removal (on the TripoSG classes of gufo3d) |
| `src/models/hunyuan3d_mv` | Hunyuan3D-2mv: DINOv2-giant view encoder, Flux-like DiT, schedulers |
| `src/models/hy3dpaint` | Hunyuan3D-2.1 Paint: multiview diffusion, VAE, DINOv2 giant, RealESRGAN, MeshRender port, baking |
| `src/provider/hunyuan` | provider registration and probes |
| `tests/` | CPU tests (`ctest -L gufo3d_hunyuan`), PyTorch dump comparisons and GPU checks (built on request) |
| `tools/` | weight converters and reference scripts |
| `licenses/` | licence texts and Tencent's notice files |

## Licence

See [LICENSE](LICENSE) for the licence of each directory and [NOTICE](NOTICE) for the notices.

- `src/models/hunyuan3d`, `src/models/hy3dpaint` and their tools and tests: **Tencent Hunyuan 3D 2.1
  Community License Agreement** (`licenses/hunyuan3d-2.1.txt`, notice file
  `licenses/hunyuan3d-2.1-notice.txt`).
- `src/models/hunyuan3d_mv` and its tools and tests: **Tencent Hunyuan 3D 2.0 Community License
  Agreement** (`licenses/hunyuan3d-2.0.txt`, notice file `licenses/hunyuan3d-2.0-notice.txt`).
- Both agreements **do not apply in the European Union, the United Kingdom and South Korea**.
  They allow distribution only inside their territory, and their rules of use (sections 5(a) and
  5(b), Acceptable Use Policy) bind everyone who uses the code or converted weights and must be
  passed on.
- Inside the paint port: the ported OpenCV functions (Apache-2.0, `licenses/opencv.txt`), the
  RealESRGAN network (BSD-3-Clause, `licenses/realesrgan.txt`; BasicSR, Apache-2.0,
  `licenses/basicsr.txt`) and DINOv2 (Apache-2.0, `licenses/dinov2.txt`).
- The provider glue, build files and documentation written for this package are MIT.

Model weights are not included; the Hunyuan3D weights are under the same Tencent agreements.
