// GPU-free probes of the gufo3d_hunyuan models for the object_generation providers. Each reads only
// safetensors headers and file names (through the gufo3d package's header reader):
//
//   hunyuan3d     one file, metadata gufo.hunyuan3d.format     (tools/hunyuan3d/convert_to_gufo.py)
//   hunyuan3d_mv  one file, metadata gufo.hunyuan3d_mv.format  (tools/hunyuan3d_mv/convert_to_gufo.py)
//   hy3dpaint     a directory with hy3dpaint_unet.safetensors (metadata format gufo.hy3dpaint),
//                 hy3dpaint_vae / hy3dpaint_dino (+ hy3dpaint_esrgan) .safetensors (tools/hy3dpaint/convert.py)
// Written with AI assistance (Claude Code).
#ifndef GUFO3D_HUNYUAN_PROVIDER_PROBE_HPP_
#define GUFO3D_HUNYUAN_PROVIDER_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::gufo3d_hunyuan {

[[nodiscard]] bool ProbeHunyuan3d(std::string_view model_root);
[[nodiscard]] bool ResolveHunyuan3d(std::string_view model_root, std::string* error);
/// Hunyuan3D-2mv, normal or turbo.
[[nodiscard]] bool ProbeHunyuan3dMv(std::string_view model_root);
[[nodiscard]] bool ResolveHunyuan3dMv(std::string_view model_root, std::string* error);
/// Hunyuan3D-2.1 Paint.
[[nodiscard]] bool ProbeHy3dPaint(std::string_view model_root);
[[nodiscard]] bool ResolveHy3dPaint(std::string_view model_root, std::string* error);

}  // namespace gufo::models::gufo3d_hunyuan

#endif  // GUFO3D_HUNYUAN_PROVIDER_PROBE_HPP_
