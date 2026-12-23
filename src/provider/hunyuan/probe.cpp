// GPU-free probes of the gufo3d_hunyuan models (see probe.hpp).
// Written with AI assistance (Claude Code).
#include "src/provider/hunyuan/probe.hpp"

#include <filesystem>
#include <system_error>

#include "src/provider/probe.hpp"  // gufo3d package: SafetensorsMetadata

namespace gufo::models::gufo3d_hunyuan {
namespace {

namespace fs = std::filesystem;

bool IsFile(const fs::path& path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec);
}

bool IsDirectory(const fs::path& path) {
  std::error_code ec;
  return fs::is_directory(path, ec);
}

fs::path PathOf(std::string_view root) { return fs::path(std::u8string(root.begin(), root.end())); }

std::string Utf8(const fs::path& path) {
  const std::u8string text = path.u8string();
  return std::string(text.begin(), text.end());
}

std::string MetadataOf(const fs::path& path, std::string_view key) { return gufo3d::SafetensorsMetadata(Utf8(path), key); }

bool SetError(std::string* error, std::string message) {
  if (error) *error = std::move(message);
  return false;
}

// One converted file whose header carries `key`.
bool ProbeConvertedFile(std::string_view model_root, std::string_view key) {
  const fs::path path = PathOf(model_root);
  return path.extension() == ".safetensors" && IsFile(path) && !MetadataOf(path, key).empty();
}

bool ResolveConvertedFile(std::string_view model_root, std::string_view key, const char* model, const char* converter,
                          std::string* error) {
  const fs::path path = PathOf(model_root);
  if (!IsFile(path)) return SetError(error, std::string(model) + ": no such file " + path.string());
  if (MetadataOf(path, key).empty())
    return SetError(error, std::string(model) + ": " + path.string() + " has no " + std::string(key) +
                               " metadata; convert it with " + converter);
  return true;
}

}  // namespace

bool ProbeHunyuan3d(std::string_view model_root) { return ProbeConvertedFile(model_root, "gufo.hunyuan3d.format"); }

bool ResolveHunyuan3d(std::string_view model_root, std::string* error) {
  return ResolveConvertedFile(model_root, "gufo.hunyuan3d.format", "Hunyuan3D-2.1", "tools/hunyuan3d/convert_to_gufo.py",
                              error);
}

bool ProbeHunyuan3dMv(std::string_view model_root) { return ProbeConvertedFile(model_root, "gufo.hunyuan3d_mv.format"); }

bool ResolveHunyuan3dMv(std::string_view model_root, std::string* error) {
  return ResolveConvertedFile(model_root, "gufo.hunyuan3d_mv.format", "Hunyuan3D-2mv",
                              "tools/hunyuan3d_mv/convert_to_gufo.py", error);
}

bool ProbeHy3dPaint(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  return IsDirectory(dir) && IsFile(dir / "hy3dpaint_vae.safetensors") && IsFile(dir / "hy3dpaint_dino.safetensors") &&
         MetadataOf(dir / "hy3dpaint_unet.safetensors", "format") == "gufo.hy3dpaint";
}

bool ResolveHy3dPaint(std::string_view model_root, std::string* error) {
  if (ProbeHy3dPaint(model_root)) return true;
  return SetError(error, "Hunyuan3D Paint: " + PathOf(model_root).string() +
                             " needs hy3dpaint_unet / _vae / _dino (+ _esrgan) .safetensors from tools/hy3dpaint/convert.py");
}

}  // namespace gufo::models::gufo3d_hunyuan
