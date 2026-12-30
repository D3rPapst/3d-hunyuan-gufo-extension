// CPU tests of the gufo3d_hunyuan probes (src/provider/hunyuan/probe.*) on small synthetic files:
// each provider claims its own layout only, the gufo3d providers do not claim these files, and
// the resolvers name what is missing. No weights.
// Written with AI assistance (Claude Code).
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

#include "src/provider/hunyuan/probe.hpp"
#include "src/provider/probe.hpp"  // gufo3d package

namespace g = gufo::models::gufo3d;
namespace h = gufo::models::gufo3d_hunyuan;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

void WriteSafetensors(const fs::path& path, const std::string& metadata_json) {
  fs::create_directories(path.parent_path());
  std::string header = "{\"__metadata__\":" + metadata_json + ",\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
  while (header.size() % 8 != 0) header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t size = header.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((size >> (8 * i)) & 0xFF));
  out << header;
  out.write("\0\0\0\0", 4);
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("gufo3d-hunyuan-probe-test-" + std::to_string(std::random_device{}()));
  fs::remove_all(root);

  const fs::path tripo = root / "triposg.safetensors";
  WriteSafetensors(tripo, "{\"format\":\"pt\",\"gufo.triposg.format\":\"1\"}");
  const fs::path hunyuan = root / "hunyuan3d-2.1-shape.safetensors";
  WriteSafetensors(hunyuan, "{\"format\":\"pt\",\"gufo.hunyuan3d.format\":\"1\"}");
  const fs::path hunyuan_mv = root / "hunyuan3d-2mv-turbo.safetensors";
  WriteSafetensors(hunyuan_mv, "{\"format\":\"pt\",\"gufo.hunyuan3d_mv.format\":\"1\",\"gufo.hunyuan3d_mv.variant\":\"turbo\"}");

  Expect(h::ProbeHunyuan3d(hunyuan.string()) && !h::ProbeHunyuan3d(tripo.string()), "hunyuan3d probe");
  Expect(g::ProbeTriposg(tripo.string()) && !g::ProbeTriposg(hunyuan.string()) && !g::ProbeTriposg(hunyuan_mv.string()),
         "the triposg provider of gufo3d does not claim the Hunyuan files");
  Expect(h::ProbeHunyuan3dMv(hunyuan_mv.string()) && !h::ProbeHunyuan3dMv(hunyuan.string()) && !h::ProbeHunyuan3d(hunyuan_mv.string()),
         "hunyuan3d_mv probe (and hunyuan3d does not claim it)");
  {
    std::string e;
    Expect(!h::ResolveHunyuan3dMv(hunyuan.string(), &e) && e.find("hunyuan3d_mv/convert_to_gufo.py") != std::string::npos,
           "hunyuan3d_mv resolver names the converter");
    e.clear();
    Expect(!h::ResolveHunyuan3d(tripo.string(), &e) && e.find("hunyuan3d/convert_to_gufo.py") != std::string::npos,
           "hunyuan3d resolver names the converter");
    e.clear();
    Expect(h::ResolveHunyuan3d(hunyuan.string(), &e) && h::ResolveHunyuan3dMv(hunyuan_mv.string(), &e), "resolvers accept: " + e);
  }

  const fs::path paint = root / "hy3dpaint";
  WriteSafetensors(paint / "hy3dpaint_unet.safetensors", "{\"format\":\"gufo.hy3dpaint\"}");
  WriteSafetensors(paint / "hy3dpaint_vae.safetensors", "{}");
  {
    std::string e;
    Expect(!h::ProbeHy3dPaint(paint.string()) && !h::ResolveHy3dPaint(paint.string(), &e) && e.find("convert.py") != std::string::npos,
           "paint: incomplete directory not claimed, resolver names the converter");
  }
  WriteSafetensors(paint / "hy3dpaint_dino.safetensors", "{}");
  Expect(h::ProbeHy3dPaint(paint.string()) && !h::ProbeHy3dPaint(hunyuan.string()) && !h::ProbeHunyuan3d(paint.string()),
         "paint probe");
  Expect(!g::ProbeTrellis2(paint.string()) && !g::ProbeHi3d(paint.string()) && !g::ProbeDirect3dV3(paint.string()),
         "the directory providers of gufo3d do not claim the paint folder");

  std::error_code ec;
  fs::remove_all(root, ec);
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "gufo3d_hunyuan probes: ok\n";
  return 0;
}
