// object_generation providers of gufo3d_hunyuan with their runner factories (HIP target). The
// extension entry (extension.cpp) registers the same IDs with the probes alone. The request checks,
// the result encoding and the print step are the object runner of the gufo3d package.
// Written with AI assistance (Claude Code).
#include <filesystem>
#include <memory>
#include <string>

#include <gufo/ext/experimental/object_generation.hpp>
#include <gufo/ext/generated/gufo3d_hunyuan_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/hunyuan3d/runner.hpp"
#include "src/models/hunyuan3d_mv/runner.hpp"
#include "src/models/hy3dpaint/runner.hpp"
#include "src/provider/hunyuan/probe.hpp"
#include "src/provider/object_runner.hpp"  // gufo3d package

namespace {

namespace g = gufo::models::gufo3d;
namespace h = gufo::models::gufo3d_hunyuan;
namespace experimental = gufo::ext::experimental;
namespace constants = gufo::ext::generated::extension_gufo3d_hunyuan;

using Runner = std::unique_ptr<experimental::ObjectGenerationRunner>;

std::filesystem::path PathOf(const std::string& root) {
  return std::filesystem::path(std::u8string(root.begin(), root.end()));
}

Runner CreateHunyuan3d(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHunyuan3d,
                               gufo::hunyuan3d::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateHunyuan3dMv(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHunyuan3dMv,
                               gufo::hunyuan3d_mv::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateHy3dPaint(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHy3dPaint, gufo::hy3dpaint::CreateObjektRunner(PathOf(options.model_root), error));
}

}  // namespace

void gufo3d_hunyuan_shape_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hunyuan3d);
  experimental::RegisterObjectGenerationProvider(
      {.id = "hunyuan3d", .probe = &h::ProbeHunyuan3d, .resolve = &h::ResolveHunyuan3d, .create = &CreateHunyuan3d});
}

void gufo3d_hunyuan_mv_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hunyuan3d_mv);
  experimental::RegisterObjectGenerationProvider({.id = "hunyuan3d_mv",
                                                  .probe = &h::ProbeHunyuan3dMv,
                                                  .resolve = &h::ResolveHunyuan3dMv,
                                                  .create = &CreateHunyuan3dMv});
}

void gufo3d_hunyuan_paint_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hy3dpaint);
  experimental::RegisterObjectGenerationProvider(
      {.id = "hy3dpaint", .probe = &h::ProbeHy3dPaint, .resolve = &h::ResolveHy3dPaint, .create = &CreateHy3dPaint});
}
