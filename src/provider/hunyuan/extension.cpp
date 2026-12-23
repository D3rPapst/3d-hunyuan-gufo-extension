// Extension entry of gufo3d_hunyuan: registers the GPU-free probes of its object_generation
// providers, so every build (CPU included) recognises the model files and reports why a provider
// cannot run. The HIP target (provider_hip.cpp) re-registers each ID with its runner factory.
// Written with AI assistance (Claude Code).
#include <gufo/ext/experimental/object_generation.hpp>
#include <gufo/ext/registry.hpp>

#include "src/provider/hunyuan/probe.hpp"

void gufo3d_hunyuan_register(gufo::ext::Registry& registry) {
  (void)registry;
  namespace g = gufo::models::gufo3d_hunyuan;
  using gufo::ext::experimental::RegisterObjectGenerationProvider;
  RegisterObjectGenerationProvider({.id = "hunyuan3d", .probe = &g::ProbeHunyuan3d, .resolve = &g::ResolveHunyuan3d, .create = nullptr});
  RegisterObjectGenerationProvider(
      {.id = "hunyuan3d_mv", .probe = &g::ProbeHunyuan3dMv, .resolve = &g::ResolveHunyuan3dMv, .create = nullptr});
  RegisterObjectGenerationProvider(
      {.id = "hy3dpaint", .probe = &g::ProbeHy3dPaint, .resolve = &g::ResolveHy3dPaint, .create = nullptr});
}
