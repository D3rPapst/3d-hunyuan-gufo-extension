// Hunyuan3D-2.1 shape: the mixture-of-experts feed-forward of the last DiT blocks (MoEBlock /
// MoEGate of hy3dshape; Tencent Hunyuan 3D 2.1 Community License). The last `layers` blocks
// replace the FFN by softmax gating over `experts` FFNs, the `top_k` best weighted by their (not
// renormalised) probability, plus an always-on shared expert.
//
// The rest of the DiT is the TripoSG class of the gufo3d package (same layout); this file plugs
// the MoE in through its feed-forward extension (triposg::DitFfnExtension on the CPU,
// triposg::DitFfnHip on the GPU).
// AI-assisted (Claude Code), 2026-12-03; split out of the DiT 2026-12-23.
#pragma once

#include <vector>

#include "src/models/triposg/dit.hpp"

namespace gufo::hunyuan3d {

struct MoeShape {
    int layers = 6;   // blocks 15..20 of 21
    int experts = 8;
    int top_k = 2;
};

// MoE routing of one block: per expert the token rows it serves and their gate weights
// (softmax over the expert logits, top-k, not renormalised - MoEGate of Hunyuan3D-2.1).
struct MoeRoute {
    std::vector<int> rows;
    std::vector<float> weights;
};
std::vector<MoeRoute> moe_route(const float* logits, int tokens, int experts, int top_k);

// CPU reference: gate "moe.gate", shared expert "moe.shared_experts." (the block's base FFN),
// experts "moe.experts.<e>.". `dit` gives width and mlp.
triposg::DitFfnExtension moe_extension(const triposg::DitShape& dit, const MoeShape& moe = {});

#if GUFO_TRIPOSG_HIP
// GPU: shared expert on every row plus the routed experts on the rows they serve; gate logits from
// the BF16 GEMM, routing on the host.
triposg::DitFfnHip moe_extension_hip(const MoeShape& moe = {});
#endif

}  // namespace gufo::hunyuan3d
