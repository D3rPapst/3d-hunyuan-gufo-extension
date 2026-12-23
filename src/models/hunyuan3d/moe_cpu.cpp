// Hunyuan3D-2.1 shape: MoE routing and the FP32 CPU reference of the MoE feed-forward (see moe.hpp).
// AI-assisted (Claude Code), 2026-12-03; split out of the DiT 2026-12-23.
#include "src/models/hunyuan3d/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>

namespace gufo::hunyuan3d {
namespace {

struct ExpertWeights {
    std::vector<float> ff1_w, ff1_b, ff2_w, ff2_b;  // [mlp, width], [mlp], [width, mlp], [width]
};

struct MoeWeights {
    std::vector<float> gate_w;            // [experts, width]
    std::vector<ExpertWeights> experts;
};

}  // namespace

std::vector<MoeRoute> moe_route(const float* logits, int tokens, int experts, int top_k) {
    std::vector<MoeRoute> routes(static_cast<std::size_t>(experts));
    std::vector<float> p(static_cast<std::size_t>(experts));
    std::vector<int> order(static_cast<std::size_t>(experts));
    for (int t = 0; t < tokens; ++t) {
        const float* l = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(experts);
        float m = -INFINITY;
        for (int e = 0; e < experts; ++e) m = std::max(m, l[e]);
        float sum = 0.f;
        for (int e = 0; e < experts; ++e) { p[static_cast<std::size_t>(e)] = std::exp(l[e] - m); sum += p[static_cast<std::size_t>(e)]; }
        for (int e = 0; e < experts; ++e) { p[static_cast<std::size_t>(e)] /= sum; order[static_cast<std::size_t>(e)] = e; }
        // Highest probability first; on ties the lower expert index wins.
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
            return p[static_cast<std::size_t>(a)] > p[static_cast<std::size_t>(b)] ||
                   (p[static_cast<std::size_t>(a)] == p[static_cast<std::size_t>(b)] && a < b);
        });
        for (int k = 0; k < top_k; ++k) {
            MoeRoute& r = routes[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
            r.rows.push_back(t);
            r.weights.push_back(p[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])]);
        }
    }
    return routes;
}

triposg::DitFfnExtension moe_extension(const triposg::DitShape& dit, const MoeShape& moe) {
    using triposg::DitFfnExtension;
    const std::size_t W = static_cast<std::size_t>(dit.width);
    const std::size_t M = static_cast<std::size_t>(dit.mlp);
    const int width = dit.width, mlp = dit.mlp;
    DitFfnExtension x;
    x.base_prefix = "moe.shared_experts.";
    x.load = [=](int, const DitFfnExtension::Read& read) -> std::shared_ptr<void> {
        auto w = std::make_shared<MoeWeights>();
        if (!read("moe.gate.weight", static_cast<std::size_t>(moe.experts) * W, &w->gate_w)) return nullptr;
        w->experts.resize(static_cast<std::size_t>(moe.experts));
        for (int e = 0; e < moe.experts; ++e) {
            ExpertWeights& ew = w->experts[static_cast<std::size_t>(e)];
            const std::string f = "moe.experts." + std::to_string(e) + ".";
            if (!read(f + "net.0.proj.weight", M * W, &ew.ff1_w) || !read(f + "net.0.proj.bias", M, &ew.ff1_b) ||
                !read(f + "net.2.weight", W * M, &ew.ff2_w) || !read(f + "net.2.bias", W, &ew.ff2_b))
                return nullptr;
        }
        return w;
    };
    x.random = [=](int, const DitFfnExtension::Fill& fill, float scale) -> std::shared_ptr<void> {
        auto w = std::make_shared<MoeWeights>();
        fill(&w->gate_w, static_cast<std::size_t>(moe.experts) * W, scale * 4.f);
        w->experts.resize(static_cast<std::size_t>(moe.experts));
        for (auto& ew : w->experts) {
            fill(&ew.ff1_w, M * W, scale); fill(&ew.ff1_b, M, scale);
            fill(&ew.ff2_w, W * M, scale); fill(&ew.ff2_b, W, scale);
        }
        return w;
    };
    // out[N, W] (the shared expert's output) += sum over the routed experts of weight * FFN_e(x).
    x.add = [=](const void* data, const float* in, int N, float* out) {
        const MoeWeights& b = *static_cast<const MoeWeights*>(data);
        std::vector<float> logits(static_cast<std::size_t>(N) * static_cast<std::size_t>(moe.experts));
        triposg::dit_linear_cpu(in, N, b.gate_w.data(), nullptr, moe.experts, width, logits.data(), false);
        const std::vector<MoeRoute> routes = moe_route(logits.data(), N, moe.experts, moe.top_k);
        for (int e = 0; e < moe.experts; ++e) {
            const MoeRoute& r = routes[static_cast<std::size_t>(e)];
            const int n = static_cast<int>(r.rows.size());
            if (n == 0) continue;
            std::vector<float> xs(static_cast<std::size_t>(n) * W);
            for (int i = 0; i < n; ++i)
                std::copy(in + static_cast<std::size_t>(r.rows[static_cast<std::size_t>(i)]) * W,
                          in + static_cast<std::size_t>(r.rows[static_cast<std::size_t>(i)] + 1) * W,
                          xs.begin() + static_cast<std::ptrdiff_t>(i) * width);
            const ExpertWeights& ew = b.experts[static_cast<std::size_t>(e)];
            std::vector<float> h(static_cast<std::size_t>(n) * M), y(xs.size());
            triposg::dit_linear_cpu(xs.data(), n, ew.ff1_w.data(), ew.ff1_b.data(), mlp, width, h.data(), true);
            triposg::dit_linear_cpu(h.data(), n, ew.ff2_w.data(), ew.ff2_b.data(), width, mlp, y.data(), false);
            for (int i = 0; i < n; ++i) {
                float* o = out + static_cast<std::size_t>(r.rows[static_cast<std::size_t>(i)]) * W;
                const float wgt = r.weights[static_cast<std::size_t>(i)];
                for (int c = 0; c < width; ++c) o[c] += wgt * y[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(c)];
            }
        }
    };
    return x;
}

}  // namespace gufo::hunyuan3d
