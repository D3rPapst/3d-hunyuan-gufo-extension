// Hunyuan3D-2.1 shape: the MoE feed-forward on the BF16 HIP runtime of the gufo3d package (see
// moe.hpp). Same operations in the same order as when it lived inside the DiT.
// AI-assisted (Claude Code), 2026-12-03; split out of the DiT 2026-12-23.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/models/gufo3d/qi/hip/bf16.hpp"
#include "src/models/gufo3d/qi/hip/runtime.hpp"
#include "src/models/hunyuan3d/moe.hpp"

namespace gufo::hunyuan3d {
namespace {

using models::gufo3d_qi::hip::Activation;
using models::gufo3d_qi::hip::Matrix;
using models::gufo3d_qi::hip::Runtime;

// out[rows[i], :] += weights[i] * y[i, :]  (BF16 in/out, FP32 maths). `table` holds the row
// indices (as floats, exact below 2^24) followed by the weights. Each row appears at most once
// per launch (one expert serves a token once), so there are no write races.
__global__ void WeightedScatterAddKernel(const hip_bfloat16* y, hip_bfloat16* out, const float* table, int count,
                                         int cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(count) * static_cast<std::size_t>(cols)) return;
    const int r = static_cast<int>(i / static_cast<std::size_t>(cols));
    const int c = static_cast<int>(i % static_cast<std::size_t>(cols));
    const std::size_t dst = static_cast<std::size_t>(table[r]) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
    out[dst] = models::gufo3d_qi::hip::Bf16(float(out[dst]) + table[count + r] * float(y[i]));
}

Matrix moe_ffn(Runtime& rt, const Matrix& x, const MoeShape& s, const std::string& p) {
    auto ffn = [&](const Matrix& in, const std::string& f) {
        return rt.Linear(rt.Activate(rt.Linear(in, f + "net.0.proj"), Activation::kGelu), f + "net.2");
    };
    Matrix out = ffn(x, p + "moe.shared_experts.");
    const std::vector<float> logits = rt.Download(rt.Linear(x, p + "moe.gate"));
    const std::vector<MoeRoute> routes = moe_route(logits.data(), x.rows, s.experts, s.top_k);
    for (int e = 0; e < s.experts; ++e) {
        const MoeRoute& r = routes[static_cast<std::size_t>(e)];
        const int n = static_cast<int>(r.rows.size());
        if (n == 0) continue;
        std::vector<std::uint32_t> ids(r.rows.begin(), r.rows.end());
        Matrix y = ffn(rt.Embed(x, ids), p + "moe.experts." + std::to_string(e) + ".");
        std::vector<float> table(static_cast<std::size_t>(2 * n));
        for (int i = 0; i < n; ++i) {
            table[static_cast<std::size_t>(i)] = static_cast<float>(r.rows[static_cast<std::size_t>(i)]);
            table[static_cast<std::size_t>(n + i)] = r.weights[static_cast<std::size_t>(i)];
        }
        Matrix dev = rt.UploadFloat(table, 1, 2 * n);
        const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(out.cols);
        WeightedScatterAddKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, rt.stream()>>>(
            reinterpret_cast<const hip_bfloat16*>(y.data), reinterpret_cast<hip_bfloat16*>(out.data),
            reinterpret_cast<const float*>(dev.data), n, out.cols);
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) throw std::runtime_error(std::string("moe scatter: ") + hipGetErrorString(status));
    }
    return out;
}

}  // namespace

triposg::DitFfnHip moe_extension_hip(const MoeShape& moe) {
    triposg::DitFfnHip x;
    x.marker = "moe.gate.weight";
    x.run = [moe](Runtime& rt, const Matrix& normed, const std::string& block, Matrix* out) {
        *out = moe_ffn(rt, normed, moe, block);
    };
    return x;
}

}  // namespace gufo::hunyuan3d
