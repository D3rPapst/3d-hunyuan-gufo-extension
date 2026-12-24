// Hunyuan3D-2.1 Paint: DINOv2 giant (facebook/dinov2-giant) on HIP, the reference image encoder
// of the main UNet (hunyuanpaintpbr Dino_v2 -> last_hidden_state). 224 px input, 16 x 16 patches of
// 14 px, the 37 x 37 position table resized bicubically (torch interpolate, align_corners=False,
// A = -0.75, like transformers' interpolate_pos_encoding), 40 pre-norm layers with layer scale and
// SwiGLU MLP, final LayerNorm.
// Written with AI assistance (Claude Code), 2026-12-20.
#include <cmath>
#include <cstdlib>

#include "src/models/hy3dpaint/nets.hpp"

namespace gufo::hy3dpaint {

namespace {
constexpr int kDim = 1536, kHeads = 24, kGrid = 16, kTok = 1 + kGrid * kGrid, kSrcGrid = 37, kLayers = 40;

double cubic(double x) {
    const double A = -0.75;
    x = std::fabs(x);
    if (x <= 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
    if (x < 2) return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
    return 0;
}
// torch upsample_bicubic2d weights for one axis (align_corners=False).
void axis(int in, int out, std::vector<int>& idx, std::vector<float>& wt) {
    const float scale = float(in) / float(out);
    idx.assign(std::size_t(out) * 4, 0);
    wt.assign(std::size_t(out) * 4, 0.f);
    for (int o = 0; o < out; ++o) {
        const float src = scale * (float(o) + 0.5f) - 0.5f;
        const int f = int(std::floor(src));
        const float t = src - float(f);
        for (int k = 0; k < 4; ++k) {
            idx[o * 4 + k] = std::min(std::max(f - 1 + k, 0), in - 1);
            wt[o * 4 + k] = float(cubic(double(t) - (k - 1)));
        }
    }
}
}  // namespace

std::unique_ptr<Dino> Dino::Create(const std::filesystem::path& file, gpu::Context* c, std::string* error) {
    std::unique_ptr<Dino> d(new Dino());
    d->c_ = c;
    if (!d->w_.Load(file, {}, error)) return nullptr;
    // interpolated position table (host)
    const std::size_t n_pos = 1 + kSrcGrid * kSrcGrid;
    std::vector<float> table(n_pos * kDim);
    hipops::download_bytes(table.data(), d->w_.vec("embeddings.position_embeddings"), table.size() * 4);
    std::vector<int> idx;
    std::vector<float> wt;
    axis(kSrcGrid, kGrid, idx, wt);
    std::vector<float> pos(std::size_t(kTok) * kDim, 0.f);
    for (int ch = 0; ch < kDim; ++ch) pos[ch] = table[ch];
    for (int oy = 0; oy < kGrid; ++oy)
        for (int ox = 0; ox < kGrid; ++ox) {
            float* dst = &pos[(1 + std::size_t(oy) * kGrid + ox) * kDim];
            for (int ky = 0; ky < 4; ++ky) {
                const float wy = wt[oy * 4 + ky];
                const int sy = idx[oy * 4 + ky];
                for (int kx = 0; kx < 4; ++kx) {
                    const float w = wy * wt[ox * 4 + kx];
                    const float* src = &table[(1 + std::size_t(sy) * kSrcGrid + idx[ox * 4 + kx]) * kDim];
                    for (int ch = 0; ch < kDim; ++ch) dst[ch] += w * src[ch];
                }
            }
        }
    d->pos_.upload(pos);
    return d;
}

void Dino::encode(const std::vector<float>& pixels, float* out) {
    gpu::Context& c = *c_;
    // NCHW -> NHWC
    std::vector<float> nhwc(pixels.size());
    for (int ch = 0; ch < 3; ++ch)
        for (int i = 0; i < 224 * 224; ++i) nhwc[std::size_t(i) * 3 + ch] = pixels[std::size_t(ch) * 224 * 224 + i];
    gpu::F32 img;
    img.upload(nhwc);
    gpu::F32 x(std::size_t(kTok) * kDim);
    gpu::conv2d(c, img.data(), 1, 224, 224, 3, w_.lin("embeddings.patch_embeddings.projection"), 14, 14, 0, x.data() + kDim);
    gpu::copy(x.data(), w_.vec("embeddings.cls_token"), kDim);
    gpu::add(x.data(), pos_.data(), x.size());
    const std::size_t N = kTok;
    gpu::F32 n(N * kDim), q(N * kDim), k(N * kDim), v(N * kDim), o(N * kDim), t(N * kDim), h(N * 8192), g(N * 4096);
    const bool f32 = std::getenv("HY3DPAINT_ATTN_F32") && *std::getenv("HY3DPAINT_ATTN_F32") == '1';
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "encoder.layer." + std::to_string(l);
        hipops::layer_norm(x.data(), int(N), kDim, w_.vec(p + ".norm1.weight"), w_.vec(p + ".norm1.bias"), 1e-6f, n.data());
        hipops::linear(c, n.data(), int(N), w_.lin(p + ".attention.attention.query"), q.data());
        hipops::linear(c, n.data(), int(N), w_.lin(p + ".attention.attention.key"), k.data());
        hipops::linear(c, n.data(), int(N), w_.lin(p + ".attention.attention.value"), v.data());
        hipops::AttentionArgs a;
        a.q = q.data();
        a.k = k.data();
        a.v = v.data();
        a.out = o.data();
        a.q_stride = a.kv_stride = a.out_stride = kDim;
        a.tq = a.tk = int(N);
        a.heads = kHeads;
        a.d = 64;
        a.scale = 0.125f;
        a.half = !f32;
        a.fused64 = true;
        hipops::attention(c, a);
        hipops::linear(c, o.data(), int(N), w_.lin(p + ".attention.output.dense"), t.data());
        hipops::add_gated(x.data(), t.data(), x.size(), kDim, w_.vec(p + ".layer_scale1.lambda1"));
        hipops::layer_norm(x.data(), int(N), kDim, w_.vec(p + ".norm2.weight"), w_.vec(p + ".norm2.bias"), 1e-6f, n.data());
        hipops::linear(c, n.data(), int(N), w_.lin(p + ".mlp.weights_in"), h.data());
        gpu::swiglu(h.data(), N, 4096, g.data());
        hipops::linear(c, g.data(), int(N), w_.lin(p + ".mlp.weights_out"), t.data());
        hipops::add_gated(x.data(), t.data(), x.size(), kDim, w_.vec(p + ".layer_scale2.lambda1"));
    }
    hipops::layer_norm(x.data(), int(N), kDim, w_.vec("layernorm.weight"), w_.vec("layernorm.bias"), 1e-6f, out);
}

}  // namespace gufo::hy3dpaint
