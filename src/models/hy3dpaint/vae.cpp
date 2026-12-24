// Hunyuan3D-2.1 Paint: SD 2.x AutoencoderKL on HIP (see nets.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include <cmath>
#include <cstdlib>

#include "src/models/hy3dpaint/nets.hpp"

namespace gufo::hy3dpaint {

namespace {
bool attn_f32() {
    const char* e = std::getenv("HY3DPAINT_ATTN_F32");
    return e && *e == '1';
}
}  // namespace

std::unique_ptr<Vae> Vae::Create(const std::filesystem::path& file, gpu::Context* c, std::string* error) {
    std::unique_ptr<Vae> v(new Vae());
    v->c_ = c;
    if (!v->w_.Load(file, {}, error)) return nullptr;
    return v;
}

void Vae::resnet(gpu::F32& x, int B, int H, int W, int& C, const std::string& n) {
    const std::size_t HW = std::size_t(H) * W;
    const gpu::Linear& c1 = w_.lin(n + ".conv1");
    const int Co = c1.out;
    gpu::F32 t(B * HW * C);
    gpu::group_norm(x.data(), B, int(HW), C, 32, w_.vec(n + ".norm1.weight"), w_.vec(n + ".norm1.bias"), 1e-6f, true, t.data());
    gpu::F32 h(B * HW * Co);
    gpu::conv2d(*c_, t.data(), B, H, W, C, c1, 3, 1, 1, h.data());
    gpu::F32 t2(B * HW * Co);
    gpu::group_norm(h.data(), B, int(HW), Co, 32, w_.vec(n + ".norm2.weight"), w_.vec(n + ".norm2.bias"), 1e-6f, true, t2.data());
    if (w_.has(n + ".conv_shortcut")) {
        gpu::conv2d(*c_, x.data(), B, H, W, C, w_.lin(n + ".conv_shortcut"), 1, 1, 0, h.data());
        gpu::conv2d(*c_, t2.data(), B, H, W, Co, w_.lin(n + ".conv2"), 3, 1, 1, h.data(), false, true);
    } else {
        gpu::conv2d(*c_, t2.data(), B, H, W, Co, w_.lin(n + ".conv2"), 3, 1, 1, h.data());
        gpu::add(h.data(), x.data(), h.size());
    }
    x = std::move(h);
    C = Co;
}

void Vae::attention(gpu::F32& x, int B, int HW, int C, const std::string& n) {
    const std::size_t N = std::size_t(B) * HW;
    gpu::F32 t(N * C), q(N * C), k(N * C), v(N * C), o(N * C);
    gpu::group_norm(x.data(), B, HW, C, 32, w_.vec(n + ".group_norm.weight"), w_.vec(n + ".group_norm.bias"), 1e-6f, false,
                    t.data());
    hipops::linear(*c_, t.data(), int(N), w_.lin(n + ".query"), q.data());
    hipops::linear(*c_, t.data(), int(N), w_.lin(n + ".key"), k.data());
    hipops::linear(*c_, t.data(), int(N), w_.lin(n + ".value"), v.data());
    for (int b = 0; b < B; ++b) {
        hipops::AttentionArgs a;
        const std::size_t off = std::size_t(b) * HW * C;
        a.q = q.data() + off;
        a.k = k.data() + off;
        a.v = v.data() + off;
        a.out = o.data() + off;
        a.q_stride = a.kv_stride = a.out_stride = C;
        a.tq = a.tk = HW;
        a.heads = 1;
        a.d = C;
        a.scale = 1.f / std::sqrt(float(C));
        a.half = !attn_f32();
        hipops::attention(*c_, a);
    }
    hipops::linear(*c_, o.data(), int(N), w_.lin(n + ".proj_attn"), x.data(), true);   // + residual
}

void Vae::encode_moments(const float* xin, int B, int H, int W, float* moments) {
    int C = 3;
    gpu::F32 x(std::size_t(B) * H * W * 128);
    gpu::conv2d(*c_, xin, B, H, W, 3, w_.lin("encoder.conv_in"), 3, 1, 1, x.data());
    C = 128;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) resnet(x, B, H, W, C, "encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j));
        const std::string ds = "encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv";
        if (w_.has(ds)) {
            gpu::F32 y(std::size_t(B) * (H / 2) * (W / 2) * C);
            gpu::conv2d(*c_, x.data(), B, H, W, C, w_.lin(ds), 3, 2, 0, y.data(), false, false, 1);
            x = std::move(y);
            H /= 2;
            W /= 2;
        }
    }
    resnet(x, B, H, W, C, "encoder.mid_block.resnets.0");
    attention(x, B, H * W, C, "encoder.mid_block.attentions.0");
    resnet(x, B, H, W, C, "encoder.mid_block.resnets.1");
    gpu::F32 t(x.size());
    gpu::group_norm(x.data(), B, H * W, C, 32, w_.vec("encoder.conv_norm_out.weight"), w_.vec("encoder.conv_norm_out.bias"),
                    1e-6f, true, t.data());
    gpu::F32 m(std::size_t(B) * H * W * 8);
    gpu::conv2d(*c_, t.data(), B, H, W, C, w_.lin("encoder.conv_out"), 3, 1, 1, m.data());
    hipops::linear(*c_, m.data(), B * H * W, w_.lin("quant_conv"), moments);
}

void Vae::encode(const float* x, int B, int H, int W, float* z) {
    const std::size_t n = std::size_t(B) * (H / 8) * (W / 8);
    gpu::F32 m(n * 8);
    encode_moments(x, B, H, W, m.data());
    gpu::take_columns(m.data(), 8, 0, 4, n, z);
    gpu::scale(z, kScale, n * 4);
}

void Vae::decode(const float* zin, int B, int h, int w, float* out) {
    const std::size_t n = std::size_t(B) * h * w;
    gpu::F32 z(n * 4), z2(n * 4);
    gpu::copy(z.data(), zin, n * 4);
    gpu::scale(z.data(), 1.f / kScale, n * 4);
    hipops::linear(*c_, z.data(), int(n), w_.lin("post_quant_conv"), z2.data());
    int H = h, W = w, C = 512;
    gpu::F32 x(n * 512);
    gpu::conv2d(*c_, z2.data(), B, H, W, 4, w_.lin("decoder.conv_in"), 3, 1, 1, x.data());
    resnet(x, B, H, W, C, "decoder.mid_block.resnets.0");
    attention(x, B, H * W, C, "decoder.mid_block.attentions.0");
    resnet(x, B, H, W, C, "decoder.mid_block.resnets.1");
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) resnet(x, B, H, W, C, "decoder.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j));
        const std::string us = "decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv";
        if (w_.has(us)) {
            gpu::F32 y(std::size_t(B) * H * W * 4 * C);
            gpu::conv2d(*c_, x.data(), B, H, W, C, w_.lin(us), 3, 1, 1, y.data(), true);
            x = std::move(y);
            H *= 2;
            W *= 2;
        }
    }
    gpu::F32 t(x.size());
    gpu::group_norm(x.data(), B, H * W, C, 32, w_.vec("decoder.conv_norm_out.weight"), w_.vec("decoder.conv_norm_out.bias"),
                    1e-6f, true, t.data());
    gpu::conv2d(*c_, t.data(), B, H, W, C, w_.lin("decoder.conv_out"), 3, 1, 1, out);
}

}  // namespace gufo::hy3dpaint
