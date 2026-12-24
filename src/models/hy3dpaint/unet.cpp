// Hunyuan3D-2.1 Paint: UNet2p5DConditionModel on HIP (see nets.hpp). Mirrors
// hunyuanpaintpbr/unet/modules.py (Basic2p5DTransformerBlock, UNet2p5DConditionModel.forward) and
// attn_processor.py (SelfAttnProcessor2_0 per material, RefAttnProcessor2_0 with the value split
// of the concatenated albedo / mr values, PoseRoPEAttnProcessor2_0) on diffusers' SD 2.x UNet.
// Row order of the main batch: (cfg b in {uncond, ref, full}, material {albedo, mr}, view), each
// image h * w NHWC rows, so every (b, material) group of views is one contiguous row block.
// Written with AI assistance (Claude Code), 2026-12-20.
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "src/models/hy3dpaint/nets.hpp"

namespace gufo::hy3dpaint {

namespace {

bool attn_f32() {
    const char* e = std::getenv("HY3DPAINT_ATTN_F32");
    return e && *e == '1';
}

void attend(gpu::Context& c, const float* q, int qs, const float* k, const float* v, int kvs, float* out, int os, int tq,
            int tk, int heads) {
    hipops::AttentionArgs a;
    a.q = q;
    a.q_stride = qs;
    a.k = k;
    a.v = v;
    a.kv_stride = kvs;
    a.out = out;
    a.out_stride = os;
    a.tq = tq;
    a.tk = tk;
    a.heads = heads;
    a.d = 64;
    a.scale = 0.125f;
    a.half = !attn_f32();
    a.fused64 = true;   // fused WMMA kernel (online softmax, no score buffer); HI3D_ATTN=gemm: GEMM path
    hipops::attention(c, a);
}

void lin(gpu::Context& c, const float* x, std::size_t m, const gpu::Linear& l, float* y, bool acc = false) {
    hipops::linear(c, x, static_cast<int>(m), l, y, acc);
}

// diffusers Timesteps(320, flip_sin_to_cos=True, downscale_freq_shift=0) in F32.
std::vector<float> timestep_embedding(float t) {
    std::vector<float> e(320);
    const int half = 160;
    for (int i = 0; i < half; ++i) {
        const float ex = -std::log(10000.f) * float(i) / float(half);
        const float a = t * std::exp(ex);
        e[i] = std::cos(a);
        e[half + i] = std::sin(a);
    }
    return e;
}

}  // namespace

struct Unet::Run {
    bool dual = false;
    std::string pre;     // "unet." or "unet_dual."
    int B = 0;           // images in the batch
    int nv = 1;          // views per (b, material) group (main) / reference images (dual)
    const float* text[2] = {nullptr, nullptr};   // [77, 1024] per material (dual: [0] = reference tokens)
};

std::unique_ptr<Unet> Unet::Create(const std::filesystem::path& file, gpu::Context* c, std::string* error) {
    std::unique_ptr<Unet> u(new Unet());
    u->c_ = c;
    if (!u->w_.Load(file, {}, error)) return nullptr;
    return u;
}

void Unet::resnet(Run& r, gpu::F32& x, int B, int H, int W, int& C, const std::string& n, const float* temb) {
    const std::size_t HW = std::size_t(H) * W;
    const gpu::Linear& c1 = w_.lin(n + ".conv1");
    const int Co = c1.out;
    gpu::F32 t(B * HW * C);
    gpu::group_norm(x.data(), B, int(HW), C, 32, w_.vec(n + ".norm1.weight"), w_.vec(n + ".norm1.bias"), 1e-5f, true, t.data());
    gpu::F32 h(B * HW * Co);
    gpu::conv2d(*c_, t.data(), B, H, W, C, c1, 3, 1, 1, h.data());
    gpu::F32 tv(Co);
    lin(*c_, temb, 1, w_.lin(n + ".time_emb_proj"), tv.data());
    hipops::add_vector(h.data(), tv.data(), h.size(), Co);
    gpu::F32 t2(B * HW * Co);
    gpu::group_norm(h.data(), B, int(HW), Co, 32, w_.vec(n + ".norm2.weight"), w_.vec(n + ".norm2.bias"), 1e-5f, true, t2.data());
    if (w_.has(n + ".conv_shortcut")) {
        gpu::conv2d(*c_, x.data(), B, H, W, C, w_.lin(n + ".conv_shortcut"), 1, 1, 0, h.data());
        gpu::conv2d(*c_, t2.data(), B, H, W, Co, w_.lin(n + ".conv2"), 3, 1, 1, h.data(), false, true);
    } else {
        gpu::conv2d(*c_, t2.data(), B, H, W, Co, w_.lin(n + ".conv2"), 3, 1, 1, h.data());
        gpu::add(h.data(), x.data(), h.size());
    }
    x = std::move(h);
    C = Co;
    (void)r;
}

// Basic2p5DTransformerBlock (main) / BasicTransformerBlock with condition recording (dual).
void Unet::block(Run& r, gpu::F32& hs, int HW, int C, const std::string& t, const std::string& lname) {
    gpu::Context& c = *c_;
    const std::size_t N = hs.size() / C;
    const int heads = C / 64;
    const std::string tb = t + (r.dual ? ".transformer" : ".transformer");
    gpu::F32 n1(N * C);
    hipops::layer_norm(hs.data(), int(N), C, w_.vec(tb + ".norm1.weight"), w_.vec(tb + ".norm1.bias"), 1e-5f, n1.data());
    gpu::F32 q(N * C), k(N * C), v(N * C), o(N * C);
    if (r.dual) {
        // condition_embed_dict[layer] = norm1 output, "(b n) l c -> b (n l) c" (one batch entry).
        gpu::F32 keep(N * C);
        gpu::copy(keep.data(), n1.data(), N * C);
        cond_[lname] = std::move(keep);
        lin(c, n1.data(), N, w_.lin(tb + ".attn1.to_q"), q.data());
        lin(c, n1.data(), N, w_.lin(tb + ".attn1.to_k"), k.data());
        lin(c, n1.data(), N, w_.lin(tb + ".attn1.to_v"), v.data());
        for (int b = 0; b < r.B; ++b) {
            const std::size_t off = std::size_t(b) * HW * C;
            attend(c, q.data() + off, C, k.data() + off, v.data() + off, C, o.data() + off, C, HW, HW, heads);
        }
        lin(c, o.data(), N, w_.lin(tb + ".attn1.to_out.0"), hs.data(), true);
    } else {
        const std::size_t G = std::size_t(r.nv) * HW;   // rows of one (b, material) group
        // 1. material-wise self attention (attn1: albedo, attn1.processor.*_mr: mr)
        for (int b = 0; b < 3; ++b)
            for (int p = 0; p < 2; ++p) {
                const std::size_t off = (std::size_t(b) * 2 + p) * G * C;
                const std::string a = tb + ".attn1" + (p == 0 ? "" : ".processor");
                const std::string sfx = p == 0 ? "" : "_mr";
                lin(c, n1.data() + off, G, w_.lin(a + ".to_q" + sfx), q.data() + off);
                lin(c, n1.data() + off, G, w_.lin(a + ".to_k" + sfx), k.data() + off);
                lin(c, n1.data() + off, G, w_.lin(a + ".to_v" + sfx), v.data() + off);
                for (int i = 0; i < r.nv; ++i) {
                    const std::size_t io = off + std::size_t(i) * HW * C;
                    attend(c, q.data() + io, C, k.data() + io, v.data() + io, C, o.data() + io, C, HW, HW, heads);
                }
                lin(c, o.data() + off, G, w_.lin(a + (p == 0 ? ".to_out.0" : ".to_out_mr.0")), hs.data() + off, true);
            }
        // 2. reference attention: albedo queries of b = ref / full against the reference features;
        //    b = uncond has ref_scale 0.
        auto it = cond_.find(lname);
        if (it != cond_.end()) {
            const gpu::F32& cf = it->second;
            const std::size_t Lk = cf.size() / C;
            const std::string a = tb.substr(0, tb.size() - 12) + ".attn_refview";   // block (not .transformer)
            gpu::F32 rk(Lk * C), va(Lk * C), vm(Lk * C), vcat(Lk * 2 * C), pa(Lk * C), pm(Lk * C);
            lin(c, cf.data(), Lk, w_.lin(a + ".to_k"), rk.data());
            lin(c, cf.data(), Lk, w_.lin(a + ".to_v"), va.data());
            lin(c, cf.data(), Lk, w_.lin(a + ".processor.to_v_mr"), vm.data());
            gpu::copy_columns(vcat.data(), 2 * C, 0, va.data(), C, Lk);
            gpu::copy_columns(vcat.data(), 2 * C, C, vm.data(), C, Lk);
            gpu::ref_value_part(vcat.data(), Lk, heads, 0, pa.data());
            gpu::ref_value_part(vcat.data(), Lk, heads, 1, pm.data());
            for (int b = 1; b < 3; ++b) {
                const std::size_t off_a = (std::size_t(b) * 2 + 0) * G * C, off_m = (std::size_t(b) * 2 + 1) * G * C;
                lin(c, n1.data() + off_a, G, w_.lin(a + ".to_q"), q.data());
                attend(c, q.data(), C, rk.data(), pa.data(), C, o.data(), C, int(G), int(Lk), heads);
                lin(c, o.data(), G, w_.lin(a + ".to_out.0"), hs.data() + off_a, true);
                attend(c, q.data(), C, rk.data(), pm.data(), C, o.data(), C, int(G), int(Lk), heads);
                lin(c, o.data(), G, w_.lin(a + ".processor.to_out_mr.0"), hs.data() + off_m, true);
            }
        }
        // 3. multiview attention over the views of each (b, material) group, 3D RoPE on q and k.
        if (r.nv > 1) {
            const std::string a = tb.substr(0, tb.size() - 12) + ".attn_multiview";
            lin(c, n1.data(), N, w_.lin(a + ".to_q"), q.data());
            lin(c, n1.data(), N, w_.lin(a + ".to_k"), k.data());
            lin(c, n1.data(), N, w_.lin(a + ".to_v"), v.data());
            auto rp = rope_.find(int(G));
            if (rp != rope_.end()) {
                gpu::rope64(q.data(), N, C, heads, rp->second.cs.data(), rp->second.sn.data(), rp->second.rows);
                gpu::rope64(k.data(), N, C, heads, rp->second.cs.data(), rp->second.sn.data(), rp->second.rows);
            }
            for (int g = 0; g < 6; ++g) {
                const std::size_t off = std::size_t(g) * G * C;
                attend(c, q.data() + off, C, k.data() + off, v.data() + off, C, o.data() + off, C, int(G), int(G), heads);
            }
            lin(c, o.data(), N, w_.lin(a + ".to_out.0"), hs.data(), true);
        }
    }
    // 4. cross attention with the learned text tokens (+ DINO attention in the main UNet)
    gpu::F32 n2(N * C);
    hipops::layer_norm(hs.data(), int(N), C, w_.vec(tb + ".norm2.weight"), w_.vec(tb + ".norm2.bias"), 1e-5f, n2.data());
    {
        gpu::F32 tk(77 * C), tvv(77 * C);
        const int groups = r.dual ? 1 : 2;
        for (int p = 0; p < groups; ++p) {
            lin(c, r.text[p], 77, w_.lin(tb + ".attn2.to_k"), tk.data());
            lin(c, r.text[p], 77, w_.lin(tb + ".attn2.to_v"), tvv.data());
            const int nb = r.dual ? 1 : 3;
            for (int b = 0; b < nb; ++b) {
                const std::size_t G = r.dual ? N : std::size_t(r.nv) * HW;
                const std::size_t off = r.dual ? 0 : (std::size_t(b) * 2 + p) * G * C;
                lin(c, n2.data() + off, G, w_.lin(tb + ".attn2.to_q"), q.data() + off);
                attend(c, q.data() + off, C, tk.data(), tvv.data(), C, o.data() + off, C, int(G), 77, heads);
            }
        }
        lin(c, o.data(), N, w_.lin(tb + ".attn2.to_out.0"), hs.data(), true);
    }
    if (!r.dual) {
        const std::string a = tb.substr(0, tb.size() - 12) + ".attn_dino";
        const int L = dino_tok4_;
        gpu::F32 dk(2 * std::size_t(L) * C), dv(2 * std::size_t(L) * C);
        lin(c, dino_proj_.data(), 2 * std::size_t(L), w_.lin(a + ".to_k"), dk.data());
        lin(c, dino_proj_.data(), 2 * std::size_t(L), w_.lin(a + ".to_v"), dv.data());
        lin(c, n2.data(), N, w_.lin(a + ".to_q"), q.data());
        const std::size_t Bb = 2 * std::size_t(r.nv) * HW;   // rows of one cfg entry
        for (int b = 0; b < 3; ++b) {
            const std::size_t koff = (b == 2 ? std::size_t(L) : 0) * C;
            attend(c, q.data() + b * Bb * C, C, dk.data() + koff, dv.data() + koff, C, o.data() + b * Bb * C, C, int(Bb), L,
                   heads);
        }
        lin(c, o.data(), N, w_.lin(a + ".to_out.0"), hs.data(), true);
    }
    // 5. feed forward (GEGLU)
    {
        gpu::F32 n3(N * C);
        hipops::layer_norm(hs.data(), int(N), C, w_.vec(tb + ".norm3.weight"), w_.vec(tb + ".norm3.bias"), 1e-5f, n3.data());
        const gpu::Linear& p0 = w_.lin(tb + ".ff.net.0.proj");
        const int D = p0.out / 2;
        // in row blocks to bound the 8C-wide temporary
        const std::size_t rows = std::max<std::size_t>(4096, (std::size_t{512} << 20) / (std::size_t(p0.out) * 4));
        gpu::F32 g(std::min(rows, N) * p0.out), gg(std::min(rows, N) * D);
        for (std::size_t r0 = 0; r0 < N; r0 += rows) {
            const std::size_t m = std::min(rows, N - r0);
            lin(c, n3.data() + r0 * C, m, p0, g.data());
            gpu::geglu(g.data(), m, D, gg.data());
            lin(c, gg.data(), m, w_.lin(tb + ".ff.net.2"), hs.data() + r0 * C, true);
        }
    }
}

void Unet::run_unet(Run& r, const float* sample_in, float t, float* out) {
    gpu::Context& c = *c_;
    const std::string& P = r.pre;
    const int B = r.B;
    int H = h_, W = w_lat_;
    // time embedding
    gpu::F32 temb(1280), temb_act(1280);
    {
        gpu::F32 e;
        e.upload(timestep_embedding(t));
        gpu::F32 t1(1280);
        lin(c, e.data(), 1, w_.lin(P + "time_embedding.linear_1"), t1.data());
        gpu::silu(t1.data(), 1280);
        lin(c, t1.data(), 1, w_.lin(P + "time_embedding.linear_2"), temb.data());
        gpu::copy(temb_act.data(), temb.data(), 1280);
        gpu::silu(temb_act.data(), 1280);
    }
    const gpu::Linear& cin = w_.lin(P + "conv_in");
    const int ci = cin.in / 9;
    int C = cin.out;
    gpu::F32 x(std::size_t(B) * H * W * C);
    gpu::conv2d(c, sample_in, B, H, W, ci, cin, 3, 1, 1, x.data());
    struct Skip {
        gpu::F32 a;
        int C, H, W;
    };
    std::vector<Skip> skips;
    auto push = [&](const gpu::F32& a) {
        gpu::F32 s(a.size());
        gpu::copy(s.data(), a.data(), a.size());
        skips.push_back({std::move(s), C, H, W});
    };
    auto transformer = [&](const std::string& base, const std::string& lname) {
        const std::size_t HW = std::size_t(H) * W, N = std::size_t(B) * HW;
        gpu::F32 t0(N * C), hs(N * C);
        gpu::group_norm(x.data(), B, int(HW), C, 32, w_.vec(base + ".norm.weight"), w_.vec(base + ".norm.bias"), 1e-6f, false,
                        t0.data());
        lin(c, t0.data(), N, w_.lin(base + ".proj_in"), hs.data());
        block(r, hs, int(HW), C, base + ".transformer_blocks.0", lname);
        lin(c, hs.data(), N, w_.lin(base + ".proj_out"), x.data(), true);   // + residual
    };
    push(x);
    for (int i = 0; i < 4; ++i) {
        const std::string db = P + "down_blocks." + std::to_string(i);
        for (int j = 0; j < 2; ++j) {
            resnet(r, x, B, H, W, C, db + ".resnets." + std::to_string(j), temb_act.data());
            if (w_.has(db + ".attentions." + std::to_string(j) + ".proj_in"))
                transformer(db + ".attentions." + std::to_string(j), "down_" + std::to_string(i) + "_" + std::to_string(j) + "_0");
            push(x);
        }
        if (w_.has(db + ".downsamplers.0.conv")) {
            gpu::F32 y(std::size_t(B) * (H / 2) * (W / 2) * C);
            gpu::conv2d(c, x.data(), B, H, W, C, w_.lin(db + ".downsamplers.0.conv"), 3, 2, 1, y.data());
            x = std::move(y);
            H /= 2;
            W /= 2;
            push(x);
        }
    }
    resnet(r, x, B, H, W, C, P + "mid_block.resnets.0", temb_act.data());
    transformer(P + "mid_block.attentions.0", "mid_0_0");
    resnet(r, x, B, H, W, C, P + "mid_block.resnets.1", temb_act.data());
    for (int i = 0; i < 4; ++i) {
        const std::string ub = P + "up_blocks." + std::to_string(i);
        for (int j = 0; j < 3; ++j) {
            Skip s = std::move(skips.back());
            skips.pop_back();
            const std::size_t rows = std::size_t(B) * H * W;
            gpu::F32 cat(rows * (C + s.C));
            gpu::copy_columns(cat.data(), C + s.C, 0, x.data(), C, rows);
            gpu::copy_columns(cat.data(), C + s.C, C, s.a.data(), s.C, rows);
            x = std::move(cat);
            C += s.C;
            resnet(r, x, B, H, W, C, ub + ".resnets." + std::to_string(j), temb_act.data());
            if (w_.has(ub + ".attentions." + std::to_string(j) + ".proj_in"))
                transformer(ub + ".attentions." + std::to_string(j), "up_" + std::to_string(i) + "_" + std::to_string(j) + "_0");
        }
        if (w_.has(ub + ".upsamplers.0.conv")) {
            gpu::F32 y(std::size_t(B) * H * W * 4 * C);
            gpu::conv2d(c, x.data(), B, H, W, C, w_.lin(ub + ".upsamplers.0.conv"), 3, 1, 1, y.data(), true);
            x = std::move(y);
            H *= 2;
            W *= 2;
        }
    }
    if (r.dual) return;   // only the recorded conditions are used
    gpu::F32 t0(x.size());
    gpu::group_norm(x.data(), B, H * W, C, 32, w_.vec(P + "conv_norm_out.weight"), w_.vec(P + "conv_norm_out.bias"), 1e-5f, true,
                    t0.data());
    gpu::conv2d(c, t0.data(), B, H, W, C, w_.lin(P + "conv_out"), 3, 1, 1, out);
}

void Unet::set_reference(const float* ref_latents, int n_ref, int h, int w) {
    cond_.clear();
    n_ref_ = n_ref;
    h_ = h;
    w_lat_ = w;
    Run r;
    r.dual = true;
    r.pre = "unet_dual.";
    r.B = n_ref;
    r.nv = n_ref;
    r.text[0] = w_.vec("unet.learned_text_clip_ref");
    run_unet(r, ref_latents, 0.f, nullptr);
}

void Unet::set_conditions(const float* normal_lat, const float* position_lat, int nv, int h, int w, const float* dino_hidden,
                          int dino_tokens, const std::vector<std::vector<float>>& rope_cos,
                          const std::vector<std::vector<float>>& rope_sin) {
    gpu::Context& c = *c_;
    nv_ = nv;
    h_ = h;
    w_lat_ = w;
    const std::size_t n = std::size_t(nv) * h * w * 4;
    normal_.resize(n);
    position_.resize(n);
    gpu::copy(normal_.data(), normal_lat, n);
    gpu::copy(position_.data(), position_lat, n);
    // ImageProjModel: proj (1536 -> 4 x 1024) per token, LayerNorm; zero DINO for uncond / ref.
    const gpu::Linear& pj = w_.lin("unet.image_proj_model_dino.proj");
    const int T = dino_tokens;
    dino_tok4_ = T * 4;
    gpu::F32 in(2 * std::size_t(T) * 1536), pr(2 * std::size_t(T) * pj.out);
    gpu::fill(in.data(), 0.f, std::size_t(T) * 1536);
    gpu::copy(in.data() + std::size_t(T) * 1536, dino_hidden, std::size_t(T) * 1536);
    lin(c, in.data(), 2 * std::size_t(T), pj, pr.data());
    dino_proj_.resize(2 * std::size_t(T) * pj.out);
    hipops::layer_norm(pr.data(), 2 * T * 4, 1024, w_.vec("unet.image_proj_model_dino.norm.weight"),
                          w_.vec("unet.image_proj_model_dino.norm.bias"), 1e-5f, dino_proj_.data());
    rope_.clear();
    for (std::size_t l = 0; l < rope_cos.size(); ++l) {
        RopeLevel lv;
        lv.rows = int(rope_cos[l].size() / 64);
        lv.cs.upload(rope_cos[l]);
        lv.sn.upload(rope_sin[l]);
        rope_[lv.rows] = std::move(lv);
    }
}

void Unet::forward(const float* latents, float t, float* out) {
    const int nv = nv_, HW = h_ * w_lat_;
    const int B = 3 * 2 * nv;
    // sample = cat(latents, normal embeds, position embeds) per image, repeated over the cfg batch
    gpu::F32 s(std::size_t(B) * HW * 12);
    for (int b = 0; b < 3; ++b)
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < nv; ++i) {
                const std::size_t img = (std::size_t(b) * 2 + p) * nv + i;
                float* dst = s.data() + img * HW * 12;
                gpu::copy_columns(dst, 12, 0, latents + (std::size_t(p) * nv + i) * HW * 4, 4, HW);
                gpu::copy_columns(dst, 12, 4, normal_.data() + std::size_t(i) * HW * 4, 4, HW);
                gpu::copy_columns(dst, 12, 8, position_.data() + std::size_t(i) * HW * 4, 4, HW);
            }
    Run r;
    r.pre = "unet.";
    r.B = B;
    r.nv = nv;
    r.text[0] = w_.vec("unet.learned_text_clip_albedo");
    r.text[1] = w_.vec("unet.learned_text_clip_mr");
    run_unet(r, s.data(), t, out);
}

}  // namespace gufo::hy3dpaint
