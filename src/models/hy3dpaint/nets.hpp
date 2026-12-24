// Hunyuan3D-2.1 Paint: the networks on HIP (HIP-free interface; device pointers are float* from
// hipops::F32). Images and latents are NHWC.
//   * Vae      SD 2.x AutoencoderKL (encoder: posterior mean * 0.18215; decoder)
//   * Unet     UNet2p5DConditionModel: the reference UNet ("unet_dual", run once on the reference
//              latents, keeps every transformer block's norm1 output) and the main UNet with
//              material-wise self attention (albedo / mr), reference attention, multiview attention
//              with 3D RoPE, learned text tokens and DINO attention; three-way CFG batch.
//   * Dino     DINOv2 giant (SwiGLU, layer scale), last_hidden_state [257, 1536]
//   * Esrgan   RealESRGAN_x4plus (RRDBNet 23 blocks)
// Precision: F16 weights (the original checkpoints are F16), F32 activations, GEMMs with F16
// inputs and F32 accumulation, attention with F16 operands (env HY3DPAINT_ATTN_F32=1: F32).
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/models/hy3dpaint/weights.hpp"

namespace gufo::hy3dpaint {

class Vae {
public:
    static std::unique_ptr<Vae> Create(const std::filesystem::path& file, gpu::Context* c, std::string* error);
    // x [B, H, W, 3] in [-1, 1] -> z [B, H/8, W/8, 4] = posterior mean * scaling.
    void encode(const float* x, int B, int H, int W, float* z);
    // z [B, h, w, 4] (scaled latents) -> x [B, 8h, 8w, 3] in about [-1, 1].
    void decode(const float* z, int B, int h, int w, float* x);
    // posterior mean and logvar (unscaled) for the unit check: out [B, H/8, W/8, 8]
    void encode_moments(const float* x, int B, int H, int W, float* moments);
    std::size_t bytes() const { return w_.bytes(); }
    static constexpr float kScale = 0.18215f;

private:
    void resnet(gpu::F32& x, int B, int H, int W, int& C, const std::string& name);
    void attention(gpu::F32& x, int B, int HW, int C, const std::string& name);
    gpu::Context* c_ = nullptr;
    DeviceWeights w_;
};

class Dino {
public:
    static std::unique_ptr<Dino> Create(const std::filesystem::path& file, gpu::Context* c, std::string* error);
    // pixels: host [3, 224, 224] normalised (BitImageProcessor output); out: device [257, 1536].
    void encode(const std::vector<float>& pixels, float* out);
    std::size_t bytes() const { return w_.bytes(); }

private:
    gpu::Context* c_ = nullptr;
    DeviceWeights w_;
    gpu::F32 pos_;   // [257, 1536] position embeddings interpolated to 16 x 16 patches
};

class Esrgan {
public:
    static std::unique_ptr<Esrgan> Create(const std::filesystem::path& file, gpu::Context* c, std::string* error);
    // rgb: device [H, W, 3] in [0, 1] (channel order as the network should see it); out [4H, 4W, 3]
    // clamped to [0, 1].
    void upscale(const float* rgb, int H, int W, float* out);
    std::size_t bytes() const { return w_.bytes(); }

private:
    gpu::Context* c_ = nullptr;
    DeviceWeights w_;
};

// Per resolution level (key: tokens per view group n * h * w): RoPE tables [n*h*w, 64].
struct RopeLevel {
    gpu::F32 cs, sn;
    int rows = 0;
};

class Unet {
public:
    static std::unique_ptr<Unet> Create(const std::filesystem::path& file, gpu::Context* c, std::string* error);
    std::size_t bytes() const { return w_.bytes(); }

    // Runs the reference UNet (timestep 0, learned reference tokens) on ref latents [n_ref, h, w, 4]
    // and keeps the condition features of every transformer block.
    void set_reference(const float* ref_latents, int n_ref, int h, int w);
    // Normal / position latents [nv, h, w, 4], DINO hidden states [257 * n_dino, 1536] (device),
    // RoPE tables of the four levels (host [rows, 64] cos / sin, rows = nv * h_l * w_l).
    void set_conditions(const float* normal_lat, const float* position_lat, int nv, int h, int w,
                        const float* dino_hidden, int dino_tokens,
                        const std::vector<std::vector<float>>& rope_cos,
                        const std::vector<std::vector<float>>& rope_sin);
    // latents [2 * nv, h, w, 4] (albedo views then mr views) at timestep t -> raw model output of
    // the CFG batch [3 * 2 * nv, h, w, 4] (uncond, ref, full).
    void forward(const float* latents, float t, float* out);
    const std::map<std::string, gpu::F32>& reference_features() const { return cond_; }
    const gpu::F32& dino_proj() const { return dino_proj_; }   // [2 * tokens4, 1024]: zero-DINO, real

private:
    struct Run;
    void run_unet(Run& r, const float* sample_in, float t, float* out);
    void block(Run& r, gpu::F32& hs, int HW, int C, const std::string& tname, const std::string& lname);
    void resnet(Run& r, gpu::F32& x, int B, int H, int W, int& C, const std::string& name, const float* temb);
    gpu::Context* c_ = nullptr;
    DeviceWeights w_;
    std::map<std::string, gpu::F32> cond_;   // layer name -> [n_ref * HW, C]
    int n_ref_ = 0;
    gpu::F32 normal_, position_, dino_proj_;
    int nv_ = 0, h_ = 0, w_lat_ = 0, dino_tok4_ = 0;
    std::map<int, RopeLevel> rope_;
};

}  // namespace gufo::hy3dpaint
