// Hunyuan3D-2.1 Paint: dense 2D image operators on HIP for the UNet, VAE, DINOv2 and RealESRGAN,
// on top of the general HIP building blocks of the gufo3d package (src/core/hip/ops.hpp: (device arrays, rocBLAS / hipBLASLt GEMM with F16 weights and
// F32 accumulation, dense attention). Activations are F32, NHWC ([B, H, W, C] = rows of C).
//   * conv2d: im2col straight into F16 (row blocks of <= 256 MiB) + GEMM on the converted
//     [kh * kw * Ci, Co] weights; optional nearest 2x upsampling of the input inside the gather,
//   * GroupNorm (+ SiLU) per image and group, two-pass mean / variance in F32,
//   * GEGLU, 3D RoPE (Hunyuan's PoseRoPE, interleaved pairs), column selections, small
//     element-wise helpers.
// Errors throw std::runtime_error (like hipops); the model classes catch them.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/hip/ops.hpp"

namespace gufo::hy3dpaint::gpu {

using hipops::Context;
using hipops::F32;
using hipops::I32;
using hipops::Linear;

// y[B, Ho, Wo, Co] = conv(x[B, H, W, Ci]); l.in = k * k * Ci, l.out = Co. up2: the input is read as
// its nearest 2x upsampling (H, W are the sizes before upsampling). pad_end >= 0: different padding at
// the bottom / right (the VAE's Downsample2D pads (0, 1, 0, 1) and convolves with padding 0).
// x_stride >= 0: floats per input pixel (the first ci channels of a wider buffer are read).
void conv2d(Context& c, const float* x, int B, int H, int W, int ci, const Linear& l, int k, int stride, int pad,
            float* y, bool up2 = false, bool accumulate = false, int pad_end = -1, int x_stride = -1);
inline int conv_out(int n, int k, int stride, int pad, int pad_end = -1) {
    return (n + pad + (pad_end < 0 ? pad : pad_end) - k) / stride + 1;
}

// GroupNorm over [B, HW, C] (groups of C / G channels per image), optional SiLU.
void group_norm(const float* x, int B, int HW, int C, int G, const float* w, const float* b, float eps, bool silu,
                float* y);

void add(float* x, const float* y, std::size_t n);                 // x += y
void add_scaled(float* x, const float* y, float s, std::size_t n);   // x += s * y
void scale(float* x, float s, std::size_t n);
void leaky_relu(float* x, float slope, std::size_t n);
void silu(float* x, std::size_t n);
// out[r, :] = in[r, :D] * gelu_erf(in[r, D:2D])
void geglu(const float* in, std::size_t rows, int D, float* out);
// out[r, :] = silu(in[r, :D]) * in[r, D:2D]  (DINOv2 SwiGLU)
void swiglu(const float* in, std::size_t rows, int D, float* out);
// Rows r of x (row stride `stride`, `heads` heads of 64 starting at column 0) rotated with the
// table row r % table_rows of cos / sin [table_rows, 64].
void rope64(float* x, std::size_t rows, int stride, int heads, const float* cs, const float* sn, int table_rows);
// out[r, h * 64 + j] = vcat[r, h * 128 + part * 64 + j] for heads h (vcat has 2 * heads * 64 columns).
void ref_value_part(const float* vcat, std::size_t rows, int heads, int part, float* out);
// dst[r, off : off + w] = src[r, :] (dst has dst_cols columns) and the reverse.
void copy_columns(float* dst, int dst_cols, int off, const float* src, int w, std::size_t rows);
void take_columns(const float* src, int src_cols, int off, int w, std::size_t rows, float* dst);
void copy(float* dst, const float* src, std::size_t n);
void fill(float* dst, float v, std::size_t n);
// out = u + s * (r - u) + s * (f - r)  (Hunyuan's three-way guidance, view scale 1)
void guidance3(const float* u, const float* r, const float* f, float s, std::size_t n, float* out);
// NCHW <-> NHWC for one image batch.
void nchw_to_nhwc(const float* x, int B, int C, int HW, float* y);
void nhwc_to_nchw(const float* x, int B, int C, int HW, float* y);

}  // namespace gufo::hy3dpaint::gpu
