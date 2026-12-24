// Hunyuan3D-2.1 Paint: dense image operators (see ops.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "src/models/hy3dpaint/ops.hpp"

namespace gufo::hy3dpaint::gpu {
namespace {

constexpr int kThreads = 256;
unsigned blocks_for(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
void launched(const char* what) {
    const hipError_t s = hipGetLastError();
    if (s != hipSuccess) throw std::runtime_error(std::string("hy3dpaint ") + what + ": " + hipGetErrorString(s));
}

// col[r, (ky * k + kx) * C + c] for output rows [r0, r0 + rows).
__global__ void Im2colKernel(const float* x, int H, int W, int C, int xs, int k, int stride, int pad, int Ho, int Wo,
                             int up2, std::size_t r0, std::size_t rows, __half* col) {
    const std::size_t K = std::size_t(k) * k * C;
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * K) return;
    const std::size_t r = r0 + i / K;
    const int kk = int(i % K);
    const int c = kk % C, tap = kk / C, ky = tap / k, kx = tap % k;
    const std::size_t img = r / (std::size_t(Ho) * Wo);
    const int p = int(r % (std::size_t(Ho) * Wo));
    const int oy = p / Wo, ox = p % Wo;
    int iy = oy * stride - pad + ky, ix = ox * stride - pad + kx;
    const int Hv = up2 ? 2 * H : H, Wv = up2 ? 2 * W : W;
    float v = 0.f;
    if (iy >= 0 && iy < Hv && ix >= 0 && ix < Wv) {
        if (up2) {
            iy >>= 1;
            ix >>= 1;
        }
        v = x[((img * H + iy) * W + ix) * xs + c];
    }
    col[i] = __float2half(v);
}

// One block per (image, group): mean, then variance around the mean, then apply.
__global__ void GroupNormKernel(const float* x, int HW, int C, int G, const float* w, const float* b, float eps,
                                int silu, float* y) {
    const int img = blockIdx.x / G, g = blockIdx.x % G;
    const int cpg = C / G;
    const std::size_t n = std::size_t(HW) * cpg;
    const float* base = x + std::size_t(img) * HW * C + std::size_t(g) * cpg;
    float* out = y + std::size_t(img) * HW * C + std::size_t(g) * cpg;
    __shared__ float red[kThreads];
    float s = 0.f;
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) s += base[(i / cpg) * C + i % cpg];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = kThreads / 2; st > 0; st >>= 1) {
        if (int(threadIdx.x) < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float mean = red[0] / float(n);
    __syncthreads();
    float v = 0.f;
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = base[(i / cpg) * C + i % cpg] - mean;
        v += d * d;
    }
    red[threadIdx.x] = v;
    __syncthreads();
    for (int st = kThreads / 2; st > 0; st >>= 1) {
        if (int(threadIdx.x) < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / float(n) + eps);
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
        const std::size_t off = (i / cpg) * C + i % cpg;
        const int ch = g * cpg + int(i % cpg);
        float o = (base[off] - mean) * inv * w[ch] + b[ch];
        if (silu) o = o / (1.f + expf(-o));
        out[off] = o;
    }
}

__global__ void AddKernel(float* x, const float* y, float s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += s * y[i];
}
__global__ void ScaleKernel(float* x, float s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}
__global__ void LeakyKernel(float* x, float s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] >= 0.f ? x[i] : x[i] * s;
}
__global__ void SiluKernel(float* x, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] / (1.f + expf(-x[i]));
}
__global__ void GegluKernel(const float* in, std::size_t rows, int D, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    const std::size_t r = i / D;
    const int c = int(i % D);
    const float h = in[r * 2 * D + c], g = in[r * 2 * D + D + c];
    out[i] = h * (0.5f * g * (1.f + erff(g * 0.7071067811865476f)));
}
__global__ void SwigluKernel(const float* in, std::size_t rows, int D, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    const std::size_t r = i / D;
    const int c = int(i % D);
    const float g = in[r * 2 * D + c], v = in[r * 2 * D + D + c];
    out[i] = g / (1.f + expf(-g)) * v;
}
__global__ void RopeKernel(float* x, std::size_t rows, int stride, int heads, const float* cs, const float* sn,
                           int table_rows) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;   // (row, head, pair)
    if (i >= rows * heads * 32) return;
    const std::size_t r = i / (std::size_t(heads) * 32);
    const int hp = int(i % (std::size_t(heads) * 32));
    const int h = hp / 32, p = hp % 32;
    float* q = x + r * stride + h * 64 + 2 * p;
    const std::size_t t = (r % table_rows) * 64 + 2 * p;
    const float a = q[0], b = q[1];
    q[0] = a * cs[t] + (-b) * sn[t];
    q[1] = b * cs[t + 1] + a * sn[t + 1];
}
__global__ void RefPartKernel(const float* vcat, std::size_t rows, int heads, int part, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int inner = heads * 64;
    if (i >= rows * inner) return;
    const std::size_t r = i / inner;
    const int c = int(i % inner), h = c / 64, j = c % 64;
    out[i] = vcat[r * 2 * inner + h * 128 + part * 64 + j];
}
__global__ void CopyColsKernel(float* dst, int dst_cols, int off, const float* src, int w, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[(i / w) * dst_cols + off + i % w] = src[i];
}
__global__ void TakeColsKernel(const float* src, int src_cols, int off, int w, std::size_t n, float* dst) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[(i / w) * src_cols + off + i % w];
}
__global__ void CopyKernel(float* d, const float* s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}
__global__ void FillKernel(float* d, float v, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}
__global__ void Guidance3Kernel(const float* u, const float* r, const float* f, float s, std::size_t n, float* o) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = u[i] + s * (r[i] - u[i]);
        x += s * (f[i] - r[i]);
        o[i] = x;
    }
}
__global__ void TransposeKernel(const float* x, int B, int R, int Cc, float* y) {   // [B, R, Cc] -> [B, Cc, R]
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(B) * R * Cc) return;
    const std::size_t b = i / (std::size_t(R) * Cc);
    const std::size_t rem = i % (std::size_t(R) * Cc);
    const std::size_t r = rem / Cc, c = rem % Cc;
    y[(b * Cc + c) * R + r] = x[i];
}

}  // namespace

void conv2d(Context& c, const float* x, int B, int H, int W, int ci, const Linear& l, int k, int stride, int pad,
            float* y, bool up2, bool accumulate, int pad_end, int x_stride) {
    if (l.in != k * k * ci) throw std::runtime_error("hy3dpaint conv2d: weight is not [k*k*ci, co]");
    const int Hv = up2 ? 2 * H : H, Wv = up2 ? 2 * W : W;
    const int Ho = conv_out(Hv, k, stride, pad, pad_end), Wo = conv_out(Wv, k, stride, pad, pad_end);
    const std::size_t M = std::size_t(B) * Ho * Wo;
    const std::size_t K = std::size_t(l.in);
    const int xs = x_stride < 0 ? ci : x_stride;
    if (k == 1 && stride == 1 && pad == 0 && !up2 && xs == ci) {
        hipops::linear(c, x, static_cast<int>(M), l, y, accumulate);
        return;
    }
    hipops::ProfileScope prof("hy3dpaint conv2d (im2col F16 + GEMM)");
    const std::size_t rows = std::max<std::size_t>(64, (std::size_t{256} << 20) / (K * 2));
    for (std::size_t r0 = 0; r0 < M; r0 += rows) {
        const std::size_t r = std::min(rows, M - r0);
        c.half_scratch().reserve(r * K);
        auto* col = reinterpret_cast<__half*>(c.half_scratch().data());
        Im2colKernel<<<blocks_for(r * K), kThreads>>>(x, H, W, ci, xs, k, stride, pad, Ho, Wo, up2 ? 1 : 0, r0, r, col);
        launched("im2col");
        hipops::linear_half(c, c.half_scratch().data(), static_cast<int>(r), l, y + r0 * l.out, accumulate);
    }
}

void group_norm(const float* x, int B, int HW, int C, int G, const float* w, const float* b, float eps, bool silu,
                float* y) {
    hipops::ProfileScope prof("hy3dpaint group norm");
    GroupNormKernel<<<B * G, kThreads>>>(x, HW, C, G, w, b, eps, silu ? 1 : 0, y);
    launched("group norm");
}

void add(float* x, const float* y, std::size_t n) {
    if (n) AddKernel<<<blocks_for(n), kThreads>>>(x, y, 1.f, n);
    launched("add");
}
void add_scaled(float* x, const float* y, float s, std::size_t n) {
    if (n) AddKernel<<<blocks_for(n), kThreads>>>(x, y, s, n);
    launched("add scaled");
}
void scale(float* x, float s, std::size_t n) {
    if (n) ScaleKernel<<<blocks_for(n), kThreads>>>(x, s, n);
    launched("scale");
}
void leaky_relu(float* x, float s, std::size_t n) {
    if (n) LeakyKernel<<<blocks_for(n), kThreads>>>(x, s, n);
    launched("leaky relu");
}
void silu(float* x, std::size_t n) {
    if (n) SiluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("silu");
}
void geglu(const float* in, std::size_t rows, int D, float* out) {
    if (rows) GegluKernel<<<blocks_for(rows * D), kThreads>>>(in, rows, D, out);
    launched("geglu");
}
void swiglu(const float* in, std::size_t rows, int D, float* out) {
    if (rows) SwigluKernel<<<blocks_for(rows * D), kThreads>>>(in, rows, D, out);
    launched("swiglu");
}
void rope64(float* x, std::size_t rows, int stride, int heads, const float* cs, const float* sn, int table_rows) {
    if (rows) RopeKernel<<<blocks_for(rows * heads * 32), kThreads>>>(x, rows, stride, heads, cs, sn, table_rows);
    launched("rope");
}
void ref_value_part(const float* vcat, std::size_t rows, int heads, int part, float* out) {
    if (rows) RefPartKernel<<<blocks_for(rows * heads * 64), kThreads>>>(vcat, rows, heads, part, out);
    launched("ref value part");
}
void copy_columns(float* dst, int dst_cols, int off, const float* src, int w, std::size_t rows) {
    const std::size_t n = rows * w;
    if (n) CopyColsKernel<<<blocks_for(n), kThreads>>>(dst, dst_cols, off, src, w, n);
    launched("copy columns");
}
void take_columns(const float* src, int src_cols, int off, int w, std::size_t rows, float* dst) {
    const std::size_t n = rows * w;
    if (n) TakeColsKernel<<<blocks_for(n), kThreads>>>(src, src_cols, off, w, n, dst);
    launched("take columns");
}
void copy(float* dst, const float* src, std::size_t n) {
    if (n) CopyKernel<<<blocks_for(n), kThreads>>>(dst, src, n);
    launched("copy");
}
void fill(float* dst, float v, std::size_t n) {
    if (n) FillKernel<<<blocks_for(n), kThreads>>>(dst, v, n);
    launched("fill");
}
void guidance3(const float* u, const float* r, const float* f, float s, std::size_t n, float* out) {
    if (n) Guidance3Kernel<<<blocks_for(n), kThreads>>>(u, r, f, s, n, out);
    launched("guidance");
}
void nchw_to_nhwc(const float* x, int B, int C, int HW, float* y) {
    const std::size_t n = std::size_t(B) * C * HW;
    if (n) TransposeKernel<<<blocks_for(n), kThreads>>>(x, B, C, HW, y);
    launched("nchw->nhwc");
}
void nhwc_to_nchw(const float* x, int B, int C, int HW, float* y) {
    const std::size_t n = std::size_t(B) * C * HW;
    if (n) TransposeKernel<<<blocks_for(n), kThreads>>>(x, B, HW, C, y);
    launched("nhwc->nchw");
}

}  // namespace gufo::hy3dpaint::gpu
