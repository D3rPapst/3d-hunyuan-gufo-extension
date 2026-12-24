// GPU checks of the Hunyuan3D-2.1 Paint port against the reference of the original code
// (tools/hy3dpaint/ref/run_ref.py, dumps in one directory) and whole paint runs with timings.
// Built on request, run only when the GPU is free.
//
//   hy3dpaint_gpu_test parity <weights dir> <ref dir> [cpu|gpu|all]
//       stage by stage from the reference's inputs: maps, reference image, DINO pixels, voxel
//       indices, VAE, DINOv2, reference UNet, one UNet call, the 15 UniPC steps, decode, RealESRGAN,
//       back projection, bake, inpaint
//   hy3dpaint_gpu_test uv <in.glb> <ref dir>        native xatlas unwrap vs. the reference's
//   hy3dpaint_gpu_test paint <weights dir> <in.glb> <out dir> <img.npy> [img2.npy ...] [--views N]
//       [--res R] [--seed S] [--steps N] [--first-only] [--no-sr] [--init <ref dir>]
//       full pipeline: out dir gets painted.glb, albedo.png, mr.png, mv.png, paint.log
// Written with AI assistance (Claude Code), 2026-12-20.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/hip/ops.hpp"
#include "src/models/hy3dpaint/nets.hpp"
#include "src/models/hy3dpaint/paint_cpu.hpp"
#include "src/models/hy3dpaint/pipeline.hpp"
#include "src/models/hy3dpaint/scheduler.hpp"
#include "src/models/trellis2/png.hpp"
#include "src/models/unirig/glb_rig.hpp"

namespace p = gufo::hy3dpaint;
namespace fs = std::filesystem;
namespace hipops = gufo::hipops;

namespace {

int failures = 0;
std::ofstream logf;
void Log(const std::string& s) {
    std::cout << s << std::endl;
    if (logf) logf << s << std::endl;
}
void Expect(bool c, const std::string& what) {
    if (!c) {
        Log("FAIL: " + what);
        ++failures;
    }
}
double Now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Npy {
    std::vector<std::size_t> shape;
    std::vector<double> v;
    std::vector<std::uint8_t> u8;   // for |u1
    std::size_t count() const {
        std::size_t c = 1;
        for (auto s : shape) c *= s;
        return c;
    }
};

Npy ReadNpy(const fs::path& path) {
    Npy n;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        Expect(false, "cannot read " + path.string());
        return n;
    }
    char magic[8];
    in.read(magic, 8);
    std::uint32_t len = 0;
    if (magic[6] == 1) {
        std::uint16_t l = 0;
        in.read(reinterpret_cast<char*>(&l), 2);
        len = l;
    } else {
        in.read(reinterpret_cast<char*>(&len), 4);
    }
    std::string h(len, ' ');
    in.read(h.data(), len);
    const auto a = h.find('('), b = h.find(')');
    std::string dims = h.substr(a + 1, b - a - 1);
    std::stringstream ss(dims);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_of("0123456789") != std::string::npos) n.shape.push_back(std::stoull(tok));
    const std::size_t c = n.count();
    if (h.find("<f4") != std::string::npos) {
        std::vector<float> f(c);
        in.read(reinterpret_cast<char*>(f.data()), std::streamsize(c * 4));
        n.v.assign(f.begin(), f.end());
    } else if (h.find("<i4") != std::string::npos) {
        std::vector<std::int32_t> f(c);
        in.read(reinterpret_cast<char*>(f.data()), std::streamsize(c * 4));
        n.v.assign(f.begin(), f.end());
    } else if (h.find("|u1") != std::string::npos || h.find("|b1") != std::string::npos) {
        n.u8.resize(c);
        in.read(reinterpret_cast<char*>(n.u8.data()), std::streamsize(c));
        n.v.assign(n.u8.begin(), n.u8.end());
    } else {
        Expect(false, "unsupported npy dtype " + h);
    }
    return n;
}

std::vector<float> F(const Npy& n) { return std::vector<float>(n.v.begin(), n.v.end()); }

// NCHW [B, C, H, W] -> NHWC
std::vector<float> ToNhwc(const std::vector<float>& x, std::size_t B, std::size_t C, std::size_t HW) {
    std::vector<float> y(x.size());
    for (std::size_t b = 0; b < B; ++b)
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t i = 0; i < HW; ++i) y[(b * HW + i) * C + c] = x[(b * C + c) * HW + i];
    return y;
}

std::vector<double> ToNhwcD2(const std::vector<double>& x, std::size_t B, std::size_t C, std::size_t HW) {
    std::vector<double> y(x.size());
    for (std::size_t b = 0; b < B; ++b)
        for (std::size_t c = 0; c < C; ++c)
            for (std::size_t i = 0; i < HW; ++i) y[(b * HW + i) * C + c] = x[(b * C + c) * HW + i];
    return y;
}
std::vector<double> ToNhwcD(const Npy& n, std::size_t C, std::size_t HW) { return ToNhwcD2(n.v, n.count() / (C * HW), C, HW); }

void Compare(const std::string& what, const std::vector<float>& got, const std::vector<double>& ref, double tol_rel) {
    if (got.size() != ref.size()) {
        Expect(false, what + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
        return;
    }
    double se = 0, sr = 0, mx = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        se += d * d;
        sr += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    std::ostringstream o;
    o << std::setprecision(3) << what << ": rel L2 " << rel << ", max abs " << mx << (rel <= tol_rel ? "  ok" : "  ABWEICHUNG");
    Log(o.str());
    Expect(rel <= tol_rel, what);
}

// uint8 images: count of differing values, max diff, PSNR
void CompareU8(const std::string& what, const std::vector<std::uint8_t>& got, const std::vector<std::uint8_t>& ref,
               double min_psnr) {
    if (got.size() != ref.size()) {
        Expect(false, what + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
        return;
    }
    std::size_t diff = 0;
    int mx = 0;
    double se = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const int d = int(got[i]) - int(ref[i]);
        if (d) ++diff;
        mx = std::max(mx, std::abs(d));
        se += double(d) * d;
    }
    const double mse = se / double(got.size());
    const double psnr = mse > 0 ? 10 * std::log10(255.0 * 255.0 / mse) : 999;
    std::ostringstream o;
    o << std::setprecision(4) << what << ": " << diff << " of " << got.size() << " values differ ("
      << 100.0 * double(diff) / double(got.size()) << " %), max " << mx << ", PSNR " << psnr << " dB"
      << (psnr >= min_psnr ? "  ok" : "  ABWEICHUNG");
    Log(o.str());
    Expect(psnr >= min_psnr, what);
}

p::PaintMesh MeshFromRef(const fs::path& ref) {
    p::PaintMesh m;
    m.pos = F(ReadNpy(ref / "mesh_vertices.npy"));
    const auto f = ReadNpy(ref / "mesh_faces.npy");
    m.faces.assign(f.v.begin(), f.v.end());
    m.uv = F(ReadNpy(ref / "mesh_uv.npy"));
    m.xref.resize(m.pos.size() / 3);
    for (std::size_t i = 0; i < m.xref.size(); ++i) m.xref[i] = std::int32_t(i);
    return m;
}

std::vector<p::View> ViewsFromRef(const fs::path& ref) {
    std::ifstream in(ref / "prep.json");
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto arr = [&](const std::string& key) {
        std::vector<float> v;
        const auto k = s.find("\"" + key + "\"");
        const auto a = s.find('[', k), b = s.find(']', a);
        std::stringstream ss(s.substr(a + 1, b - a - 1));
        std::string t;
        while (std::getline(ss, t, ',')) v.push_back(std::stof(t));
        return v;
    };
    const auto e = arr("elevs"), az = arr("azims"), w = arr("weights");
    std::vector<p::View> out;
    for (std::size_t i = 0; i < e.size(); ++i) out.push_back({e[i], az[i], w[i]});
    return out;
}

p::Image8 ImageFromNpy(const Npy& n, std::size_t index) {
    const std::size_t H = n.shape[n.shape.size() - 3], W = n.shape[n.shape.size() - 2], C = n.shape.back();
    p::Image8 im{int(W), int(H), int(C), std::vector<std::uint8_t>(H * W * C)};
    std::memcpy(im.px.data(), n.u8.data() + index * H * W * C, H * W * C);
    return im;
}

std::vector<std::uint8_t> Slice(const Npy& n, std::size_t index, std::size_t per) {
    return std::vector<std::uint8_t>(n.u8.begin() + index * per, n.u8.begin() + (index + 1) * per);
}

// ---- parity ----
int Parity(const fs::path& wdir, const fs::path& ref, const std::string& which) {
    logf.open(ref / "parity.log");
    const bool cpu = which == "cpu" || which == "all", gpu = which != "cpu";
    const auto views = ViewsFromRef(ref);
    const int nv = int(views.size());
    const p::PaintMesh mesh = MeshFromRef(ref);
    double t0 = Now();
    p::Renderer render(mesh, 2048, 4096);
    Log("renderer (UV raster 4096): " + std::to_string(render.texels()) + " texels, " + std::to_string(Now() - t0) + " s");
    const Npy nmap = ReadNpy(ref / "normal_maps_res.npy"), pmap = ReadNpy(ref / "position_maps_res.npy");
    const int res = int(nmap.shape[1]);
    std::vector<p::Image8> pm;
    for (int i = 0; i < nv; ++i) pm.push_back(ImageFromNpy(pmap, i));
    if (cpu) {
        const Npy n2k = ReadNpy(ref / "normal_maps.npy"), p2k = ReadNpy(ref / "position_maps.npy");
        const std::size_t per = 2048 * 2048 * 3;
        for (int i = 0; i < nv; ++i) {
            t0 = Now();
            const p::Image8 n = render.normal_map(views[i], 2048), q = render.position_map(views[i], 2048);
            const double dt = Now() - t0;
            CompareU8("normal map 2048 view " + std::to_string(i), n.px, Slice(n2k, i, per), 40);
            CompareU8("position map 2048 view " + std::to_string(i), q.px, Slice(p2k, i, per), 40);
            if (i == 0) Log("  (render 2 maps: " + std::to_string(dt) + " s)");
            const p::Image8 nr = p::pil_resize_bicubic(ImageFromNpy(n2k, i), res, res);
            CompareU8("PIL bicubic 2048->512 normal (ref input) view " + std::to_string(i), nr.px,
                      Slice(nmap, i, std::size_t(res) * res * 3), 60);
        }
        // reference images
        const Npy rimg = ReadNpy(ref / "ref_images.npy");
        for (std::size_t i = 0; i < rimg.shape[0]; ++i) {
            const fs::path src = ref.parent_path().parent_path() / "test" / (i == 0 ? "vorne_frei_rgba.npy" : "hinten_frei_rgba.npy");
            if (!fs::exists(src)) continue;
            const p::Image8 in = ImageFromNpy(ReadNpy(src), 0);
            const p::Image8 st = p::prepare_reference(in, res);
            CompareU8("reference image " + std::to_string(i) + " (PIL RGBa resize + paste)", st.px,
                      Slice(rimg, i, std::size_t(res) * res * 3), 50);
        }
        const std::vector<float> dp = p::dino_pixels(ImageFromNpy(rimg, 0));
        Compare("DINO pixel values", dp, ReadNpy(ref / "dino_pixels.npy").v, 1e-5);
        const auto vox = p::voxel_indices(pm);
        const int H = res / 8;
        const int keys[4] = {nv * H * H, nv * H * H / 4, nv * H * H / 16, nv * H * H / 64};
        for (int l = 0; l < 4; ++l) {
            const Npy r = ReadNpy(ref / ("voxel_" + std::to_string(keys[l]) + ".npy"));
            std::size_t diff = 0;
            for (std::size_t i = 0; i < r.v.size() && i < vox[l].size(); ++i) diff += vox[l][i] != std::int32_t(r.v[i]);
            Log("voxel indices level " + std::to_string(l) + ": " + std::to_string(diff) + " of " + std::to_string(r.v.size()) +
                " differ");
            Expect(diff == 0 && r.v.size() == vox[l].size(), "voxel indices level " + std::to_string(l));
        }
    }
    if (gpu) {
        std::string err;
        t0 = Now();
        std::unique_ptr<p::PaintModels> models;
        if (which == "vae") {
            models = std::make_unique<p::PaintModels>();
            models->ctx = hipops::Context::Create(&err);
            models->vae = p::Vae::Create(wdir / "hy3dpaint_vae.safetensors", models->ctx.get(), &err);
            if (!models->vae) models.reset();
        } else {
            models = p::load_models(wdir, &err);
        }
        if (!models) {
            Log("load: " + err);
            return 1;
        }
        Log("load models: " + std::to_string(Now() - t0) + " s, " + std::to_string(models->bytes() >> 20) + " MiB");
        hipops::trim_cache();
        const std::size_t free0 = hipops::device_free_bytes();
        std::size_t free_min = free0;
        auto peak = [&] { free_min = std::min(free_min, hipops::device_free_bytes()); };
        const int h = res / 8;
        const std::size_t lat = std::size_t(h) * h * 4, img = std::size_t(res) * res * 3;
        // VAE encoder unit check
        {
            const Npy nh = ReadNpy(ref / "normal_half.npy");   // [nv, 3, res, res] (half values)
            std::vector<float> x = ToNhwc(std::vector<float>(nh.v.begin(), nh.v.begin() + img), 1, 3, std::size_t(res) * res);
            for (auto& v : x) v = (v - 0.5f) * 2.0f;
            hipops::F32 dx, mo(lat * 2);
            dx.upload(x);
            t0 = Now();
            models->vae->encode_moments(dx.data(), 1, res, res, mo.data());
            hipops::synchronize();
            const double dt = Now() - t0;
            const auto m = mo.download();
            std::vector<float> mean(lat), logv(lat);
            for (std::size_t i = 0; i < std::size_t(h) * h; ++i)
                for (int c = 0; c < 4; ++c) {
                    mean[i * 4 + c] = m[i * 8 + c];
                    logv[i * 4 + c] = m[i * 8 + 4 + c];
                }
            Compare("VAE encoder mean (normal map 0)", mean, ToNhwcD(ReadNpy(ref / "vae_enc_check_mean.npy"), 4, std::size_t(h) * h), 3e-3);
            Compare("VAE encoder logvar", logv, ToNhwcD(ReadNpy(ref / "vae_enc_check_logvar.npy"), 4, std::size_t(h) * h), 3e-3);
            Log("  (VAE encode 1 image: " + std::to_string(dt) + " s)");
        }
        if (which == "vae") return failures ? 2 : 0;
        // reference / condition latents from the reference's inputs
        const Npy refimg = ReadNpy(ref / "ref_images.npy");
        const int n_ref = 1;
        hipops::F32 ref_lat(lat), nrm_lat(nv * lat), pos_lat(nv * lat), x(img);
        {
            std::vector<float> hostimg(img);
            for (std::size_t k = 0; k < img; ++k) hostimg[k] = (float(double(refimg.u8[k]) / 255.0) - 0.5f) * 2.0f;
            x.upload(hostimg);
            models->vae->encode(x.data(), 1, res, res, ref_lat.data());
            const Npy nh = ReadNpy(ref / "normal_half.npy"), ph = ReadNpy(ref / "position_half.npy");
            for (int i = 0; i < nv; ++i) {
                for (int which_map = 0; which_map < 2; ++which_map) {
                    const Npy& src = which_map ? ph : nh;
                    std::vector<float> v(src.v.begin() + i * img, src.v.begin() + (i + 1) * img);
                    v = ToNhwc(v, 1, 3, std::size_t(res) * res);
                    for (auto& t : v) t = (t - 0.5f) * 2.0f;
                    x.upload(v);
                    models->vae->encode(x.data(), 1, res, res, (which_map ? pos_lat : nrm_lat).data() + i * lat);
                }
            }
            {
                const auto rl = ToNhwcD(ReadNpy(ref / "ref_latents.npy"), 4, std::size_t(h) * h);
                Compare("ref latents (image 0)", ref_lat.download(), std::vector<double>(rl.begin(), rl.begin() + lat), 3e-3);
            }
            Compare("normal embeds", nrm_lat.download(), ToNhwcD(ReadNpy(ref / "embeds_normal.npy"), 4, std::size_t(h) * h), 3e-3);
            Compare("position embeds", pos_lat.download(), ToNhwcD(ReadNpy(ref / "embeds_position.npy"), 4, std::size_t(h) * h), 3e-3);
        }
        // DINOv2
        hipops::F32 dino(257 * 1536);
        {
            const Npy px = ReadNpy(ref / "dino_pixels.npy");
            t0 = Now();
            models->dino->encode(F(px), dino.data());
            hipops::synchronize();
            const double dt = Now() - t0;
            Compare("DINOv2 giant hidden states [257, 1536]", dino.download(), ReadNpy(ref / "dino_hidden.npy").v, 3e-3);
            Log("  (DINOv2 giant: " + std::to_string(dt) + " s)");
        }
        // UNet: reference stream + conditions from the reference's dumps (identical inputs)
        {
            hipops::F32 rl, nl, pl, dh;
            {
                auto all = ToNhwc(F(ReadNpy(ref / "ref_latents.npy")), ReadNpy(ref / "ref_latents.npy").shape[0], 4, std::size_t(h) * h);
                all.resize(std::size_t(n_ref) * lat);
                rl.upload(all);
            }
            nl.upload(ToNhwc(F(ReadNpy(ref / "embeds_normal.npy")), nv, 4, std::size_t(h) * h));
            pl.upload(ToNhwc(F(ReadNpy(ref / "embeds_position.npy")), nv, 4, std::size_t(h) * h));
            dh.upload(F(ReadNpy(ref / "dino_hidden.npy")));
            std::vector<std::vector<float>> rc(4), rs(4);
            const auto vox = p::voxel_indices(pm);
            for (int l = 0; l < 4; ++l) p::rope_tables(vox[l], (h >> l) * 8, &rc[l], &rs[l]);
            t0 = Now();
            models->unet->set_reference(rl.data(), n_ref, h, h);
            models->unet->set_conditions(nl.data(), pl.data(), nv, h, h, dh.data(), 257, rc, rs);
            hipops::synchronize();
            Log("  (reference UNet + conditions: " + std::to_string(Now() - t0) + " s)");
            peak();
            for (const char* name : {"down_0_0_0", "mid_0_0", "up_3_2_0"}) {
                const auto& cf = models->unet->reference_features();
                auto it = cf.find(name);
                if (it == cf.end()) {
                    Expect(false, std::string("missing reference feature ") + name);
                    continue;
                }
                Compare(std::string("reference UNet features ") + name, it->second.download(),
                        ReadNpy(ref / (std::string("cond_embed_") + name + ".npy")).v, 5e-3);
            }
            const Npy dp = ReadNpy(ref / "dino_proj.npy");   // [3, 1028, 1024]
            const std::size_t per = dp.count() / 3;
            Compare("DINO projection (zero / real)", models->unet->dino_proj().download(),
                    std::vector<double>(dp.v.begin() + per, dp.v.end()), 3e-3);
            if (which == "bench") {
                // timing: two UNet calls (the first tunes the GEMM shapes), then one profiled call
                const Npy uin = ReadNpy(ref / "unet_in_0.npy");
                std::vector<float> l0(uin.v.begin(), uin.v.begin() + 2 * nv * lat);
                l0 = ToNhwc(l0, 2 * nv, 4, std::size_t(h) * h);
                hipops::F32 dl, out(3 * 2 * nv * lat);
                dl.upload(l0);
                for (int k = 0; k < 2; ++k) {
                    t0 = Now();
                    models->unet->forward(dl.data(), 999.f, out.data());
                    hipops::synchronize();
                    Log("UNet call " + std::to_string(k + 1) + ": " + std::to_string(Now() - t0) + " s");
                }
                hipops::profile_enable(true);
                t0 = Now();
                models->unet->forward(dl.data(), 999.f, out.data());
                hipops::synchronize();
                Log("profiled UNet call: " + std::to_string(Now() - t0) + " s");
                hipops::profile_enable(false);
                for (const auto& l : hipops::profile_take()) {
                    std::ostringstream o;
                    o << std::fixed << std::setprecision(3) << "  " << l.seconds << " s  " << l.count << "x  " << l.name;
                    Log(o.str());
                }
                return 0;
            }
            // one UNet call (step 0)
            const Npy uin = ReadNpy(ref / "unet_in_0.npy");   // [3, 2, nv, 4, h, h]
            std::vector<float> l0(uin.v.begin(), uin.v.begin() + 2 * nv * lat);
            l0 = ToNhwc(l0, 2 * nv, 4, std::size_t(h) * h);
            hipops::F32 dl, out(3 * 2 * nv * lat);
            dl.upload(l0);
            const Npy ts = ReadNpy(ref / "timesteps.npy");
            t0 = Now();
            models->unet->forward(dl.data(), float(ts.v[0]), out.data());
            hipops::synchronize();
            const double dt = Now() - t0;
            peak();
            Compare("UNet output step 0 [36, 4, h, w] (uncond / ref / full)", out.download(),
                    ToNhwcD(ReadNpy(ref / "unet_out_0.npy"), 4, std::size_t(h) * h), 1e-2);
            Log("  (one UNet call, CFG batch of " + std::to_string(6 * nv) + ": " + std::to_string(dt) + " s)");
            // scheduler timesteps
            p::UniPC sch(int(ts.count()));
            std::size_t tdiff = 0;
            for (std::size_t i = 0; i < ts.count(); ++i) tdiff += sch.timesteps[i] != int(ts.v[i]);
            Log("UniPC timesteps: " + std::to_string(tdiff) + " differ");
            Expect(tdiff == 0, "UniPC timesteps");
            // whole denoising from the same initial latents (pipeline's loop through paint_glb is too
            // coarse here: run the loop like pipeline.cpp)
            const Npy init = ReadNpy(ref / "init_latents.npy");
            const Npy steps_ref = ReadNpy(ref / "step_latents.npy");   // [steps, 2nv, 4, h, h]
            const std::size_t nlat = 2 * nv * lat;
            hipops::F32 latents, raw(3 * nlat), eps(nlat), m_this(nlat), m_prev(nlat), m_prev2(nlat), last(nlat), xn(nlat);
            latents.upload(ToNhwc(F(init), 2 * nv, 4, std::size_t(h) * h));
            p::UniPC sched(int(ts.count()));
            namespace g = gufo::hy3dpaint::gpu;
            t0 = Now();
            for (int i = 0; i < int(ts.count()); ++i) {
                models->unet->forward(latents.data(), float(sched.timesteps[i]), raw.data());
                g::guidance3(raw.data(), raw.data() + nlat, raw.data() + 2 * nlat, 3.f, nlat, eps.data());
                const auto s = sched.step(i);
                g::copy(m_this.data(), latents.data(), nlat);
                g::scale(m_this.data(), float(s.ca), nlat);
                g::add_scaled(m_this.data(), eps.data(), float(s.cb), nlat);
                if (s.has_corr) {
                    g::copy(xn.data(), last.data(), nlat);
                    g::scale(xn.data(), float(s.c_x), nlat);
                    g::add_scaled(xn.data(), m_prev.data(), float(s.c_m0 - s.c_dt), nlat);
                    g::add_scaled(xn.data(), m_this.data(), float(s.c_dt), nlat);
                    if (s.corr_order == 2) {
                        g::add_scaled(xn.data(), m_prev2.data(), float(s.c_d1 / s.c_r), nlat);
                        g::add_scaled(xn.data(), m_prev.data(), float(-s.c_d1 / s.c_r), nlat);
                    }
                    g::copy(latents.data(), xn.data(), nlat);
                }
                g::copy(last.data(), latents.data(), nlat);
                g::copy(xn.data(), latents.data(), nlat);
                g::scale(xn.data(), float(s.p_x), nlat);
                g::add_scaled(xn.data(), m_this.data(), float(s.p_m0), nlat);
                if (s.pred_order == 2) {
                    g::add_scaled(xn.data(), m_prev.data(), float(s.p_d1 / s.p_r), nlat);
                    g::add_scaled(xn.data(), m_this.data(), float(-s.p_d1 / s.p_r), nlat);
                }
                std::swap(m_prev2, m_prev);
                g::copy(m_prev.data(), m_this.data(), nlat);
                std::swap(latents, xn);
                const std::size_t per = steps_ref.count() / steps_ref.shape[0];
                std::vector<double> rs_(steps_ref.v.begin() + i * per, steps_ref.v.begin() + (i + 1) * per);
                if (i == 0 || i == 1 || i == 7 || i == int(ts.count()) - 1)
                    Compare("latents after step " + std::to_string(i + 1), latents.download(),
                            ToNhwcD2(rs_, 2 * nv, 4, std::size_t(h) * h), 5e-2);
            }
            hipops::synchronize();
            Log("  (15 steps: " + std::to_string(Now() - t0) + " s)");
            peak();
            // decode the reference's final latents (unit check) and compare the images
            hipops::F32 fl, dec(img);
            const std::size_t per_step = steps_ref.count() / steps_ref.shape[0];
            std::vector<double> last_ref(steps_ref.v.end() - per_step, steps_ref.v.end());
            fl.upload(ToNhwc(std::vector<float>(last_ref.begin(), last_ref.end()), 2 * nv, 4, std::size_t(h) * h));
            t0 = Now();
            models->vae->decode(fl.data(), 1, h, h, dec.data());
            hipops::synchronize();
            Log("  (VAE decode 1 view: " + std::to_string(Now() - t0) + " s)");
            peak();
            Compare("VAE decoder (reference latents, view 0)", dec.download(),
                    ToNhwcD(ReadNpy(ref / "vae_dec_check.npy"), 3, std::size_t(res) * res), 3e-3);
            // decoded images of the native denoising vs the reference's
            const Npy mv = ReadNpy(ref / "mv_images.npy");
            std::vector<std::uint8_t> mine;
            for (int i = 0; i < 2 * nv; ++i) {
                models->vae->decode(latents.data() + i * lat, 1, h, h, dec.data());
                const auto d = dec.download();
                for (std::size_t k = 0; k < img; ++k)
                    mine.push_back(std::uint8_t(std::nearbyint(std::min(1.f, std::max(0.f, d[k] / 2 + 0.5f)) * 255.f)));
            }
            CompareU8("multiview images after 15 steps (native denoising)", mine, mv.u8, 25);
            std::ofstream(ref / "native_mv_images.raw", std::ios::binary)
                .write(reinterpret_cast<const char*>(mine.data()), std::streamsize(mine.size()));
        }
        // RealESRGAN on the reference's multiview images
        if (models->esrgan) {
            const Npy mv = ReadNpy(ref / "mv_images.npy"), sr = ReadNpy(ref / "sr_images.npy"), sr16 = ReadNpy(ref / "sr_images_fp16.npy");
            hipops::F32 in(img), up(img * 16);
            std::vector<float> hostimg(img);
            for (int i = 0; i < 2; ++i) {
                const int v = i == 0 ? 0 : nv;
                for (std::size_t q = 0; q < std::size_t(res) * res; ++q)
                    for (int ch = 0; ch < 3; ++ch) hostimg[q * 3 + ch] = float(mv.u8[v * img + q * 3 + 2 - ch]) / 255.f;
                in.upload(hostimg);
                t0 = Now();
                models->esrgan->upscale(in.data(), res, res, up.data());
                hipops::synchronize();
                const double dt = Now() - t0;
                peak();
                const auto o4 = up.download();
                std::vector<std::uint8_t> hr(o4.size());
                for (std::size_t q = 0; q < std::size_t(4 * res) * 4 * res; ++q)
                    for (int ch = 0; ch < 3; ++ch)
                        hr[q * 3 + ch] = std::uint8_t(std::nearbyint(std::min(1.f, std::max(0.f, o4[q * 3 + 2 - ch])) * 255.f));
                CompareU8("RealESRGAN x4 view " + std::to_string(v) + " vs FP32 reference", hr, Slice(sr, v, img * 16), 40);
                CompareU8("RealESRGAN x4 view " + std::to_string(v) + " vs FP16 original", hr, Slice(sr16, v, img * 16), 35);
                Log("  (RealESRGAN 512 -> 2048: " + std::to_string(dt) + " s)");
            }
        }
        Log("GPU peak (beyond the loaded weights): " + std::to_string((free0 - free_min) >> 20) + " MiB");
    }
    if (cpu) {
        // bake + inpaint from the reference's upscaled views
        const Npy sr = ReadNpy(ref / "sr_images.npy");
        const std::size_t per = 2048 * 2048 * 3;
        std::vector<std::vector<float>> albedo(nv);
        for (int i = 0; i < nv; ++i) {
            albedo[i].resize(per);
            for (std::size_t k = 0; k < per; ++k) albedo[i][k] = float(double(sr.u8[i * per + k]) / 255.0);
        }
        std::vector<float> tex, cosm;
        t0 = Now();
        render.back_project(albedo[0], 2048, views[0], &tex, &cosm);
        Log("  (back projection view 0: " + std::to_string(Now() - t0) + " s)");
        Compare("back projection view 0 texture", tex, ReadNpy(ref / "bp0_texture.npy").v, 2e-2);
        Compare("back projection view 0 cos map", cosm, ReadNpy(ref / "bp0_cos.npy").v, 2e-2);
        std::vector<std::uint8_t> mask;
        t0 = Now();
        render.bake(albedo, 2048, views, &tex, &mask);
        Log("  (bake 6 views: " + std::to_string(Now() - t0) + " s)");
        Compare("baked albedo 4096", tex, ReadNpy(ref / "bake_albedo.npy").v, 2e-2);
        CompareU8("bake mask", mask, ReadNpy(ref / "bake_mask.npy").u8, 20);
        // inpaint from the REFERENCE bake (isolates the inpaint step)
        std::vector<float> rtex = F(ReadNpy(ref / "bake_albedo.npy"));
        const Npy rmask = ReadNpy(ref / "bake_mask.npy");
        std::vector<float> vt;
        std::vector<std::uint8_t> vm;
        t0 = Now();
        const auto fin = render.inpaint(rtex, rmask.u8, &vt, &vm);
        Log("  (inpaint 4096: " + std::to_string(Now() - t0) + " s)");
        std::ofstream(ref / "native_final_4k.raw", std::ios::binary).write(reinterpret_cast<const char*>(fin.data()), std::streamsize(fin.size()));
        Compare("vertex inpaint texture (reference bake in)", vt, ReadNpy(ref / "vinpaint_albedo.npy").v, 1e-6);
        CompareU8("vertex inpaint mask", vm, ReadNpy(ref / "vinpaint_mask.npy").u8, 99);
        CompareU8("final albedo 4096 after NS inpaint (reference bake in)", fin, ReadNpy(ref / "final_albedo_4k.npy").u8, 40);
        CompareU8("final albedo 2048 (half size)", p::half_size_u8(fin, 4096, 4096), ReadNpy(ref / "final_albedo.npy").u8, 40);
        // Canny alone on the reference's depth would need the depth dump; the back projection covers it.
    }
    Log(failures == 0 ? "PARITY OK" : "PARITY: " + std::to_string(failures) + " checks outside tolerance");
    return failures == 0 ? 0 : 2;
}

int Uv(const fs::path& glb, const fs::path& ref) {
    std::ifstream in(glb, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    gufo::unirig::GlbMeshes g;
    std::string err;
    if (!gufo::unirig::read_glb_meshes(bytes, &g, &err)) {
        Log(err);
        return 1;
    }
    std::vector<float> pos;
    for (auto& v : g.positions) pos.insert(pos.end(), v.begin(), v.end());
    std::vector<std::int32_t> faces;
    for (auto& f : g.faces) faces.insert(faces.end(), f.begin(), f.end());
    p::PaintMesh m;
    const double t0 = Now();
    if (!p::unwrap_uv(pos, faces, &m, &err)) {
        Log(err);
        return 1;
    }
    Log("native unwrap: " + std::to_string(g.positions.size()) + " -> " + std::to_string(m.pos.size() / 3) + " vertices, " +
        std::to_string(faces.size() / 3) + " faces, " + std::to_string(Now() - t0) + " s");
    // geometry: every triangle corner keeps its input position bit for bit
    std::size_t bad = 0;
    for (std::size_t f = 0; f < faces.size(); ++f)
        if (std::memcmp(&m.pos[std::size_t(m.faces[f]) * 3], &pos[std::size_t(faces[f]) * 3], 12) != 0) ++bad;
    Log("triangle corners with changed position: " + std::to_string(bad));
    Expect(bad == 0, "positions kept");
    if (fs::exists(ref / "mesh_uv.npy")) {
        const Npy ruv = ReadNpy(ref / "mesh_uv.npy");
        const Npy rf = ReadNpy(ref / "mesh_faces.npy");
        Log("reference (trimesh + python xatlas): " + std::to_string(ruv.shape[0]) + " vertices");
        std::size_t same = 0, n = std::min<std::size_t>(rf.v.size(), m.faces.size());
        double mx = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t a = std::size_t(m.faces[i]), b = std::size_t(rf.v[i]);
            if (b * 2 + 1 >= ruv.v.size()) continue;
            const double du = std::fabs(m.uv[a * 2] - ruv.v[b * 2]), dv = std::fabs(m.uv[a * 2 + 1] - ruv.v[b * 2 + 1]);
            mx = std::max(mx, std::max(du, dv));
            same += du < 1e-6 && dv < 1e-6;
        }
        Log("UV per triangle corner equal to the reference: " + std::to_string(same) + " of " + std::to_string(n) +
            ", max diff " + std::to_string(mx));
    }
    return failures ? 2 : 0;
}

std::vector<std::uint8_t> ReadFile(const fs::path& f) {
    std::ifstream in(f, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int Paint(int argc, char** argv) {
    const fs::path wdir = argv[2], glb = argv[3], outd = argv[4];
    fs::create_directories(outd);
    logf.open(outd / "paint.log");
    std::vector<p::Image8> refs;
    p::PaintOptions o;
    fs::path init_ref;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--views") o.max_views = std::stoi(argv[++i]);
        else if (a == "--res") o.view_size = std::stoi(argv[++i]);
        else if (a == "--seed") o.seed = std::stoull(argv[++i]);
        else if (a == "--steps") o.steps = std::stoi(argv[++i]);
        else if (a == "--first-only") o.all_references = false;
        else if (a == "--no-sr") o.super_resolution = false;
        else if (a == "--init") init_ref = argv[++i];
        else refs.push_back(ImageFromNpy(ReadNpy(a), 0));
    }
    std::string err;
    double t0 = Now();
    auto models = p::load_models(wdir, &err);
    if (!models) {
        Log("load: " + err);
        return 1;
    }
    const double tl = Now() - t0;
    Log("load models: " + std::to_string(tl) + " s, " + std::to_string(models->bytes() >> 20) + " MiB on the GPU");
    if (!o.super_resolution) models->esrgan.reset();
    if (!init_ref.empty()) {
        const Npy init = ReadNpy(init_ref / "init_latents.npy");
        const int h = o.view_size / 8;
        o.init_latents = ToNhwc(F(init), init.shape[0], 4, std::size_t(h) * h);
    }
    o.progress = [](const std::string& phase, int done, int) {
        static std::string last;
        if (phase != last) {
            std::cout << "  .. " << phase << " (" << done / 10 << " %)" << std::endl;
            last = phase;
        }
    };
    const auto bytes = ReadFile(glb);
    p::PaintResult r;
    t0 = Now();
    if (!p::paint_glb(*models, bytes, refs, o, &r, &err)) {
        Log("paint: " + err);
        return 1;
    }
    const double total = Now() - t0;
    std::ofstream(outd / "painted.glb", std::ios::binary).write(reinterpret_cast<const char*>(r.glb.data()), std::streamsize(r.glb.size()));
    std::string e2;
    gufo::trellis2::write_png_rgb(outd / "albedo.png", r.albedo.data(), r.texture_out, r.texture_out, &e2);
    if (!r.mr.empty()) gufo::trellis2::write_png_rgb(outd / "mr.png", r.mr.data(), r.texture_out, r.texture_out, &e2);
    if (!r.mv_images.empty()) {
        const int s = r.mv_images[0].w, n = int(r.mv_images.size()), cols = n / 2;
        std::vector<std::uint8_t> mos(std::size_t(cols) * s * 2 * s * 3);
        for (int i = 0; i < n; ++i) {
            const int gx = i % cols, gy = i / cols;
            for (int y = 0; y < s; ++y)
                std::memcpy(&mos[((std::size_t(gy) * s + y) * cols * s + std::size_t(gx) * s) * 3],
                            &r.mv_images[i].px[std::size_t(y) * s * 3], std::size_t(s) * 3);
        }
        gufo::trellis2::write_png_rgb(outd / "mv.png", mos.data(), cols * s, 2 * s, &e2);
    }
    std::ostringstream o2;
    o2 << std::fixed << std::setprecision(1) << "paint " << glb.filename().string() << ": " << r.vertices_in << " -> "
       << r.vertices_out << " vertices (UV seams), " << r.faces << " faces, " << r.views.size() << " views, " << refs.size()
       << " reference(s), " << r.texels << " texels\n  total " << total << " s: prepare " << r.seconds_prepare << ", render "
       << r.seconds_render << ", condition " << r.seconds_condition << ", diffusion " << r.seconds_diffusion << ", decode "
       << r.seconds_decode << ", upscale " << r.seconds_upscale << ", bake " << r.seconds_bake << ", inpaint "
       << r.seconds_inpaint << ", export " << r.seconds_export << "\n  GPU peak beyond weights " << (r.gpu_peak_bytes >> 20)
       << " MiB, weights " << (models->bytes() >> 20) << " MiB, GLB " << (r.glb.size() >> 10) << " KiB";
    Log(o2.str());
    // geometry check against the input
    gufo::unirig::GlbMeshes a, b;
    std::string e3;
    if (gufo::unirig::read_glb_meshes(bytes, &a, &e3) && gufo::unirig::read_glb_meshes(r.glb, &b, &e3)) {
        std::size_t bad = 0;
        const std::size_t nf = std::min(a.faces.size(), b.faces.size());
        for (std::size_t f = 0; f < nf; ++f)
            for (int k = 0; k < 3; ++k)
                if (std::memcmp(a.positions[a.faces[f][k]].data(), b.positions[b.faces[f][k]].data(), 12) != 0) ++bad;
        Log("geometry: " + std::to_string(a.faces.size()) + " / " + std::to_string(b.faces.size()) +
            " triangles, corners with a different position: " + std::to_string(bad));
        Expect(bad == 0 && a.faces.size() == b.faces.size(), "geometry unchanged");
    }
    return failures ? 2 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: see the file header\n";
        return 1;
    }
    const std::string mode = argv[1];
    if (mode == "parity" && argc >= 4) return Parity(argv[2], argv[3], argc >= 5 ? argv[4] : "all");
    if (mode == "uv" && argc >= 4) return Uv(argv[2], argv[3]);
    if (mode == "paint" && argc >= 6) return Paint(argc, argv);
    std::cerr << "bad arguments\n";
    return 1;
}
