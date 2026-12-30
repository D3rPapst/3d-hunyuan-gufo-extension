// Hunyuan3D-2.1 Paint pipeline (see pipeline.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/hy3dpaint/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

#include "src/models/hy3dpaint/scheduler.hpp"
#include "src/models/trellis2/png.hpp"
#include "src/core/mesh/glb_scene.hpp"

namespace gufo::hy3dpaint {

namespace fs = std::filesystem;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float half_round(float f) {   // float -> fp16 -> float (round to nearest even)
    if (f == 0.f) return f;
    int e;
    std::frexp(std::fabs(f), &e);
    if (std::fabs(f) < 6.103515625e-05f) return std::nearbyint(f * 16777216.f) / 16777216.f;
    const float ulp = std::ldexp(1.f, e - 11);
    return std::nearbyint(f / ulp) * ulp;
}

struct Cancelled {};

}  // namespace

std::size_t PaintModels::bytes() const {
    return (vae ? vae->bytes() : 0) + (unet ? unet->bytes() : 0) + (dino ? dino->bytes() : 0) + (esrgan ? esrgan->bytes() : 0);
}

bool has_weights_dir(const fs::path& dir) {
    std::error_code ec;
    for (const char* f : {"hy3dpaint_unet.safetensors", "hy3dpaint_vae.safetensors", "hy3dpaint_dino.safetensors"})
        if (!fs::is_regular_file(dir / f, ec)) return false;
    return true;
}

std::unique_ptr<PaintModels> load_models(const fs::path& dir, std::string* error) {
    auto m = std::make_unique<PaintModels>();
    m->ctx = hipops::Context::Create(error);
    if (!m->ctx) return nullptr;
    m->vae = Vae::Create(dir / "hy3dpaint_vae.safetensors", m->ctx.get(), error);
    if (!m->vae) return nullptr;
    m->unet = Unet::Create(dir / "hy3dpaint_unet.safetensors", m->ctx.get(), error);
    if (!m->unet) return nullptr;
    m->dino = Dino::Create(dir / "hy3dpaint_dino.safetensors", m->ctx.get(), error);
    if (!m->dino) return nullptr;
    std::error_code ec;
    if (fs::is_regular_file(dir / "hy3dpaint_esrgan.safetensors", ec)) {
        m->esrgan = Esrgan::Create(dir / "hy3dpaint_esrgan.safetensors", m->ctx.get(), error);
        if (!m->esrgan) return nullptr;
    }
    return m;
}

std::vector<std::uint8_t> write_painted_glb(const PaintMesh& mesh, const std::vector<std::uint8_t>& albedo,
                                            const std::vector<std::uint8_t>* mr, int size) {
    const std::size_t V = mesh.pos.size() / 3, F = mesh.faces.size() / 3;
    // smooth normals over the input vertices (area weighted), copied to the seam duplicates
    std::int32_t nin = 0;
    for (auto x : mesh.xref) nin = std::max(nin, x + 1);
    std::vector<double> acc(std::size_t(nin) * 3, 0.0);
    for (std::size_t f = 0; f < F; ++f) {
        const float* a = &mesh.pos[std::size_t(mesh.faces[f * 3]) * 3];
        const float* b = &mesh.pos[std::size_t(mesh.faces[f * 3 + 1]) * 3];
        const float* c = &mesh.pos[std::size_t(mesh.faces[f * 3 + 2]) * 3];
        const double u[3] = {double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]};
        const double w[3] = {double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]};
        const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) acc[std::size_t(mesh.xref[mesh.faces[f * 3 + k]]) * 3 + j] += n[j];
    }
    std::vector<float> nrm(V * 3), uv(V * 2);
    float mn[3] = {INFINITY, INFINITY, INFINITY}, mx[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < V; ++i) {
        const double* a = &acc[std::size_t(mesh.xref[i]) * 3];
        const double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        for (int j = 0; j < 3; ++j) {
            nrm[i * 3 + j] = l > 0 ? float(a[j] / l) : (j == 1 ? 1.f : 0.f);
            mn[j] = std::min(mn[j], mesh.pos[i * 3 + j]);
            mx[j] = std::max(mx[j], mesh.pos[i * 3 + j]);
        }
        uv[i * 2] = mesh.uv[i * 2];
        uv[i * 2 + 1] = 1.0f - mesh.uv[i * 2 + 1];
    }
    const std::vector<std::uint8_t> png_a = trellis2::encode_png_rgb(albedo.data(), size, size);
    std::vector<std::uint8_t> png_m;
    if (mr) {
        // glTF metallicRoughness: G = roughness, B = metallic (hy3dpaint: mr channel 0 metallic, 1 roughness)
        std::vector<std::uint8_t> t(std::size_t(size) * size * 3);
        for (std::size_t p = 0; p < std::size_t(size) * size; ++p) {
            t[p * 3] = 255;
            t[p * 3 + 1] = (*mr)[p * 3 + 1];
            t[p * 3 + 2] = (*mr)[p * 3];
        }
        png_m = trellis2::encode_png_rgb(t.data(), size, size);
    }
    std::vector<std::uint8_t> bin;
    auto align4 = [&bin] {
        while (bin.size() % 4) bin.push_back(0);
    };
    auto put = [&](const void* p, std::size_t n) {
        const std::size_t off = bin.size();
        bin.insert(bin.end(), static_cast<const std::uint8_t*>(p), static_cast<const std::uint8_t*>(p) + n);
        align4();
        return off;
    };
    const std::size_t o_pos = put(mesh.pos.data(), V * 12), o_nrm = put(nrm.data(), V * 12), o_uv = put(uv.data(), V * 8);
    const std::size_t o_idx = put(mesh.faces.data(), F * 12);
    const std::size_t o_a = put(png_a.data(), png_a.size());
    const std::size_t o_m = mr ? put(png_m.data(), png_m.size()) : 0;
    char buf[4096];
    std::string j = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"gufo3d hy3dpaint\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
                    "\"nodes\":[{\"mesh\":0,\"name\":\"painted\"}],";
    std::snprintf(buf, sizeof buf,
                  "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3,"
                  "\"material\":0}]}],\"materials\":[{\"name\":\"hy3dpaint\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}%s}}],"
                  "\"textures\":[{\"source\":0,\"sampler\":0}%s],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987}],"
                  "\"images\":[{\"bufferView\":4,\"mimeType\":\"image/png\"}%s],",
                  mr ? ",\"metallicRoughnessTexture\":{\"index\":1},\"metallicFactor\":1,\"roughnessFactor\":1" : ",\"metallicFactor\":0",
                  mr ? ",{\"source\":1,\"sampler\":0}" : "", mr ? ",{\"bufferView\":5,\"mimeType\":\"image/png\"}" : "");
    j += buf;
    std::snprintf(buf, sizeof buf,
                  "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.9g,%.9g,%.9g],"
                  "\"max\":[%.9g,%.9g,%.9g]},{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
                  "{\"bufferView\":2,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC2\"},"
                  "{\"bufferView\":3,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}],",
                  V, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], V, V, F * 3);
    j += buf;
    std::snprintf(buf, sizeof buf,
                  "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}",
                  o_pos, V * 12, o_nrm, V * 12, o_uv, V * 8, o_idx, F * 12, o_a, png_a.size());
    j += buf;
    if (mr) {
        std::snprintf(buf, sizeof buf, ",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", o_m, png_m.size());
        j += buf;
    }
    std::snprintf(buf, sizeof buf, "],\"buffers\":[{\"byteLength\":%zu}]}", bin.size());
    j += buf;
    while (j.size() % 4) j.push_back(' ');
    std::vector<std::uint8_t> glb;
    auto u32 = [&glb](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) glb.push_back(std::uint8_t(v >> (8 * i)));
    };
    u32(0x46546C67);
    u32(2);
    u32(std::uint32_t(12 + 8 + j.size() + 8 + bin.size()));
    u32(std::uint32_t(j.size()));
    u32(0x4E4F534A);
    glb.insert(glb.end(), j.begin(), j.end());
    u32(std::uint32_t(bin.size()));
    u32(0x004E4942);
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

bool paint_glb(PaintModels& m, std::span<const std::uint8_t> glb, const std::vector<Image8>& refs, const PaintOptions& o,
               PaintResult* out, std::string* error) {
    auto check = [&] {
        if (o.cancel && o.cancel->load()) throw Cancelled{};
    };
    auto report = [&](const char* phase, int permille) {
        if (o.progress) o.progress(phase, permille, 1000);
    };
    try {
        if (refs.empty()) throw std::runtime_error("at least one reference image is needed");
        const double t0 = now();
        hipops::trim_cache();
        const std::size_t free0 = hipops::device_free_bytes();
        std::size_t free_min = free0;
        auto peak = [&] { free_min = std::min(free_min, hipops::device_free_bytes()); };
        report("prepare", 0);
        gufo::mesh::GlbMeshes in;
        if (!gufo::mesh::read_glb_meshes(glb, &in, error)) return false;
        std::vector<float> pos(in.positions.size() * 3);
        for (std::size_t i = 0; i < in.positions.size(); ++i)
            for (int k = 0; k < 3; ++k) pos[i * 3 + k] = in.positions[i][k];
        std::vector<std::int32_t> faces(in.faces.size() * 3);
        for (std::size_t f = 0; f < in.faces.size(); ++f)
            for (int k = 0; k < 3; ++k) faces[f * 3 + k] = in.faces[f][k];
        if (faces.empty()) throw std::runtime_error("the GLB has no triangles");
        PaintMesh mesh;
        if (!unwrap_uv(pos, faces, &mesh, error)) return false;
        out->vertices_in = in.positions.size();
        out->vertices_out = mesh.pos.size() / 3;
        out->faces = faces.size() / 3;
        Renderer render(mesh, o.render_size, o.texture_size);
        out->texels = render.texels();
        const double t1 = now();
        out->seconds_prepare = t1 - t0;
        check();
        // ---- views, maps ----
        report("render", 30);
        const std::vector<View> views = render.select_views(o.max_views);
        out->views = views;
        const int nv = int(views.size()), res = o.view_size, h = res / 8;
        std::vector<Image8> nmaps, pmaps;
        for (const View& v : views) {
            nmaps.push_back(pil_resize_bicubic(render.normal_map(v, o.render_size), res, res));
            pmaps.push_back(pil_resize_bicubic(render.position_map(v, o.render_size), res, res));
        }
        std::vector<Image8> styles;
        for (const Image8& r : refs) styles.push_back(prepare_reference(r, res));
        const double t2 = now();
        out->seconds_render = t2 - t1;
        check();
        // ---- conditions ----
        report("condition", 60);
        gpu::Context& c = *m.ctx;
        const std::size_t img = std::size_t(res) * res * 3, lat = std::size_t(h) * h * 4;
        const int n_ref = o.all_references ? int(styles.size()) : 1;
        gpu::F32 ref_lat(n_ref * lat), nrm_lat(nv * lat), pos_lat(nv * lat), x(img);
        std::vector<float> hostimg(img);
        for (int i = 0; i < n_ref; ++i) {
            for (std::size_t k = 0; k < img; ++k) hostimg[k] = (float(double(styles[i].px[k]) / 255.0) - 0.5f) * 2.0f;
            x.upload(hostimg);
            m.vae->encode(x.data(), 1, res, res, ref_lat.data() + i * lat);
        }
        for (int i = 0; i < nv; ++i) {
            for (std::size_t k = 0; k < img; ++k) hostimg[k] = (half_round(float(nmaps[i].px[k]) / 255.f) - 0.5f) * 2.0f;
            x.upload(hostimg);
            m.vae->encode(x.data(), 1, res, res, nrm_lat.data() + i * lat);
            for (std::size_t k = 0; k < img; ++k) hostimg[k] = (half_round(float(pmaps[i].px[k]) / 255.f) - 0.5f) * 2.0f;
            x.upload(hostimg);
            m.vae->encode(x.data(), 1, res, res, pos_lat.data() + i * lat);
        }
        peak();
        gpu::F32 dino(257 * 1536);
        m.dino->encode(dino_pixels(styles[0]), dino.data());
        const auto vox = voxel_indices(pmaps);
        std::vector<std::vector<float>> rc(4), rs(4);
        for (int l = 0; l < 4; ++l) rope_tables(vox[l], (h >> l) * 8, &rc[l], &rs[l]);
        m.unet->set_reference(ref_lat.data(), n_ref, h, h);
        m.unet->set_conditions(nrm_lat.data(), pos_lat.data(), nv, h, h, dino.data(), 257, rc, rs);
        peak();
        const double t3 = now();
        out->seconds_condition = t3 - t2;
        check();
        // ---- diffusion ----
        const std::size_t nlat = 2 * nv * lat;
        gpu::F32 latents(nlat);
        if (!o.init_latents.empty()) {
            if (o.init_latents.size() != nlat) throw std::runtime_error("init_latents size");
            latents.upload(o.init_latents);
        } else {
            std::mt19937_64 rng(o.seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> z(nlat);
            for (auto& v : z) v = nd(rng);
            latents.upload(z);
        }
        UniPC sched(o.steps);
        gpu::F32 raw(3 * nlat), eps(nlat), m_this(nlat), m_prev(nlat), m_prev2(nlat), last(nlat), xn(nlat);
        for (int i = 0; i < o.steps; ++i) {
            report("diffusion", 100 + 600 * i / o.steps);
            m.unet->forward(latents.data(), float(sched.timesteps[i]), raw.data());
            peak();
            gpu::guidance3(raw.data(), raw.data() + nlat, raw.data() + 2 * nlat, o.guidance, nlat, eps.data());
            const UniPC::Step s = sched.step(i);
            // x0 = alpha * sample - sigma * v
            gpu::copy(m_this.data(), latents.data(), nlat);
            gpu::scale(m_this.data(), float(s.ca), nlat);
            gpu::add_scaled(m_this.data(), eps.data(), float(s.cb), nlat);
            if (s.has_corr) {
                // sample = c_x * last + c_m0 * m_prev + c_d1 * (m_prev2 - m_prev) / r + c_dt * (m_this - m_prev)
                gpu::copy(xn.data(), last.data(), nlat);
                gpu::scale(xn.data(), float(s.c_x), nlat);
                gpu::add_scaled(xn.data(), m_prev.data(), float(s.c_m0 - s.c_dt), nlat);
                gpu::add_scaled(xn.data(), m_this.data(), float(s.c_dt), nlat);
                if (s.corr_order == 2) {
                    gpu::add_scaled(xn.data(), m_prev2.data(), float(s.c_d1 / s.c_r), nlat);
                    gpu::add_scaled(xn.data(), m_prev.data(), float(-s.c_d1 / s.c_r), nlat);
                }
                gpu::copy(latents.data(), xn.data(), nlat);
            }
            gpu::copy(last.data(), latents.data(), nlat);
            // predictor: x_next = p_x * sample + p_m0 * m_this + p_d1 * (m_prev - m_this) / r
            gpu::copy(xn.data(), latents.data(), nlat);
            gpu::scale(xn.data(), float(s.p_x), nlat);
            gpu::add_scaled(xn.data(), m_this.data(), float(s.p_m0), nlat);
            if (s.pred_order == 2) {
                gpu::add_scaled(xn.data(), m_prev.data(), float(s.p_d1 / s.p_r), nlat);
                gpu::add_scaled(xn.data(), m_this.data(), float(-s.p_d1 / s.p_r), nlat);
            }
            std::swap(m_prev2, m_prev);
            gpu::copy(m_prev.data(), m_this.data(), nlat);
            std::swap(latents, xn);
            check();
        }
        hipops::synchronize();
        const double t4 = now();
        out->seconds_diffusion = t4 - t3;
        // ---- decode ----
        report("decode", 700);
        out->mv_images.clear();
        gpu::F32 dec(img);
        std::vector<float> hd(img);
        const int n_out = o.pbr ? 2 * nv : nv;
        for (int i = 0; i < n_out; ++i) {
            m.vae->decode(latents.data() + i * lat, 1, h, h, dec.data());
            hd = dec.download(img);
            Image8 im{res, res, 3, std::vector<std::uint8_t>(img)};
            for (std::size_t k = 0; k < img; ++k) {
                const float v = std::min(1.f, std::max(0.f, hd[k] / 2 + 0.5f));
                im.px[k] = std::uint8_t(std::nearbyint(v * 255.f));
            }
            out->mv_images.push_back(std::move(im));
        }
        peak();
        const double t5 = now();
        out->seconds_decode = t5 - t4;
        check();
        // ---- upscale ----
        report("upscale", 760);
        const int R = o.render_size;
        std::vector<std::vector<float>> big(n_out);
        {
            gpu::F32 in(img), up(std::size_t(4 * res) * 4 * res * 3);
            for (int i = 0; i < n_out; ++i) {
                Image8 hr;
                if (m.esrgan) {
                    for (std::size_t p = 0; p < std::size_t(res) * res; ++p)
                        for (int ch = 0; ch < 3; ++ch) hostimg[p * 3 + ch] = float(out->mv_images[i].px[p * 3 + 2 - ch]) / 255.f;
                    in.upload(hostimg);
                    m.esrgan->upscale(in.data(), res, res, up.data());
                    const auto o4 = up.download();
                    hr = Image8{4 * res, 4 * res, 3, std::vector<std::uint8_t>(o4.size())};
                    for (std::size_t p = 0; p < std::size_t(4 * res) * 4 * res; ++p)
                        for (int ch = 0; ch < 3; ++ch) {
                            const float v = std::min(1.f, std::max(0.f, o4[p * 3 + 2 - ch]));
                            hr.px[p * 3 + ch] = std::uint8_t(std::nearbyint(v * 255.f));
                        }
                } else {
                    hr = out->mv_images[i];
                }
                if (hr.w != R) hr = pil_resize_bicubic(hr, R, R);
                big[i].resize(hr.px.size());
                for (std::size_t k = 0; k < hr.px.size(); ++k) big[i][k] = float(double(hr.px[k]) / 255.0);
                check();
            }
            peak();
        }
        const double t6 = now();
        out->seconds_upscale = t6 - t5;
        // ---- bake + inpaint ----
        report("bake", 820);
        const int T = o.texture_size;
        std::vector<float> tex;
        std::vector<std::uint8_t> mask;
        std::vector<std::vector<float>> albedo_views(big.begin(), big.begin() + nv);
        render.bake(albedo_views, R, views, &tex, &mask);
        double tb = now();
        report("inpaint", 880);
        std::size_t filled = 0;
        const std::vector<std::uint8_t> a4 = o.mesh_fill ? render.inpaint_mesh(tex, mask, &filled) : render.inpaint(tex, mask);
        out->unseen_texels = filled;
        double ti = now() - tb;
        out->seconds_bake = tb - t6;
        std::vector<std::uint8_t> mr4;
        if (o.pbr) {
            check();
            std::vector<std::vector<float>> mr_views(big.begin() + nv, big.end());
            const double b0 = now();
            render.bake(mr_views, R, views, &tex, &mask);
            const double b1 = now();
            out->seconds_bake += b1 - b0;
            mr4 = o.mesh_fill ? render.inpaint_mesh(tex, mask) : render.inpaint(tex, mask);
            ti += now() - b1;
        }
        out->seconds_inpaint = ti;
        // ---- export ----
        report("export", 960);
        const double te = now();
        out->texture_out = T / 2;
        out->albedo = half_size_u8(a4, T, T);
        if (o.pbr) out->mr = half_size_u8(mr4, T, T);
        out->glb = write_painted_glb(mesh, out->albedo, o.pbr ? &out->mr : nullptr, T / 2);
        out->seconds_export = now() - te;
        out->gpu_peak_bytes = free0 > free_min ? free0 - free_min : 0;
        report("done", 1000);
        (void)c;
        return true;
    } catch (const Cancelled&) {
        if (error) *error = "cancelled";
        return false;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Hunyuan3D Paint: ") + e.what();
        return false;
    }
}

}  // namespace gufo::hy3dpaint
