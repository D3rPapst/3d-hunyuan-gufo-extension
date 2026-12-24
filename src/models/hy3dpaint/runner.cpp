// Hunyuan3D-2.1 Paint: ObjektRunner on the HIP path (see runner.hpp, pipeline.hpp). All networks
// (~6 GB F16) stay loaded while the runner lives; one job at a time.
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/hy3dpaint/runner.hpp"

#include <cstdio>
#include <mutex>

#include "src/core/hip/ops.hpp"
#include "src/models/hy3dpaint/pipeline.hpp"

namespace gufo::hy3dpaint {
namespace {

class PaintRunner final : public triposg::ObjektRunner {
public:
    explicit PaintRunner(std::unique_ptr<PaintModels> m) : m_(std::move(m)) {}

    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (r.mesh_glb.empty()) {
            if (error) *error = "Hunyuan3D Paint needs a mesh (gufo.mesh / mesh, a GLB)";
            return false;
        }
        std::vector<Image8> refs;
        auto add = [&refs](const std::vector<std::uint8_t>& rgba, int w, int h) {
            if (!rgba.empty() && w > 0 && h > 0) refs.push_back(Image8{w, h, 4, rgba});
        };
        add(r.rgba, r.width, r.height);
        for (const auto& v : r.more_views) add(v.rgba, v.width, v.height);
        if (refs.empty()) {
            if (error) *error = "Hunyuan3D Paint needs at least one reference image";
            return false;
        }
        PaintOptions o;
        o.seed = r.seed;
        o.steps = r.steps > 0 ? r.steps : 15;
        o.guidance = r.guidance;
        o.max_views = r.paint_views;
        o.view_size = r.paint_view_size;
        o.super_resolution = r.paint_super_resolution;
        o.pbr = r.paint_pbr;
        o.all_references = r.paint_all_references;
        o.cancel = cancel;
        o.progress = [&progress](const std::string& phase, int done, int total) {
            if (progress) progress(phase, done, total);
        };
        PaintResult g;
        if (!o.super_resolution) {
            // run without the upscaler: hide it for this job
            auto keep = std::move(m_->esrgan);
            const bool ok = paint_glb(*m_, r.mesh_glb, refs, o, &g, error);
            m_->esrgan = std::move(keep);
            hipops::trim_cache();
            if (!ok) return false;
        } else {
            const bool ok = paint_glb(*m_, r.mesh_glb, refs, o, &g, error);
            hipops::trim_cache();
            if (!ok) return false;
        }
        out->glb = std::move(g.glb);
        out->vertices = g.vertices_out;
        out->faces = g.faces;
        out->resolution = o.view_size;
        out->seconds_encode = g.seconds_prepare + g.seconds_render + g.seconds_condition;
        out->seconds_denoise = g.seconds_diffusion;
        out->seconds_decode = g.seconds_decode + g.seconds_upscale;
        out->seconds_mesh = g.seconds_bake + g.seconds_inpaint + g.seconds_export;
        std::string views;
        for (std::size_t i = 0; i < g.views.size(); ++i) {
            char b[64];
            std::snprintf(b, sizeof b, "%s[%g,%g]", i ? "," : "", g.views[i].elev, g.views[i].azim);
            views += b;
        }
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      "{\"vertices_in\":%zu,\"vertices_out\":%zu,\"faces\":%zu,\"texels\":%zu,\"unseen_texels\":%zu,\"texture\":%d,\"references\":%zu,\"view_count\":%zu,\"view_size\":%d,"
                      "\"gpu_peak_bytes\":%zu,\"seconds\":{\"prepare\":%.2f,\"render\":%.2f,\"condition\":%.2f,\"diffusion\":%.2f,"
                      "\"decode\":%.2f,\"upscale\":%.2f,\"bake\":%.2f,\"inpaint\":%.2f,\"export\":%.2f},\"views\":[",
                      g.vertices_in, g.vertices_out, g.faces, g.texels, g.unseen_texels, g.texture_out, refs.size(), g.views.size(), o.view_size, g.gpu_peak_bytes,
                      g.seconds_prepare, g.seconds_render, g.seconds_condition, g.seconds_diffusion, g.seconds_decode,
                      g.seconds_upscale, g.seconds_bake, g.seconds_inpaint, g.seconds_export);
        out->extra_json = std::string(buf) + views + "]}";
        return true;
    }
    std::size_t weight_bytes() const override { return m_->bytes(); }
    int default_steps() const override { return 15; }
    float default_guidance() const override { return 3.f; }
    std::string capability_note() const override { return "paint"; }
    std::string attribution() const override { return "Hunyuan3D-2.1 Paint (Tencent Hunyuan), DINOv2 (Meta), Real-ESRGAN."; }
    std::vector<int> resolutions() const override { return {512, 768}; }
    int default_resolution() const override { return 512; }
    int max_views() const override { return 4; }
    bool needs_mesh() const override { return true; }
    bool whole_job_progress() const override { return true; }

private:
    std::unique_ptr<PaintModels> m_;
    std::mutex mutex_;
};

}  // namespace

bool has_weights(const std::filesystem::path& dir) { return gufo::hy3dpaint::has_weights_dir(dir); }

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error) {
    if (!has_weights(dir)) {
        if (error) *error = "not a converted Hunyuan3D Paint directory (hy3dpaint_*.safetensors): " + dir.string();
        return nullptr;
    }
    auto m = load_models(dir, error);
    if (!m) return nullptr;
    return std::make_unique<PaintRunner>(std::move(m));
}

}  // namespace gufo::hy3dpaint
