// Hunyuan3D-2.1 Paint: converted weights on the device (see weights.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/hy3dpaint/weights.hpp"

#include <stdexcept>

#include "src/models/gufo3d/tensor_file.hpp"

namespace gufo::hy3dpaint {

namespace {
bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}
}  // namespace

bool DeviceWeights::Load(const std::filesystem::path& file, const std::vector<std::string>& prefixes,
                         std::string* error) {
    models::gufo3d::TensorFile tf;
    if (!tf.Open(file, error)) return false;
    for (const char* key : {"unet_config", "scheduler", "vae_config", "dino_config", "format"}) meta_[key] = tf.Metadata(key);
    try {
        std::vector<float> buf, bias;
        std::vector<std::uint16_t> bits;
        for (const std::string& name : tf.Names()) {
            bool want = prefixes.empty();
            for (const auto& p : prefixes) want = want || name.rfind(p, 0) == 0;
            if (!want) continue;
            const auto sh = tf.Shape(name);
            shapes_[name] = sh;
            const bool linear = ends_with(name, ".weight") && sh.size() == 2 &&
                                name.find("learned_text_clip") == std::string::npos;
            if (linear) {
                // F16 bits straight to the device (convert.py writes linear / conv weights as F16)
                const std::string base = name.substr(0, name.size() - 7);
                bias.clear();
                if (tf.Has(base + ".bias") && !tf.ReadF32(base + ".bias", 0, &bias, error)) return false;
                auto l = std::make_unique<gpu::Linear>();
                if (tf.ReadF16Bits(name, &bits, nullptr)) {
                    l->in = static_cast<int>(sh[0]);
                    l->out = static_cast<int>(sh[1]);
                    l->half = true;
                    l->w16.upload(bits);
                    if (!bias.empty()) l->bias.upload(bias);
                } else {
                    if (!tf.ReadF32(name, 0, &buf, error)) return false;
                    hipops::make_linear(l.get(), buf, bias, static_cast<int>(sh[0]), static_cast<int>(sh[1]), true);
                }
                bytes_ += l->bytes();
                lins_[base] = std::move(l);
            } else {
                if (!tf.ReadF32(name, 0, &buf, error)) return false;
                auto v = std::make_unique<gpu::F32>();
                v->upload(buf);
                bytes_ += v->bytes();
                vecs_[name] = std::move(v);
            }
        }
    } catch (const std::exception& e) {
        if (error) *error = std::string("hy3dpaint weights ") + file.string() + ": " + e.what();
        return false;
    }
    return true;
}

const gpu::Linear& DeviceWeights::lin(const std::string& name) const {
    auto it = lins_.find(name);
    if (it == lins_.end()) throw std::runtime_error("hy3dpaint: missing weight " + name);
    return *it->second;
}

const float* DeviceWeights::vec(const std::string& name) const {
    auto it = vecs_.find(name);
    if (it == vecs_.end()) throw std::runtime_error("hy3dpaint: missing tensor " + name);
    return it->second->data();
}

std::vector<std::size_t> DeviceWeights::shape(const std::string& name) const {
    auto it = shapes_.find(name);
    return it == shapes_.end() ? std::vector<std::size_t>{} : it->second;
}

std::string DeviceWeights::metadata(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? std::string() : it->second;
}

}  // namespace gufo::hy3dpaint
