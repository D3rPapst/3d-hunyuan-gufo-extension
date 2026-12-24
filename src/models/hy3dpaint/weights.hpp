// Hunyuan3D-2.1 Paint: device copy of one converted safetensors file (tools/hy3dpaint/convert.py).
// Every 2D "*.weight" F16 tensor becomes a hipops::Linear ([in, out], F16, with "*.bias" when
// present); every other tensor an F32 device vector. Throws std::runtime_error on missing names.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/models/hy3dpaint/ops.hpp"

namespace gufo::hy3dpaint {

class DeviceWeights {
public:
    // prefixes: only names starting with one of them are uploaded (empty = all).
    bool Load(const std::filesystem::path& file, const std::vector<std::string>& prefixes, std::string* error);
    const gpu::Linear& lin(const std::string& name) const;   // name without ".weight"
    const float* vec(const std::string& name) const;         // full tensor name
    std::vector<std::size_t> shape(const std::string& name) const;
    bool has(const std::string& name) const { return vecs_.count(name) || lins_.count(name); }
    std::string metadata(const std::string& key) const;
    std::size_t bytes() const { return bytes_; }

private:
    std::map<std::string, std::unique_ptr<gpu::Linear>, std::less<>> lins_;
    std::map<std::string, std::unique_ptr<gpu::F32>, std::less<>> vecs_;
    std::map<std::string, std::vector<std::size_t>, std::less<>> shapes_;
    std::map<std::string, std::string, std::less<>> meta_;
    std::size_t bytes_ = 0;
};

}  // namespace gufo::hy3dpaint
