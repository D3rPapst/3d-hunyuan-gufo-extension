// Hunyuan3D-2.1 image preprocessing against degenerate request images: visible areas that are
// very thin in either direction, a single visible pixel, an empty and a full alpha plane, images
// that are very long in one direction, and the resize functions with empty source or target sizes.
// The first case is the one that used to write past an empty buffer: 1000 x 1000, two full visible
// rows -> bounding box 999 x 1 (exclusive max) -> target size 850 x 0.
// AI-assisted (Claude Code), 2026-12-24.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/hunyuan3d/preprocess.hpp"

namespace hy = gufo::hunyuan3d;

namespace {

int failures = 0;
void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n';
    if (!c) ++failures;
}

// Transparent image with the rectangle [x0, x1) x [y0, y1) opaque red.
std::vector<std::uint8_t> Image(int w, int h, int x0, int y0, int x1, int y1) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4, 0);
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            std::uint8_t* p = px.data() + (static_cast<std::size_t>(y) * w + x) * 4;
            p[0] = 200; p[1] = 10; p[2] = 10; p[3] = 255;
        }
    return px;
}

bool Contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

// The complete result of an accepted image: all three buffers have their full size, the values
// are finite and something other than the white background is in the recentred square.
bool Complete(const hy::Preprocessed& pre, int size) {
    if (pre.recentered_size != size || pre.recentered.size() != static_cast<std::size_t>(size) * size * 3) return false;
    if (pre.rgb512.size() != 512u * 512 * 3 || pre.pixels.size() != 3u * 518 * 518) return false;
    for (float v : pre.pixels)
        if (!std::isfinite(v)) return false;
    for (std::size_t i = 0; i < pre.recentered.size(); i += 3)
        if (pre.recentered[i] != 255 || pre.recentered[i + 1] != 255) return true;
    return false;
}

void ReportedCase() {
    // 1000 x 1000, rows 500 and 501 fully visible: h = 1, w = 999, scale = 850 / 999,
    // h2 = int(0.85) = 0, w2 = 850.
    const std::vector<std::uint8_t> wide = Image(1000, 1000, 0, 500, 1000, 502);
    hy::Preprocessed pre;
    std::string error;
    const bool ok = hy::preprocess_rgba(wide.data(), 1000, 1000, &pre, &error);
    Expect(!ok && Contains(error, "too thin") && Contains(error, "850 x 0"), "two full rows of 1000 x 1000 rejected: " + error);
    // The same shape upright: columns 500 and 501 -> w2 = 0, h2 = 850.
    const std::vector<std::uint8_t> tall = Image(1000, 1000, 500, 0, 502, 1000);
    error.clear();
    const bool ok2 = hy::preprocess_rgba(tall.data(), 1000, 1000, &pre, &error);
    Expect(!ok2 && Contains(error, "too thin") && Contains(error, "0 x 850"), "two full columns of 1000 x 1000 rejected: " + error);
}

void ThinShapes() {
    // Bands of 2 .. 9 rows / columns over the full side. The target size of the short side is
    // int((n - 1) * 850 / 999): 0 for n = 2, at least 1 from n = 3.
    for (int n = 2; n <= 9; ++n)
        for (int upright = 0; upright < 2; ++upright) {
            const std::vector<std::uint8_t> img =
                upright ? Image(1000, 1000, 400, 0, 400 + n, 1000) : Image(1000, 1000, 0, 400, 1000, 400 + n);
            hy::Preprocessed pre;
            std::string error;
            const bool ok = hy::preprocess_rgba(img.data(), 1000, 1000, &pre, &error);
            const int target = static_cast<int>((n - 1) * (850.0 / 999.0));
            const std::string name = std::string(upright ? "upright" : "flat") + " band of " + std::to_string(n) + " pixels";
            if (target == 0)
                Expect(!ok && !error.empty(), name + " rejected");
            else
                Expect(ok && Complete(pre, 1000), name + " accepted, target " + std::to_string(target) + " " + error);
        }
    // Thin and short of the full side, in a non-square image.
    const std::vector<std::uint8_t> a = Image(640, 48, 10, 20, 630, 22);
    hy::Preprocessed pre;
    std::string error;
    Expect(!hy::preprocess_rgba(a.data(), 640, 48, &pre, &error) && Contains(error, "too thin"), "619 x 1 box in 640 x 48 rejected");
    const std::vector<std::uint8_t> b = Image(48, 640, 20, 10, 22, 630);
    Expect(!hy::preprocess_rgba(b.data(), 48, 640, &pre, &error) && Contains(error, "too thin"), "1 x 619 box in 48 x 640 rejected");
}

void SmallAndFull() {
    hy::Preprocessed pre;
    std::string error;
    // One visible pixel: the reference's box has height and width 0 ("input image is empty").
    const std::vector<std::uint8_t> one = Image(64, 64, 30, 30, 31, 31);
    Expect(!hy::preprocess_rgba(one.data(), 64, 64, &pre, &error) && Contains(error, "empty"), "one visible pixel rejected");
    // One visible row or column of several pixels: one side of the box is 0.
    const std::vector<std::uint8_t> row = Image(64, 64, 10, 30, 50, 31);
    Expect(!hy::preprocess_rgba(row.data(), 64, 64, &pre, &error), "one visible row rejected");
    const std::vector<std::uint8_t> col = Image(64, 64, 30, 10, 31, 50);
    Expect(!hy::preprocess_rgba(col.data(), 64, 64, &pre, &error), "one visible column rejected");
    // 2 x 2 visible pixels: box 1 x 1, enlarged to 54 x 54.
    const std::vector<std::uint8_t> two = Image(64, 64, 30, 30, 32, 32);
    error.clear();
    Expect(hy::preprocess_rgba(two.data(), 64, 64, &pre, &error) && Complete(pre, 64) && pre.bbox[2] == 1 && pre.bbox[3] == 1,
           "2 x 2 visible pixels accepted " + error);
    // Nothing visible.
    const std::vector<std::uint8_t> none(64 * 48 * 4, 0);
    Expect(!hy::preprocess_rgba(none.data(), 64, 48, &pre, &error) && Contains(error, "empty"), "empty alpha plane rejected");
    // Everything visible.
    const std::vector<std::uint8_t> full = Image(64, 48, 0, 0, 64, 48);
    error.clear();
    Expect(hy::preprocess_rgba(full.data(), 64, 48, &pre, &error) && Complete(pre, 64) && pre.bbox[0] == 0 && pre.bbox[1] == 0 &&
               pre.bbox[2] == 63 && pre.bbox[3] == 47,
           "full alpha plane accepted " + error);
    // The smallest images.
    const std::vector<std::uint8_t> px1 = Image(1, 1, 0, 0, 1, 1);
    Expect(!hy::preprocess_rgba(px1.data(), 1, 1, &pre, &error), "1 x 1 image rejected");
    const std::vector<std::uint8_t> px2 = Image(2, 2, 0, 0, 2, 2);
    error.clear();
    Expect(hy::preprocess_rgba(px2.data(), 2, 2, &pre, &error) && Complete(pre, 2), "2 x 2 image accepted " + error);
    const std::vector<std::uint8_t> line = Image(300, 1, 0, 0, 300, 1);
    Expect(!hy::preprocess_rgba(line.data(), 300, 1, &pre, &error), "300 x 1 image rejected");
    // Missing arguments.
    Expect(!hy::preprocess_rgba(nullptr, 8, 8, &pre, &error) && !hy::preprocess_rgba(full.data(), 0, 48, &pre, &error) &&
               !hy::preprocess_rgba(full.data(), 64, -1, &pre, &error) && !hy::preprocess_rgba(full.data(), 64, 48, nullptr, &error),
           "null image, null result and non-positive sizes rejected");
    Expect(!hy::preprocess_rgba(none.data(), 64, 48, &pre, nullptr), "no error string wanted: still rejected");
}

void LongImages() {
    hy::Preprocessed pre;
    std::string error;
    // The recentred square would have 20000 x 20000 pixels (1.2 GB) for 80 000 input pixels.
    const std::vector<std::uint8_t> wide = Image(20000, 4, 0, 0, 20000, 4);
    const bool wide_ok = hy::preprocess_rgba(wide.data(), 20000, 4, &pre, &error);
    Expect(!wide_ok && Contains(error, "too large"), "20000 x 4 rejected: " + error);
    const std::vector<std::uint8_t> tall = Image(4, 20000, 0, 0, 4, 20000);
    Expect(!hy::preprocess_rgba(tall.data(), 4, 20000, &pre, &error) && Contains(error, "too large"), "4 x 20000 rejected");
    Expect(hy::kMaxImageSide == 16384, "longest side 16384");
    // A long image below the limit with a thick enough band.
    const std::vector<std::uint8_t> ok = Image(2000, 40, 0, 0, 2000, 40);
    error.clear();
    Expect(hy::preprocess_rgba(ok.data(), 2000, 40, &pre, &error) && Complete(pre, 2000), "2000 x 40 accepted " + error);
}

void ResizeFunctions() {
    const std::vector<std::uint8_t> src(999 * 2 * 4, 77);
    // The call the reported image led to: 999 x 1 RGBA to 850 x 0.
    Expect(hy::resize_area_u8(src.data(), 999, 1, 4, 850, 0).empty(), "INTER_AREA to 850 x 0 is empty");
    Expect(hy::resize_area_u8(src.data(), 1, 999, 4, 0, 850).empty(), "INTER_AREA to 0 x 850 is empty");
    Expect(hy::resize_area_u8(src.data(), 999, 2, 4, -3, 5).empty() && hy::resize_area_u8(src.data(), 999, 2, 4, 5, -3).empty(),
           "INTER_AREA to a negative size is empty");
    Expect(hy::resize_area_u8(src.data(), 0, 2, 4, 5, 5).empty() && hy::resize_area_u8(src.data(), 999, 0, 4, 5, 5).empty() &&
               hy::resize_area_u8(src.data(), 999, 2, 0, 5, 5).empty() && hy::resize_area_u8(nullptr, 999, 2, 4, 5, 5).empty(),
           "INTER_AREA from an empty source is empty");
    Expect(hy::resize_cubic_u8(src.data(), 999, 2, 4, 0, 5).empty() && hy::resize_cubic_u8(src.data(), 999, 2, 4, 5, 0).empty() &&
               hy::resize_cubic_u8(src.data(), 999, 0, 4, 5, 5).empty() && hy::resize_cubic_u8(nullptr, 999, 2, 4, 5, 5).empty(),
           "INTER_CUBIC with an empty source or target is empty");
    const std::vector<float> plane(3 * 8 * 8, 0.5f);
    Expect(hy::resize_bilinear_aa(plane.data(), 3, 8, 8, 0, 9).empty() && hy::resize_bilinear_aa(plane.data(), 3, 8, 8, 9, 0).empty() &&
               hy::resize_bilinear_aa(plane.data(), 0, 8, 8, 9, 9).empty() && hy::resize_bilinear_aa(nullptr, 3, 8, 8, 9, 9).empty(),
           "bilinear AA with an empty source or target is empty");
    // The thinnest sizes that have a result, both ways: one row / column out, constant in = constant out.
    bool ok = true;
    for (const auto& r : {hy::resize_area_u8(src.data(), 999, 2, 4, 850, 1), hy::resize_area_u8(src.data(), 2, 999, 4, 1, 850),
                          hy::resize_area_u8(src.data(), 999, 1, 4, 1200, 1), hy::resize_area_u8(src.data(), 1, 999, 4, 1, 1200),
                          hy::resize_area_u8(src.data(), 999, 2, 4, 1, 1), hy::resize_area_u8(src.data(), 1, 1, 4, 1, 1)}) {
        ok = ok && !r.empty();
        for (std::uint8_t v : r) ok = ok && v == 77;
    }
    Expect(ok && hy::resize_area_u8(src.data(), 999, 2, 4, 850, 1).size() == 850u * 4 &&
               hy::resize_area_u8(src.data(), 2, 999, 4, 1, 850).size() == 850u * 4,
           "INTER_AREA to one row / one column keeps a constant image");
}

}  // namespace

int main() {
    std::cout << "hunyuan3d preprocess: reported case\n";
    ReportedCase();
    std::cout << "hunyuan3d preprocess: thin shapes\n";
    ThinShapes();
    std::cout << "hunyuan3d preprocess: small, empty and full\n";
    SmallAndFull();
    std::cout << "hunyuan3d preprocess: long images\n";
    LongImages();
    std::cout << "hunyuan3d preprocess: resize functions\n";
    ResizeFunctions();
    std::cout << (failures ? "FAILED " : "passed ") << failures << '\n';
    return failures ? 1 : 0;
}
