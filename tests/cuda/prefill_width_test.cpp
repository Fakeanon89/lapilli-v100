// prefill_width_test - a token's dense prompt product must not depend on how many rows share the launch (#132).
//
// The prompt path's non-MMQ dense products go through Gemm::f16 / Gemm::bf16, whose cuBLAS call takes the chunk's row
// count T as part of the problem shape.  CONTRIBUTING ("What every change must include", item 1) says a token's output
// must not depend on the batch or window width, so this test runs a chunk at the width the prompt path uses for a full
// window (512 rows), then runs the same token rows again in narrower batches (37, 64, 300, 511 rows, row r placed at
// (r + 7) % w as in the issue's measurement), and compares every FP32 value bit for bit.  It also runs the rows inside a
// wider batch (700 rows, rows 0..511 unchanged) because a prompt chunk can be wider than one window.  (Lapilli) Also in
// batches of 1 and 7 rows, and inside batches of 2500 and 9000 rows: each width class may run its own algorithm, which must
// give the pinned one's bits (a V100 reads a prompt in chunks of 1 to 32768 rows).
//
// Geometries are the model's dense prompt products (gemm.hpp's callers): ssm_out / attn_output 2560 x 6144,
// attn_k / attn_v 512 x 2560, attn_gate 6144 x 2560 and the shared expert's gate/up 640 x 2560, on random FP16 and
// BF16 weights and activations.  Exit 77 without a CUDA device.
//
// (Lapilli) Then the weights a product engine keeps from one product to the next (Gemm::keep_weights, kept_weights.hpp): two lanes'
// steps of products, Q8_0 and BF16 matrices mixed, against the same products with nothing kept, with room for a whole step and
// with too little; and rows known as FP16 images (Gemm::rows_at) against the same rows in BF16.
#include "basalt/core/diag.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/volta_card.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t WIDE = 512;    // the width the prompt path reads a full window with
constexpr int64_t NARROW[] = {1, 7, 37, 64, 300, 511};   // (Lapilli: 1 and 7)
constexpr int64_t WIDER[] = {700, 2500, 9000};   // chunks wider than the window (Lapilli: 2500 and 9000)
constexpr int64_t WIDEST = 9000;

// Deterministic values in [-1, 1), so every run of the test compares the same problem.
uint32_t rng = 12345u;
float next_value() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

uint16_t to_f16(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
}

uint16_t to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    return (uint16_t) (bits >> 16);   // truncation: any BF16 value is a valid input, exact rounding is not the point
}

struct Geometry {
    int64_t N, K;
    const char* name;
};

int failures = 0;

// Runs `batch_rows` rows placed as the callers of the product would, and compares the rows that also ran at WIDE.
// `w` is the device copy of the weights, as in the WIDE run: a card that cannot read pageable host memory (no HMM:
// Windows, or Volta) would otherwise fault in the product and compare zeros.
void check_width(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g, int64_t batch_rows,
                 const uint16_t* w, const std::vector<uint16_t>& wide_x,
                 const std::vector<float>& wide_y, uint16_t* x, float* y) {
    const int64_t N = g.N, K = g.K, ldy = N;
    // Narrow: row r of the wide problem sits at (r + 7) % batch_rows.  Wider: the first WIDE rows stay in place.
    std::vector<uint16_t> host_x((size_t) K * batch_rows);
    for (int64_t r = 0; r < batch_rows; r++) {
        const int64_t src = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        if (src >= WIDE) continue;
        std::memcpy(host_x.data() + (size_t) src * K, wide_x.data() + (size_t) r * K, (size_t) K * sizeof(uint16_t));
    }
    cudaMemcpy(x, host_x.data(), host_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, (size_t) ldy * batch_rows * sizeof(float));
    if (bf16) gemm.bf16_w(x, w, y, batch_rows, N, K, ldy);   // (Lapilli) the prompt path's entry: a V100's own kernels where they apply
    else gemm.f16(x, w, y, batch_rows, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();

    std::vector<float> got((size_t) ldy * batch_rows);
    cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    const int64_t rows = batch_rows <= WIDE ? batch_rows : WIDE;
    int64_t differing_rows = 0, differing_values = 0;
    double worst = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t dst = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        int64_t row_diff = 0;
        for (int64_t c = 0; c < N; c++) {
            const float a = wide_y[(size_t) r * ldy + (size_t) c];
            const float b = got[(size_t) dst * ldy + (size_t) c];
            if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                differing_values++;
                row_diff++;
                const double d = a > b ? (double) a - b : (double) b - a;
                if (d > worst) worst = d;
            }
        }
        if (row_diff) differing_rows++;
    }
    std::printf("  %-10s N=%lld K=%lld T=%lld vs %lld: differing rows %lld/%lld, values %lld/%lld, worst |diff| %.3g\n",
                g.name, (long long) N, (long long) K, (long long) WIDE, (long long) batch_rows,
                (long long) differing_rows, (long long) rows, (long long) differing_values,
                (long long) rows * N, worst);
    if (differing_values) failures++;
}

void run_geometry(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g) {
    const int64_t N = g.N, K = g.K, ldy = N;
    std::vector<uint16_t> weights((size_t) K * N), wide_x((size_t) K * WIDE);
    for (auto& v : weights) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());
    for (auto& v : wide_x) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());

    uint16_t* w = nullptr;
    uint16_t* x = nullptr;
    float* y = nullptr;
    cudaMalloc(&w, weights.size() * sizeof(uint16_t));
    cudaMalloc(&x, (size_t) K * WIDEST * sizeof(uint16_t));
    cudaMalloc(&y, (size_t) ldy * WIDEST * sizeof(float));
    cudaMemcpy(w, weights.data(), weights.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(x, wide_x.data(), wide_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cudaMemset(y, 0, (size_t) ldy * WIDE * sizeof(float));
    if (bf16) gemm.bf16_w(x, w, y, WIDE, N, K, ldy);
    else gemm.f16(x, w, y, WIDE, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();
    std::vector<float> wide_y((size_t) ldy * WIDE);
    cudaMemcpy(wide_y.data(), y, wide_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    uint64_t hash = 1469598103934665603ull;   // the wide product's bits, to compare two builds of a kernel
    for (float v : wide_y) { uint32_t u; std::memcpy(&u, &v, sizeof u); hash = (hash ^ u) * 1099511628211ull; }
    std::printf("  %-10s T=%lld product hash %016llx\n", g.name, (long long) WIDE, (unsigned long long) hash);
    for (int64_t rows : NARROW) check_width(gemm, bf16, g, rows, w, wide_x, wide_y, x, y);
    for (int64_t rows : WIDER) check_width(gemm, bf16, g, rows, w, wide_x, wide_y, x, y);

    cudaFree(w);
    cudaFree(x);
    cudaFree(y);
}

// A step's matrices, twice with the same rows (the second lane), three steps in a row, as a read asks for them.
void kept_weights() {
    struct Matrix {
        int64_t N, K;
        bool q8;
        void* w = nullptr;
    };
    std::vector<Matrix> m = {{640, 2560, true}, {640, 2560, true}, {2560, 640, true}, {1, 2560, false}, {4, 10240, false},
                             {10240, 2560, true}, {6144, 2560, true}, {48, 2560, false}, {2560, 6144, true}, {512, 2560, false}};
    for (Matrix& x : m) {
        std::vector<uint8_t> h(x.q8 ? (size_t) (x.N * x.K / 32 * 34) : (size_t) (x.N * x.K * 2));
        if (x.q8) {
            for (auto& b : h) b = (uint8_t) (next_value() * 127.0f);
            for (size_t b = 0; b < h.size(); b += 34) {
                const uint16_t s = to_f16(0.001f + 0.0005f * (next_value() + 1.0f));
                std::memcpy(h.data() + b, &s, 2);
            }
        } else {
            for (size_t i = 0; i < h.size(); i += 2) {
                const uint16_t v = to_bf16(next_value() * 0.1f);
                std::memcpy(h.data() + i, &v, 2);
            }
        }
        cudaMalloc(&x.w, h.size());
        cudaMemcpy(x.w, h.data(), h.size(), cudaMemcpyHostToDevice);
    }
    constexpr int64_t T = 100, most_k = 10240, most_n = 10240;
    std::vector<uint16_t> f((size_t) (2 * T * most_k)), b(f.size()), im(f.size());   // a lane's rows each
    for (size_t i = 0; i < f.size(); ++i) {
        const float v = next_value();
        f[i] = to_f16(v);
        b[i] = to_bf16(v);
        im[i] = basalt::kernels::f16_from_bf16(b[i]);
    }
    uint16_t *df = nullptr, *db = nullptr, *di = nullptr;
    float* y = nullptr;
    for (uint16_t** d : {&df, &db, &di}) cudaMalloc(d, f.size() * 2);
    cudaMalloc(&y, (size_t) (T * most_n) * 4);
    cudaMemcpy(df, f.data(), f.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(di, im.data(), im.size() * 2, cudaMemcpyHostToDevice);
    // every product's values, in the order of the steps; `images`: the BF16 rows come as their FP16 images
    const auto run = [&](int64_t room, bool keep, bool images, std::vector<float>& out) {
        basalt::prefill::Gemm g;
        std::string err;
        if (!g.init(nullptr, room, err)) {
            std::printf("kept weights: %s\n", err.c_str());
            ++failures;
            return;
        }
        images = images && g.takes_f16_rows(512 * 2560);
        out.clear();
        for (int step = 0; step < 3; ++step)
            for (int lane = 0; lane < 2; ++lane) {
                if (lane == 0) g.keep_weights(keep);
                const uint16_t* rows = (images ? di : db) + (size_t) (lane * T * most_k);
                g.rows_at(rows, images);
                for (size_t k = 0; k < m.size(); ++k) {
                    const Matrix& x = m[(k + (size_t) step) % m.size()];   // not the same order each step
                    if (x.q8) g.native(df + (size_t) (lane * T * most_k), 8, x.w, y, T, x.N, x.K);
                    else g.bf16(rows, (const uint16_t*) x.w, y, T, x.N, x.K);
                    cudaDeviceSynchronize();
                    const size_t at = out.size();
                    out.resize(at + (size_t) (T * x.N));
                    cudaMemcpy(out.data() + at, y, (size_t) (T * x.N) * 4, cudaMemcpyDeviceToHost);
                }
                g.rows_at(rows, false);
            }
    };
    std::vector<float> ref, got;
    run(32ll << 20, false, false, ref);
    struct Case { int64_t room; bool keep, images; const char* what; };
    for (const Case& c : {Case{80ll << 20, true, false, "room for a step"}, Case{32ll << 20, true, false, "too little room"},
                          Case{80ll << 20, true, true, "room for a step, rows as images"}, Case{32ll << 20, false, true, "nothing kept, rows as images"}}) {
        run(c.room, c.keep, c.images, got);
        size_t off = ref.size() == got.size() ? 0 : ref.size();
        for (size_t i = 0; off < ref.size() && i < got.size(); ++i) off += std::memcmp(&ref[i], &got[i], 4) != 0;
        std::printf("kept weights, %s: %zu of %zu values differ\n", c.what, off, ref.size());
        if (off != 0 || ref.empty()) ++failures;
    }
    for (Matrix& x : m) cudaFree(x.w);
    cudaFree(df);
    cudaFree(db);
    cudaFree(di);
    cudaFree(y);
}

}  // namespace

int main(int argc, char** argv) {
    basalt::core::diagnostics().exp["prefill_narrow"] = 2;   // the V100's own kernel at every width: the bits held here
    (void) argc;
    (void) argv;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }

    const Geometry geometries[] = {
        {2560, 6144, "ssm_out"}, {2560, 2560, "attn_kv"}, {6144, 2560, "attn_gate"}, {640, 2560, "shared_ff"},
        {256, 8192, "hc_down"}, {32, 2048, "gdn_gate"},   // the thin kernel's (N <= 256)
    };
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) {
        std::fprintf(stderr, "prefill width: %s\n", err.c_str());
        return 1;
    }
    for (bool bf16 : {false, true}) {
        std::printf("%s products\n", bf16 ? "BF16" : "FP16");
        for (const Geometry& g : geometries) {
            // (Lapilli) a V100 reads the thin matrices with its own kernel, on rows the engine writes as FP16 images:
            // narrow_product_v70_parity holds those to the same rule
            if (g.N <= 256 && basalt::volta::card()) continue;
            run_geometry(gemm, bf16, g);
        }
    }
    kept_weights();
    if (failures) {
        std::printf("prefill width: %d batch(es) differ from the %lld-row run\n", failures, (long long) WIDE);
        return 1;
    }
    std::printf("prefill width: every row matches the %lld-row run bit for bit\n", (long long) WIDE);
    return 0;
}
