// include/basalt/lora/adapter.hpp - LoRA adapters: read from a GGUF file or a PEFT folder (adapter_config.json beside
// adapter_model.safetensors), checked, then fitted to the matrices a model lets them change.
//
// An adapter adds `scale x B (A x)` to the output of a matrix W of the model: A is rank x k, B is n x rank. Reading keeps
// the file's values exactly (FP32 holds F32, F16, BF16 and Q8_0 values without rounding); fitting puts every pair in the
// pack's order and on the pack's matrix; packing (pack.hpp) rounds them once to FP16 for the card.
//
// Nothing an adapter asks for is left out in silence: what cannot be applied whole is refused, with one sentence that
// names the tensor or the setting (every message starts with "lora: ").
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::lora {

/// The largest rank a pair may have, and the largest safetensors header read.
constexpr int kMaxRank = 512;
constexpr uint64_t kMaxHeaderBytes = 64ull << 20;

/// How a PEFT pair's rows or columns reach the pack's order. The pack stores the recurrence's value heads in another
/// order than the checkpoint (tools/convert/model_sections.py, gdn_block_source); a GGUF adapter is in the pack's order
/// already. Rows: the part after the q and k rows (VRows), all of them (ZRows), one per head (Heads); columns of A (VCols);
/// one part of the fused q|k|v projection (PartQ, PartK, PartV: the v part in the pack's head order).
enum class Order : uint8_t { Same, VRows, ZRows, VCols, Heads, PartQ, PartK, PartV };

/// One pair as read: `a` is rank x k, `b` is n x rank, both row-major and exactly the file's values.
struct Pair {
    std::string target;              ///< the pack's matrix, as GGUF names it ("blk.3.attn_output.weight", "output.weight")
    std::vector<std::string> split;  ///< the pack's matrices whose rows B holds one after the other, when the file fuses them
    Order order = Order::Same;
    int layer = -1;                  ///< N of blk.N, -1 outside the layers
    int rank = 0;
    int64_t k = 0, n = 0;
    float scale = 1.0f;              ///< alpha / rank, or the PEFT config's rule for this matrix (rsLoRA, alpha_pattern)
    std::vector<float> a, b;
    std::string from;                ///< the file's own name for the pair, for messages
    bool drafter = false;            ///< a matrix of the drafter's layer (MTP): left out, and said, where the model has none
};

/// A part of an adapter that no pack matrix holds: the routed experts, the vision tower. Refused when it is fitted
/// (the vision tower may be left out instead); its values are not read.
struct Aside {
    enum class Kind { Experts, Vision } kind;
    std::string name;                ///< the matrix as the file names it, without its layer
    int layer = -1;
};

struct Adapter {
    std::string path;
    std::string format;              ///< "gguf" or "peft"
    std::string arch;                ///< a GGUF's general.architecture; empty for PEFT
    uint64_t fingerprint = 0;        ///< FNV-1a 64 of what is applied: the GGUF header, or adapter_config.json and the
                                     ///< safetensors header, then the bytes of every pair read, in file order
    std::vector<Pair> pairs;
    std::vector<Aside> asides;
};

/// The names of data/lora/names.json: how each model family's adapters name its matrices.
class Names {
public:
    struct Entry {
        std::string gguf;                ///< the pack's name after blk.N. (layers) or the global name, without .weight
        Order order = Order::Same;
        std::vector<std::string> split;  ///< instead of `gguf`: the matrices a fused checkpoint matrix holds, in row order
    };
    struct Family {
        std::vector<std::string> archs;
        std::map<std::string, Entry> layer;                     ///< module after layers.N. -> entry (extra writings included)
        std::map<std::string, Entry> global;
        std::map<std::string, std::vector<std::string>> fused;  ///< GGUF fused name -> its parts, in row order
        std::map<std::string, std::string> rename;              ///< GGUF name llama.cpp writes -> the pack's
    };
    /// Reads the file. False with `err` when it cannot be read or is malformed.
    bool load(const std::string& path, std::string& err);
    const Family* family(const std::string& name) const;
    const std::vector<std::string>& roots() const { return roots_; }
    /// data/lora/names.json under the install root.
    static std::string shipped();

private:
    std::vector<std::string> roots_;
    std::map<std::string, Family> families_;
};

/// Reads and checks the adapter at `path`, for a model of `family` (the adapter registry's architecture, a family of
/// names.json). `path` is a .gguf file, a PEFT folder or its .safetensors file. False with one sentence in `err`.
bool read(const std::string& path, const std::string& family, const Names& names, Adapter& out, std::string& err);

/// A matrix a model lets adapters change: its GGUF name and its size as an adapter sees it, which is the checkpoint's
/// (a padded matrix of the pack, as Gemma 4's MLP, says its unpadded size here).
struct Site {
    std::string name;
    int64_t k = 0, n = 0;
};

/// What a model tells the fit about itself.
struct Model {
    std::string family;
    int layers = 0;
    std::vector<Site> sites;
    /// The recurrence's heads (zero without one): a PEFT pair's value heads are put in the pack's order with them.
    int gdn_k_heads = 0, gdn_v_heads = 0, gdn_k_dim = 0, gdn_v_dim = 0;
};

/// The bytes a placed pair takes on the card: A (its rank padded to 8, k values a row) and B (n rows of the padded rank)
/// in FP16, each rounded up to 256 bytes. The server sizes --lora-vram-mib with the same count, read from the files
/// (serve/api/lora.py); a model may take less (it stacks the A of the pairs that read the same rows).
constexpr uint64_t table_bytes(int64_t rank, int64_t k, int64_t n) {
    const uint64_t r8 = (uint64_t) (rank + 7) / 8 * 8;
    return (2 * r8 * (uint64_t) k + 255) / 256 * 256 + (2 * (uint64_t) n * r8 + 255) / 256 * 256;
}

/// The rows of all the scratches a model keeps for its adapters' kernels, at most: each holds kMixed x hr FP32 values
/// and a 20-byte mix a row (kernels/lora.hpp). The server counts this many (serve/api/lora.py SCRATCH_ROWS); a model
/// checks its own rows against it.
constexpr int kScratchRows = 4096;

/// A pair on a site: B's rows land on rows [row0, row0 + n) of the site's output, A reads all k of its inputs.
struct Table {
    std::string site;
    int64_t row0 = 0, n = 0, k = 0;
    int rank = 0;
    float scale = 1.0f;
    std::vector<float> a, b;   ///< in the pack's order
    std::string from;
};

struct Fitted {
    std::vector<Table> tables;          ///< in the adapter's order
    std::vector<std::string> notes;     ///< what was left out and why (the drafter's layer, the vision tower with text_only)
};

/// Fits `a` (read for `m.family`) to the model: every pair on its site, in the pack's order, a fused pair split; the sizes
/// checked; what the model cannot take refused. `text_only`: the vision tower's pairs are left out, and said in `notes`.
bool fit(const Adapter& a, const Model& m, bool text_only, Fitted& out, std::string& err);

/// FNV-1a 64, continued from `h`.
uint64_t fnv1a(const void* p, uint64_t n, uint64_t h = 1469598103934665603ull);

}  // namespace basalt::lora
