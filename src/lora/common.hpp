// src/lora/common.hpp - what the adapter readers share: the refusal, how a name from a file is shown, the value decoders.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::lora::detail {

/// A refusal: the whole sentence, starting "lora: ".
struct Refusal : std::runtime_error {
    explicit Refusal(const std::string& s) : std::runtime_error(s) {}
};

[[noreturn]] inline void refuse(const std::string& sentence) { throw Refusal("lora: " + sentence); }

/// A name taken from a file, as a message shows it: printable ASCII kept, every other byte as \xNN, at most 160 bytes.
std::string shown(const std::string& s);

/// The last component of a path (either separator).
std::string base_name(const std::string& path);

/// `n` values of a GGUF tensor type (F32 0, F16 1, Q8_0 8, BF16 30) or a safetensors dtype (F32, F16, BF16) as FP32, each
/// exactly; a value that is not finite is refused, naming `what`.
void decode(const uint8_t* src, int ggml_type, uint64_t n, float* dst, const std::string& what);
/// The GGUF type of a safetensors dtype the readers take (F32, F16, BF16), or -1.
int dtype_type(const std::string& dtype);
/// The bytes of `n` values of a GGUF type the readers take, 0 for another type or a count Q8_0 cannot hold.
uint64_t type_bytes(int ggml_type, uint64_t n);

/// Reads `n` bytes at `off` of the open descriptor into `dst`; a short file is refused, naming `file`.
void read_at(int fd, uint64_t off, void* dst, uint64_t n, const std::string& file);

/// An open file, closed on every path out.
class Fd {
public:
    explicit Fd(const std::string& path);
    ~Fd();
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    int get() const { return fd_; }

private:
    int fd_ = -1;
};

}  // namespace basalt::lora::detail
