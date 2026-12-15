// src/lora/read.cpp - which reader an adapter's path goes to; pickle files are refused by name and by content.
#include "basalt/lora/adapter.hpp"

#include "basalt/platform/file.hpp"
#include "common.hpp"
#include "readers.hpp"

#include <cstring>

namespace basalt::lora {

namespace {

bool ends_with(const std::string& s, const char* tail) {
    const size_t n = std::strlen(tail);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        const char c = s[s.size() - n + i];
        if ((c >= 'A' && c <= 'Z' ? (char) (c - 'A' + 'a') : c) != tail[i]) return false;
    }
    return true;
}

bool pickle_name(const std::string& s) {
    return ends_with(s, ".bin") || ends_with(s, ".pt") || ends_with(s, ".pth") || ends_with(s, ".ckpt") || ends_with(s, ".pkl") ||
           ends_with(s, ".pickle");
}

[[noreturn]] void pickle(const std::string& name) {
    detail::refuse(name + " is a pickle file, which can run code: use safetensors or GGUF");
}

std::string folder_of(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? "." : path.substr(0, cut);
}

}  // namespace

bool read(const std::string& path, const std::string& family, const Names& names, Adapter& out, std::string& err) {
    out = Adapter{};
    out.path = path;
    try {
        const Names::Family* fam = names.family(family);
        if (!fam) detail::refuse("no adapter names are known for the model family " + family);
        const std::string name = detail::base_name(path);
        uint64_t bytes = 0;
        if (platform::file_size(path, bytes)) {
            char magic[4] = {};
            if (bytes >= 4) {
                detail::Fd fd(path);
                detail::read_at(fd.get(), 0, magic, 4, name);
            }
            if (std::memcmp(magic, "GGUF", 4) == 0) {
                out.format = "gguf";
                detail::read_gguf(path, *fam, family, out);
            } else if (ends_with(name, ".safetensors")) {
                out.format = "peft";
                detail::read_peft(path, folder_of(path) + "/adapter_config.json", names, *fam, out);
            } else if (pickle_name(name) || (uint8_t) magic[0] == 0x80 || std::memcmp(magic, "PK\x03\x04", 4) == 0) {
                pickle(name);   // a pickle protocol 2+ stream, or torch.save's zip
            } else {
                detail::refuse(name + " is neither a GGUF file nor a PEFT adapter (adapter_model.safetensors)");
            }
        } else {
            std::vector<platform::DirFile> files;
            if (!platform::list_files(path, files)) detail::refuse("no such file: " + path);
            bool st = false;
            std::string pickled;
            for (const auto& f : files) {
                st |= f.name == "adapter_model.safetensors";
                if (f.name.rfind("adapter_model.", 0) == 0 && pickle_name(f.name)) pickled = f.name;
            }
            if (!st && !pickled.empty()) pickle(pickled);
            if (!st) detail::refuse("no adapter in " + path + ": it has no adapter_model.safetensors");
            out.format = "peft";
            detail::read_peft(path + "/adapter_model.safetensors", path + "/adapter_config.json", names, *fam, out);
        }
        if (out.pairs.empty() && out.asides.empty()) detail::refuse(name + " holds no matrix");
        return true;
    } catch (const detail::Refusal& r) {
        err = r.what();
    } catch (const std::exception& e) {
        err = "lora: " + detail::base_name(path) + ": " + detail::shown(e.what());
    }
    out = Adapter{};
    return false;
}

}  // namespace basalt::lora
