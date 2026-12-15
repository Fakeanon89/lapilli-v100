// src/lora/readers.hpp - the two adapter formats, each read into an Adapter (read.cpp picks one).
#pragma once

#include "basalt/lora/adapter.hpp"

#include <string>

namespace basalt::lora::detail {

/// A PEFT adapter: `st` its adapter_model.safetensors, `config` its adapter_config.json.
void read_peft(const std::string& st, const std::string& config, const Names& names, const Names::Family& fam, Adapter& out);

/// A GGUF adapter (llama.cpp's convert_lora_to_gguf.py writes them) for the model family `family`.
void read_gguf(const std::string& path, const Names::Family& fam, const std::string& family, Adapter& out);

/// PEFT's pattern match (peft/utils/other.py, get_pattern_key: re.match(r"(.*\.)?(KEY)$", name)) for the keys it reads:
/// letters, digits, '_', '.' (any character, as in a regular expression), '\.' (a dot), a leading '^' and a trailing '$'.
/// False when `key` is outside that; `hit` then says nothing.
bool pattern_matches(const std::string& key, const std::string& name, bool& hit);

}  // namespace basalt::lora::detail
