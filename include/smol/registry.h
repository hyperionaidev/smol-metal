// GGUF architecture inspection and backend factory registry.
#pragma once

#include "smol/arch.h"
#include <memory>
#include <string>
#include <vector>

namespace smol {

// Reads "general.architecture" from a GGUF file header without loading tensors.
bool detect_gguf_arch(const std::string & gguf_path, std::string & out_arch, std::string & err);

// Creates the matching ArchBackend for a given GGUF architecture string.
std::unique_ptr<ArchBackend> create_backend_for_arch(const std::string & arch, std::string & err);

// Returns list of supported architecture identifiers.
std::vector<std::string> supported_archs();

} // namespace smol
