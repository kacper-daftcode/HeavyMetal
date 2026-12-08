#pragma once

namespace hm {

// Shared CLI entry point for both `hm serve ...` and standalone `hm-serve ...`.
int run_serve_cli(int argc, char** argv, const char* prog_name);

} // namespace hm
