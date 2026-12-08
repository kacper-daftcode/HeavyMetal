#include "hm/serve_runner.hpp"

int main(int argc, char** argv) {
    return hm::run_serve_cli(argc, argv, argv[0]);
}
