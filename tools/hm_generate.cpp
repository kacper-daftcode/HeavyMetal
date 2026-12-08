#include "hm/cli_runners.hpp"

int main(int argc, char** argv) {
    return hm::run_generate_cli(argc, argv, argv[0]);
}
