#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${HM_PREFIX:-${HOME}/.local}"
APP_DEST="${HM_BAR_DEST:-${HOME}/Applications/HeavyMetalBar.app}"
BUILD_DIR="${HM_BUILD_DIR:-${REPO_ROOT}/build}"
RUN_TESTS="${HM_RUN_TESTS:-0}"
BUILD_BAR="${HM_BUILD_MENUBAR:-1}"

usage() {
    cat <<EOF
HeavyMetal macOS Installer

Usage: $0 [options]

Options:
  --prefix <dir>      Install prefix for CLI binaries (default: ~/.local)
  --app-dir <dir>     Install directory for HeavyMetalBar.app (default: ~/Applications)
  --no-bar            Skip building/installing HeavyMetalBar.app
  --test              Run the CTest verification suite after building
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            PREFIX="$2"
            shift 2
            ;;
        --app-dir)
            APP_DEST="${2%/}/HeavyMetalBar.app"
            shift 2
            ;;
        --no-bar)
            BUILD_BAR=0
            shift
            ;;
        --test)
            RUN_TESTS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

echo "==> Configuring HeavyMetal (Release) in ${BUILD_DIR}..."
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
echo "==> Building HeavyMetal with ${JOBS} parallel jobs..."
cmake --build "${BUILD_DIR}" -j "${JOBS}"

if [[ "${RUN_TESTS}" == "1" ]]; then
    echo "==> Running CTest suite..."
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

echo "==> Installing CLI binaries to ${PREFIX}..."
cmake --install "${BUILD_DIR}" --prefix "${PREFIX}"

if [[ "${BUILD_BAR}" == "1" ]]; then
    echo "==> Building and installing HeavyMetalBar.app to ${APP_DEST}..."
    mkdir -p "$(dirname "${APP_DEST}")"
    rm -rf "${APP_DEST}"
    bash "${REPO_ROOT}/macos/HeavyMetalBar/build_app.sh" "${APP_DEST}"
fi

echo ""
echo "HeavyMetal installed successfully!"
echo "  CLI binary : ${PREFIX}/bin/hm"
if [[ "${BUILD_BAR}" == "1" ]]; then
    echo "  Menu Bar   : ${APP_DEST}"
fi
echo ""
if [[ ":${PATH}:" != *":${PREFIX}/bin:"* ]]; then
    echo "Note: add ${PREFIX}/bin to your PATH:"
    echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
    echo ""
fi
echo "Next steps:"
echo "  hm doctor"
echo "  hm pull edge0                          # or: hm init --models-dir /path/to/models"
echo "  hm service install                     # run as macOS LaunchAgent (0 GB GPU in idle)"
echo "  hm bar                                 # open HeavyMetalBar in macOS Menu Bar"
