#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_APP="${1:-${HM_BAR_OUT:-${REPO_ROOT}/build/HeavyMetalBar.app}}"
ARCH="$(uname -m)"

SRC_SWIFT="${SCRIPT_DIR}/HeavyMetalBar.swift"
SRC_PLIST="${SCRIPT_DIR}/Info.plist"
MACOS_DIR="${OUT_APP}/Contents/MacOS"
RESOURCES_DIR="${OUT_APP}/Contents/Resources"
BIN_PATH="${MACOS_DIR}/HeavyMetalBar"

if [[ ! -f "${SRC_SWIFT}" ]]; then
    echo "ERROR: Missing source file: ${SRC_SWIFT}" >&2
    exit 1
fi
if [[ ! -f "${SRC_PLIST}" ]]; then
    echo "ERROR: Missing Info.plist: ${SRC_PLIST}" >&2
    exit 1
fi

echo "[HeavyMetalBar] Building native macOS menu bar app (${ARCH})..."
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"
cp "${SRC_PLIST}" "${OUT_APP}/Contents/Info.plist"

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"

swiftc \
    -O \
    -parse-as-library \
    -target "${ARCH}-apple-macos15.0" \
    -sdk "${SDK_PATH}" \
    -framework AppKit \
    -framework SwiftUI \
    -framework Foundation \
    -framework Combine \
    "${SRC_SWIFT}" \
    -o "${BIN_PATH}"

chmod +x "${BIN_PATH}"

echo "[HeavyMetalBar] Signing ad-hoc bundle..."
codesign --force --deep --sign - "${OUT_APP}"

echo "[HeavyMetalBar] Built successfully: ${OUT_APP}"
echo "  Launch: open \"${OUT_APP}\""
