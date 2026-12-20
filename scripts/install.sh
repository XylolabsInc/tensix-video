#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Create a virtual environment and install tensix-video (and optionally libtensixvideo / conformance streams).
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
VENV="${VENV:-$HERE/.venv}"
PREFIX="${PREFIX:-/usr/local}"
WITH_LIB=0
STREAMS_DIR=""

usage() {
    cat <<EOF
Usage: install.sh [--venv DIR] [--with-lib] [--prefix DIR] [--fetch-streams DIR]

Options:
  --venv DIR           Python virtual environment path (default: ./.venv)
  --with-lib           Build and install libtensixvideo into PREFIX (uses sudo if needed)
  --prefix DIR         Install prefix for --with-lib (default: /usr/local)
  --fetch-streams DIR  Download conformance test streams into DIR
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="${2:?Missing venv directory}"; shift 2 ;;
        --with-lib) WITH_LIB=1; shift ;;
        --prefix) PREFIX="${2:?Missing prefix directory}"; shift 2 ;;
        --fetch-streams) STREAMS_DIR="${2:?Missing streams directory}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if command -v uv >/dev/null 2>&1; then
    [[ -x "$VENV/bin/python" ]] || uv venv "$VENV"
    uv pip install --python "$VENV/bin/python" -e "$HERE[test]"
else
    command -v python3 >/dev/null 2>&1 || { echo "Missing python3." >&2; exit 1; }
    [[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install -e "$HERE[test]"
fi

if [[ $WITH_LIB -eq 1 ]]; then
    make -C "$HERE/libtensixvideo" PREFIX="$PREFIX" all
    if [[ -w "$PREFIX" || ( ! -e "$PREFIX" && -w "$(dirname "$PREFIX")" ) ]]; then
        make -C "$HERE/libtensixvideo" PREFIX="$PREFIX" install
    else
        sudo make -C "$HERE/libtensixvideo" PREFIX="$PREFIX" install
    fi
fi

if [[ -n "$STREAMS_DIR" ]]; then
    "$VENV/bin/python" "$HERE/scripts/fetch_streams.py" --dir "$STREAMS_DIR"
fi

echo "Environment ready: source \"$VENV/bin/activate\""
