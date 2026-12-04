#!/usr/bin/env bash

# Copyright (c) 2025 HomomorphicEncryption.org
# All rights reserved.
#
# This software is licensed under the terms of the Apache v2 License.
# See the LICENSE.md file for details.
#
# Modified 2026 for the Poulpy submission: a cargo build of the stage binaries.

# ------------------------------------------------------------
# Usage: [POULPY_BACKEND=cuda|avx512-ifma|portable] ./scripts/build_task.sh <TASK_DIR>
# Builds the Rust crate in <TASK_DIR> for one backend of the server and
# copies its stage binaries to <TASK_DIR>/build, where the harness looks
# for them. Without POULPY_BACKEND the backend follows the machine: cuda
# with an NVIDIA GPU, else avx512-ifma on a CPU that has it, else portable.
# ------------------------------------------------------------
set -euo pipefail

TASK_DIR="$( cd -- "$1" &> /dev/null && pwd )"
BUILD="$TASK_DIR/build"
STAGES=(client_key_generation server_preprocess_model client_preprocess_input client_encode_encrypt_input
        server_encrypted_compute client_decrypt_decode client_postprocess)

if ! command -v cargo > /dev/null 2>&1; then
    echo "[build_task] ERROR: cargo not found. Install Rust with rustup, https://rustup.rs." >&2
    exit 1
fi

BACKEND="${POULPY_BACKEND:-}"
if [[ -z "$BACKEND" ]]; then
    if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi > /dev/null 2>&1; then
        BACKEND=cuda
    elif grep -q avx512ifma /proc/cpuinfo 2> /dev/null; then
        BACKEND=avx512-ifma
    else
        BACKEND=portable
    fi
fi
# Every backend is built for the CPU of this machine: the client stages run on it in every entry.
RUSTFLAGS="-C target-cpu=native"
case "$BACKEND" in
    cuda)        FEATURES=(--features enable-cuda) ;;
    avx512-ifma) FEATURES=(--features enable-ifma)
                 RUSTFLAGS+=" -C target-feature=+avx2,+fma,+avx512f,+avx512ifma,+avx512vl,+bmi2,+adx" ;;
    portable)    FEATURES=() ;;
    *) echo "[build_task] ERROR: POULPY_BACKEND=$BACKEND is not cuda, avx512-ifma or portable." >&2
       exit 1 ;;
esac
export RUSTFLAGS

# rustup reads the toolchain of rust-toolchain.toml from the working directory.
cd "$TASK_DIR"
# One target directory per backend: switching does not rebuild the other.
TARGET="target/$BACKEND"
echo "[build_task] Building the Poulpy submission, server backend: $BACKEND..."
cargo build --release --locked --bins "${FEATURES[@]}" --target-dir "$TARGET"

mkdir -p "$BUILD"
for stage in "${STAGES[@]}"; do
    # The harness skips a stage whose binary is missing, without an error.
    if [[ ! -x "$TARGET/release/$stage" ]]; then
        echo "[build_task] ERROR: stage binary $TARGET/release/$stage was not built." >&2
        exit 1
    fi
    # -f: a stage that is still running keeps its old file.
    cp -f "$TARGET/release/$stage" "$BUILD/$stage"
done
# Not a stage: prints the backend and the parameters, and validates their security.
cp -f "$TARGET/release/parameters" "$BUILD/parameters"

echo "[build_task] Build complete."
