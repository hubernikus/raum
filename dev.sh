#!/usr/bin/env bash
# Run a command in the raum dev container (a shell when no command is given).
# CARGO_BUILD_JOBS defaults to the cores divided by the running raum containers + 1,
# so parallel worktrees share the machine instead of each using every core.
# It builds the Dockerfile's bench target (the reference libraries for the parity tests and
# benchmarks included), so the pre-push gate runs every test; RAUM_IMAGE_TARGET=dev builds the
# slim image GitHub CI tests pull requests with, where those tests skip.
# RAUM_SKIP_IMAGE_BUILD=1 uses the existing raum-dev image as is (CI loads it from its cache).
# Compiled crates are shared through sccache on the raum-sccache volume.
# Benchmark downloads are cached on the host in RAUM_BENCH_CACHE (default ~/.cache/raum-bench).
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
image=raum-dev
# Run by image id: worktrees with another Dockerfile retag raum-dev concurrently.
target=${RAUM_IMAGE_TARGET:-bench}
[ "${RAUM_SKIP_IMAGE_BUILD:-0}" = 1 ] || image=$(docker build -q --target "$target" -t "$image" "$root")
if [ -z "${CARGO_BUILD_JOBS:-}" ]; then
    running=$(docker ps -q --filter label=raum-dev | wc -l)
    CARGO_BUILD_JOBS=$(($(nproc) / (running + 1)))
    [ "$CARGO_BUILD_JOBS" -ge 1 ] || CARGO_BUILD_JOBS=1
fi
cache=${RAUM_BENCH_CACHE:-$HOME/.cache/raum-bench}
mkdir -p "$cache"
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
exec docker run --rm "${tty[@]}" --label raum-dev \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e PYTHON="${PYTHON:-1}" \
    -e CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS" \
    -e RAUM_BENCH_CACHE=/var/cache/raum-bench \
    -v "$root:/work" \
    -v raum-cargo-registry:/opt/rust/cargo/registry \
    -v raum-sccache:/var/cache/sccache \
    -v "$cache:/var/cache/raum-bench" \
    "$image" "${@:-bash}"
