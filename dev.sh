#!/usr/bin/env bash
# Run a command in the raum dev container (a shell when no command is given).
# CARGO_BUILD_JOBS defaults to the cores divided by the running raum containers + 1,
# so parallel worktrees share the machine instead of each using every core.
# RAUM_SKIP_IMAGE_BUILD=1 uses the existing raum-dev image as is (CI loads it from its cache).
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
image=raum-dev
[ "${RAUM_SKIP_IMAGE_BUILD:-0}" = 1 ] || docker build -q -t "$image" "$root" >/dev/null
if [ -z "${CARGO_BUILD_JOBS:-}" ]; then
    running=$(docker ps -q --filter ancestor="$image" | wc -l)
    CARGO_BUILD_JOBS=$(($(nproc) / (running + 1)))
    [ "$CARGO_BUILD_JOBS" -ge 1 ] || CARGO_BUILD_JOBS=1
fi
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
exec docker run --rm "${tty[@]}" \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e PYTHON="${PYTHON:-1}" \
    -e CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS" \
    -v "$root:/work" \
    -v raum-cargo-registry:/opt/rust/cargo/registry \
    "$image" "${@:-bash}"
