# Development images. Source is mounted at /work, not copied.
# Target dev: the toolchain and Python tools, what GitHub CI tests pull requests with.
# Target bench: dev plus the reference libraries (Open3D, small_gicp, torch, ...) for the parity
# tests and python/benchmarks; dev.sh, the pre-push hook and the nightly use it.
# Docker Hub's official image from its AWS mirror, same digest: anonymous Docker Hub pulls on
# GitHub runners hit 429 rate limits.
FROM public.ecr.aws/docker/library/ubuntu:noble@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS base

ARG RUST_VERSION=1.100.1
ARG CARGO_DENY_VERSION=0.22.3
ARG SCCACHE_VERSION=0.20.1
# sccache caches compiled crates across worktrees, containers and CI runs; dev.sh mounts
# SCCACHE_DIR as a named volume. Rust 1.90+ already links with rust-lld on x86_64 Linux.
# The toolchain's bin comes before the rustup proxies, which cost sccache ~20 s per container.
ENV RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/rust/toolchain/bin:/opt/rust/cargo/bin:$PATH \
    RUSTC_WRAPPER=sccache \
    SCCACHE_DIR=/var/cache/sccache \
    SCCACHE_CACHE_SIZE=10G

RUN apt-get update && apt-get install --no-install-recommends -y \
    build-essential \
    ca-certificates \
    curl \
    git \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Prebuilt, checksummed binaries: compiling cargo-deny took minutes of every image build.
RUN set -e; \
    arch=$(uname -m); \
    case $arch in \
        x86_64) sccache_sum=c9f6c5a3ae84d9da0956b28c357a365827bda33f3383647fc0b67484c74a5ea9 \
            deny_sum=f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c ;; \
        aarch64) sccache_sum=505324daad5fcbb1a3cab5d57d26ef42baf4d10b236df7de93a008196f1f2230 \
            deny_sum=7058ed596d0c395c793f8b9da2a5f9c1701bcf80988bead0e3774b30fc15b68d ;; \
    esac; \
    fetch() { \
        curl -sSfL -o /tmp/tool.tar.gz "$1/$2.tar.gz"; \
        echo "$3  /tmp/tool.tar.gz" | sha256sum -c -; \
        tar -xzf /tmp/tool.tar.gz -C /usr/local/bin --strip-components=1 "$2/$4"; \
        rm /tmp/tool.tar.gz; \
    }; \
    fetch https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION} \
        sccache-v${SCCACHE_VERSION}-$arch-unknown-linux-musl $sccache_sum sccache; \
    fetch https://github.com/EmbarkStudios/cargo-deny/releases/download/${CARGO_DENY_VERSION} \
        cargo-deny-${CARGO_DENY_VERSION}-$arch-unknown-linux-musl $deny_sum cargo-deny; \
    mkdir -p -m 1777 /var/cache/sccache

# World-writable so the host uid can build and cache crates.
RUN curl -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal \
        --default-toolchain ${RUST_VERSION} --component rustfmt,clippy \
    && ln -s /opt/rust/rustup/toolchains/${RUST_VERSION}-* /opt/rust/toolchain \
    && mkdir -p /opt/rust/cargo/registry \
    && chmod -R a+rwX /opt/rust

# umask 0 here and in each pip layer below makes the venv writable by the host uid; a chmod -R
# would copy every installed file into another layer.
RUN umask 0 \
    && python3 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip

WORKDIR /work

FROM base AS dev
COPY pyproject.toml /tmp/pyproject.toml
RUN umask 0 && pip install --no-cache-dir --group /tmp/pyproject.toml:dev

# From base, not dev, so that editing pyproject.toml does not refetch torch.
FROM base AS bench
# Shared libraries the Open3D wheel loads.
RUN apt-get update && apt-get install --no-install-recommends -y \
    libegl1 \
    libgl1 \
    libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
# torch, for the DLPack interop tests, comes from its CPU-only index (PyPI's x86_64 wheel pulls
# in CUDA).
ARG TORCH_VERSION=2.15.0
RUN umask 0 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==${TORCH_VERSION}+cpu
COPY pyproject.toml /tmp/pyproject.toml
RUN umask 0 && pip install --no-cache-dir --group /tmp/pyproject.toml:dev \
    --group /tmp/pyproject.toml:bench
# python/tests/conftest.py fails the run on any skipped test, so parity cannot stop silently.
ENV RAUM_FAIL_ON_SKIP=1
