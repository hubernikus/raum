# Development image, also used by CI. Source is mounted at /work, not copied.
FROM ubuntu:noble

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

RUN arch=$(uname -m) \
    && case $arch in \
        x86_64) sum=c9f6c5a3ae84d9da0956b28c357a365827bda33f3383647fc0b67484c74a5ea9 ;; \
        aarch64) sum=505324daad5fcbb1a3cab5d57d26ef42baf4d10b236df7de93a008196f1f2230 ;; \
    esac \
    && name=sccache-v${SCCACHE_VERSION}-$arch-unknown-linux-musl \
    && curl -sSfL -o /tmp/sccache.tar.gz \
        https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/$name.tar.gz \
    && echo "$sum  /tmp/sccache.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/sccache.tar.gz -C /usr/local/bin --strip-components=1 $name/sccache \
    && rm /tmp/sccache.tar.gz \
    && mkdir -p -m 1777 /var/cache/sccache

# World-writable so the host uid can build and cache crates.
RUN curl -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal \
        --default-toolchain ${RUST_VERSION} --component rustfmt,clippy \
    && ln -s /opt/rust/rustup/toolchains/${RUST_VERSION}-* /opt/rust/toolchain \
    && env -u RUSTC_WRAPPER cargo install --locked cargo-deny@${CARGO_DENY_VERSION} \
    && rm -rf /opt/rust/cargo/registry/* /opt/rust/cargo/git \
    && mkdir -p /opt/rust/cargo/registry \
    && chmod -R a+rwX /opt/rust

COPY pyproject.toml /tmp/pyproject.toml
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --group /tmp/pyproject.toml:dev \
    && chmod -R a+rwX /opt/venv

WORKDIR /work
