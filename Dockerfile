# Development image, also used by CI. Source is mounted at /work, not copied.
FROM ubuntu:noble

ARG RUST_VERSION=1.100.1
ARG CARGO_DENY_VERSION=0.22.3
ENV RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/rust/cargo/bin:$PATH

RUN apt-get update && apt-get install --no-install-recommends -y \
    build-essential \
    ca-certificates \
    curl \
    git \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# World-writable so the host uid can build and cache crates.
RUN curl -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal \
        --default-toolchain ${RUST_VERSION} --component rustfmt,clippy \
    && cargo install --locked cargo-deny@${CARGO_DENY_VERSION} \
    && rm -rf /opt/rust/cargo/registry/* /opt/rust/cargo/git \
    && mkdir -p /opt/rust/cargo/registry \
    && chmod -R a+rwX /opt/rust

COPY pyproject.toml /tmp/pyproject.toml
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --group /tmp/pyproject.toml:dev \
    && chmod -R a+rwX /opt/venv

WORKDIR /work
