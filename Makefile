# Run inside the dev container: ./dev.sh make <target>
# PYTHON=0 skips building and checking the Python bindings.
PYTHON ?= 1
# maturin sets PYO3_* env vars that dirty pyo3 in target/, so it gets its own target dir.
MATURIN_TARGET := CARGO_TARGET_DIR=target/maturin
NO_PY := $(if $(filter 0,$(PYTHON)),--exclude raum-py,)

.PHONY: build wheel fmt lint test ci bench hooks

build:
	cargo build --workspace --all-targets --all-features $(NO_PY)
ifneq ($(PYTHON),0)
	$(MATURIN_TARGET) maturin develop
endif

wheel:
	maturin build --release

fmt:
	cargo fmt --all
	ruff format
	ruff check --fix

lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --all-features $(NO_PY) -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps $(NO_PY)
	cargo deny --all-features check licenses bans
ifneq ($(PYTHON),0)
	ruff format --check
	ruff check
	ty check
endif

test: build
	cargo test --workspace --all-features $(NO_PY)
ifneq ($(PYTHON),0)
	$(MATURIN_TARGET) pytest
endif

# Warnings fail every build of the gate, tests and doctests included.
# Non-incremental builds of the workspace crates can be served from sccache.
ci: export RUSTFLAGS := -D warnings
ci: export RUSTDOCFLAGS := -D warnings
ci: export CARGO_INCREMENTAL := 0
ci: lint test

# raum (release build) against the reference libraries; see python/benchmarks/README.md.
bench:
	$(MATURIN_TARGET) maturin develop --release
	PYTHONPATH=python python -m benchmarks $(BENCH_ARGS)

# On the host, not in the container: the pre-push hook runs this gate on every pushed commit.
hooks:
	git config core.hooksPath .githooks
