# raum

Robust Algorithms for Understanding and Modelling of 3D space.
Core crate `crates/raum`, Python bindings `crates/raum-py` (PyO3, maturin) exposed as the `raum` package in `python/`.
raum is a redesign, not a port: design the API and algorithms for raum, do not translate a reference function by function.
Reference implementations (Open3D, PCL, small_gicp and the others in the plan) are benchmarks and parity targets.

## Tests
- Running tests is always allowed: `./dev.sh make test`.
- Never change or delete an existing test without explicit permission from the user.
- A failing test means the code is wrong until the user says otherwise; fix the code, not the test.
- Adding new tests needs no permission.
- Every new Rust function gets a unit test in its module or an integration test in `crates/raum/tests/`.
- Every new Python binding gets a test in `python/tests/` and a signature in `python/raum/_raum.pyi`.
  `python/tests/test_stubs.py` fails when the stub and the compiled module disagree.
- Parity tests against a reference are authoritative on Linux x86_64 in the dev container.
  Other platforms may differ in rounding and tie order; that is no reason to skip or loosen a parity test.

## Environment
- Run everything in the dev container: `./dev.sh make <target>`, or `./dev.sh` for a shell.
- `PYTHON=0 ./dev.sh make <target>` skips the Python bindings.
- `Dockerfile` has two targets.
  `dev` is slim (toolchain and Python tools); GitHub CI tests pull requests with it, and the tests that need a reference library skip there.
  `bench` adds the reference libraries (Open3D, small_gicp, torch and the others); `./dev.sh`, and so the pre-push hook, and the nightly use it.
- In the bench image `RAUM_FAIL_ON_SKIP=1` makes any skipped test fail the run (`python/tests/conftest.py`), so parity cannot stop running unnoticed.
- `RAUM_IMAGE_TARGET=dev ./dev.sh ...` runs in the slim image, as GitHub CI does.
- Python tools are listed in the `dev` group of `pyproject.toml`, reference libraries in the `bench` group.
- Compiled crates are cached by sccache on the `raum-sccache` Docker volume, shared by every worktree and container.
- `./dev.sh make bench` times raum against the reference libraries; see `python/benchmarks/README.md`.

## Pre-push hook
- Enable it once per clone, on the host: `make hooks` (sets `core.hooksPath` to `.githooks`).
- `git push` then runs `./dev.sh make ci` on a clean export of every pushed branch commit, in `target/pre-push`, and blocks the push if it fails.
  Tags and branch deletions are not checked.
  A commit that passed before is not checked again, so a push that died with exit 141 (GitHub dropped the SSH connection during the gate) is quick to retry.
- Skip it with `git push --no-verify` or `RAUM_SKIP_PRE_PUSH=1 git push`; remote CI then runs in full.
- After a pass, the hook gives the commit the GitHub status `pre-push` once the push has landed, and remote CI skips its `ci` job for exactly that commit.
  A pull request whose head is behind main still runs the `ci` job, since it tests the merge.
  Without a `gh` token for the repository owner, nothing is posted and remote CI runs in full.
- `TRUST_PRE_PUSH: false` in `.github/workflows/ci.yaml` turns the skip off.
- The nightly workflow runs the full gate in the bench image (no test may skip), every release build without publishing, `cargo deny check advisories` and the benchmarks on synthetic data on main; it never skips.

## Linting
- `make lint` must pass: rustfmt, clippy pedantic with `-D warnings`, rustdoc, cargo-deny, ruff (all rules), ty (all rules as errors).
- `make ci` builds everything, tests included, with `RUSTFLAGS=-D warnings`.
- Fix lints instead of silencing them.
- Silence a Rust lint only with `#[expect(lint, reason = "...")]`; `#[allow]` is denied.
  A `# noqa` needs a comment stating why.

## Code
- f32 for storage and API.
  f64 only inside sensitive kernels (GJK/EPA simplex, ICP and covariance accumulation, pose chaining).
- Lengths are metres; make other units explicit in names (`_deg`, `_mm`).
- New modules sit next to `core`; `lib.rs` stays a short list of `pub mod` lines and re-exports.

## No C or C++
- No C or C++ sources in the repo, no `cc`/`cxx`/`cmake` build steps and no dependency that compiles C or C++.
- `deny.toml` bans the C/C++ build crates.
- Reference libraries written in C++ are only used from outside the repo, for example through their published Python packages, for benchmarks.

## Licenses
- raum is `MIT OR Apache-2.0`.
- Dependencies are limited to permissive licences plus MPL-2.0; `cargo deny check licenses` enforces it.
- Code derived from another project is allowed only under the rules in the plan (permissive sources with attribution, MPL-2.0 in separate files, GPL/LGPL sources by clean-room reimplementation from the papers only).
- Every derived file starts with a provenance header:

  ```rust
  // Derived from <project> <version> (<licence>), <upstream path or URL>.
  // Copyright (c) <years> <holders>.
  ```

- Each derived project also gets an entry in `THIRD_PARTY_NOTICES` with its full licence text; the notices ship in the crate and the wheels.

## Unsafe
- `unsafe` is forbidden (`unsafe_code = "forbid"`).
  If a change seems to need it, stop and ask the user.
