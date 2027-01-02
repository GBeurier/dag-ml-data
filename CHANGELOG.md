# Changelog

All notable changes to `dag-ml-data` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Coordinator-envelope and other wire-shape changes follow
[ADR-02](docs/adr/ADR-02-schema-evolution-sla.md); deprecations follow
[ADR-14](docs/adr/ADR-14-deprecation-policy.md).

## [0.5.0] - Unreleased

### Added

- `Numbers` is a list of 64-bit numbers that several owners share, or that a host lends without a copy. `Matrix` holds one.
- `Codes` is a column of texts, each text written once, with the place of the text of each row.
- `Frame` holds named columns of numbers, codes and words in one block of bytes, with a short JSON description. The
  languages exchange it with Core, and read its numbers in place.

### Changed

- **Breaking:** the coordinator relations, their checks and their fingerprint are the ones of
  DAG-ML, which now uses these Rust types directly. A relation set refuses a sample with two
  targets or two groups, and unknown fields. An external test cohort refuses synthetic rows and
  rows that share a declared origin or an independent unit with the training rows. The JSON and
  the fingerprints are the same.
- An external test cohort without targets has no target name. It had to name one.
- Names are shared texts: a copy of a `SampleId` or of another ID holds the same text.
- `Shared` holds a checked value that several owners read. An envelope, a cohort and a handle
  store share one relation set, which is checked once and signed once. `NameList` and `Matrix`
  are the same for lists of names and for values.
- A fingerprint is computed from the value. It was written to JSON, read again and written a
  second time.

## [0.4.0] - 2026-12-30

### Changed

- `feature_block_f64` gives NaN for a masked cell, which no valid cell can be. It refused a
  block with such a cell, so only the JSON block could hold missing values.
- A numeric buffer store computes the fingerprint of a buffer once, when the store is made.
  It computed it again for each view of each fold. The bindings are the same.
- **Breaking:** the name of a sample, observation, group, origin, repetition or
  target is any text of 1 to 128 characters, not blank, without control characters:
  `Blé dur 12`, `Lot 1 é/1`. It is compared byte for byte and never changed, so
  `Lot 1` and `Lot 1 ` are two names. The IDs of sources, representations and types
  keep the letters of ASCII, digits, `_`, `-` and `.`. The JSON schemas say the
  same. Version 0.3 refuses an envelope with a new name; names that were valid keep
  their bytes and fingerprints.
- A feature store hashes the values of each buffer once, when it is built, not for
  each data handle. Runs with many candidates take less time.

### Fixed

- The refusal of an identifier names the characters that are accepted.

## [0.3.2] - 2026-12-21

### Added

- Rust callers can validate a borrowed contiguous tensor and compute its
  manifest through `NdTensorView::manifest`. It reads the caller's bytes in
  place. Stored tensors retain their ownership, identity and fingerprints.

### Maintenance

- Require serde_json 1.0.157 or later. This does not change the C ABI, data
  schemas or serialized tensor manifests.

## [0.3.1] - 2026-12-10

### Maintenance

- Synchronize the SHA-2 update across the Rust workspace and standalone
  Python lockfiles. The published schemas, C ABI and fingerprints are
  unchanged.
- Update the Rust cache action used by the npm release workflow.

## [0.3.0]

The stricter regular-grid
validator changes the set of schemas admitted by 0.2.x.

### Security

- `cargo audit` runs with `--deny unsound` instead of `--deny warnings`:
  vulnerabilities and unsound advisories still fail CI, while unmaintained,
  notice and yanked advisories (for example RUSTSEC-2026-0543, chrono
  unmaintained through `arrow-array`) are printed as warnings without failing.
  No per-advisory ignore list is kept.

### Documentation

- `CONTRIBUTING.md` records the ecosystem's minor-level cross-repository
  version constraints and what a `dag-ml-data` patch release promises (no wire,
  schema, ABI, shared-contract or fixture change); exact versions live in
  lockfiles.

### Fixed

- Schema validation rejects regular numeric grids whose binary64 coordinates
  overflow or coincide, including grids that older versions admitted.
  It also refuses a grid if the binary64 bounds and bounded adjacent checks
  cannot verify its ordering. Accepted schemas retain their fingerprints.
- The R package `dagmldata` installs again on Windows with Rust 1.100 and
  later: `src/Makevars.win.in` links `-lsynchronization`, which the Rust
  standard library now requires from the final linker (`undefined reference to
  WaitOnAddress` / `WakeByAddressSingle`, `no DLL was created`). The flag is
  inert with older Rust; Linux, macOS and WebR use `src/Makevars.in` and are
  unchanged.

### Security

- Replace the Arrow 53 IPC dependency family with Arrow 60.1.0 for
  RUSTSEC-2026-0442 (RunEndEncoded validation). Rust source consumers of
  `dag-ml-data-arrow` and C ABI builds with `arrow-ipc` must rebuild.
  Previously published 0.2.16 source and binaries are immutable. Default
  provider/PyO3/R/WASM profiles do not link this Arrow dependency.
- Raise the workspace compiler floor to Rust 1.88 for Arrow 60.1.0 while
  retaining Rust 2021 and the existing JSON, C ABI and fingerprint contracts.

### Added

- Add Rust v1 view projection for packed f64 series and typed mixed tables
  over exact DMD source and observation identities. Separate masks preserve
  nullability and sequence presence.
- Preserve unsigned 16-bit, signed 16-bit and unsigned 32-bit N-D tensor
  storage through Rust and C. Dtype codes extend the existing descriptor
  layout. Existing codes, tensor bytes and fingerprints keep their meanings.
- A separate `dag-ml-data-provider` PyPI workflow with build-only manual
  dispatch and `integration/release-20261109` pushes, provider-specific tags, repaired Linux wheels and native macOS
  arm64/Windows x86_64 wheels. Publication checks the exact smoke-tested
  artifacts against source/version/target provenance. This wheels-only lane
  leaves the existing `dag-ml-data` PyO3 publisher unchanged.
- Provider wheels include the existing C header, both declared project license
  texts and the third-party notices and license-family texts alongside the
  bundled native library.

### Changed

- Separate the native provider, Arrow exports and tensor ownership code
  while retaining the exported C symbols and structure layouts.
- The R package `dagmldata` declares the ecosystem dual license
  `CeCILL-2.1 | AGPL (>= 3)` (SPDX `CECILL-2.1 OR AGPL-3.0-or-later`) instead of
  `AGPL-3 + file LICENSE`; both license texts ship under `inst/`, and
  `scripts/validate_release_metadata.py` fails on drift. Cargo, PyPI and npm metadata
  already declared the dual license.

## [0.2.16] - 2026-11-02

### Added

- Mirror dag-ml's optional `FoldSet` fields so the shared fold-set JSON and its
  fingerprint stay identical across the two repositories: `partition_mode`
  (`partition` | `resampled`), `train_exclusion` (`relations` | `fold_local`)
  and `target_missing_sample_ids`. Each field is omitted at its default, so
  existing fold sets keep their bytes and fingerprints.
- `FoldSet::validate` relaxes only the exactly-once validation check in
  `resampled` mode, and refuses duplicate target-missing ids or ids inside the
  CV universe. `SampleRelationTable::validate_fold_set` accepts relation
  samples declared target-missing: they stay in the relations (and remain
  predictable) but never enter a fold.
- Shared fixture `examples/fixtures/shared/fold_set_target_missing_resampled.json`
  pins the fingerprint parity with dag-ml in Rust and in `validate_contracts.py`.

### Fixed

- `FoldSet::validate` refuses a non-empty `sample_groups` map that leaves a
  fold set sample without a group, matching dag-ml and both
  `validate_contracts.py` scripts.

## [0.2.15] - 2026-11-02

### Fixed

- Refuse missing and malformed single-target values at provider construction
  and at `target_block`/`target_arrow` projection with a structured
  `data_contract_validation` error (`CoordinatorTargetTable::validate_values`).
  A target table must hold only finite numbers or only non-empty string labels,
  as scalars or as equal-length vectors. `null` (what `JSON.stringify` makes of
  `NaN`/`Infinity`), strings such as `"NaN"` or `"NA"` among numbers, empty
  labels and arrays, booleans, objects, nested arrays and ragged tables are
  refused instead of being served back and coerced to `0` by the host.
  Categorical labels are still served unchanged. Multi-target projection is
  unchanged: its per-target validity masks keep representing missing values
  explicitly.

## [0.2.14] - 2026-10-29

### Fixed

- Pin SHA-2 to 0.11.0 so fresh dependency resolution retains the declared Rust
  1.85 support. The published 0.2.13 artifacts are unchanged; this patch ships
  the corrected dependency metadata as a new version.
- Synchronize Rust, Python/provider and R binding package versions. No schema,
  serialization, C ABI or fingerprint algorithm changes are introduced.

## [0.2.13] - 2026-10-05

### Fixed

- Complete V2 envelope validation and cohort-scoped provider reads, preserving
  scientific relation identity through Rust, JSON and Arrow/Python transport.
- Reject V2 cohort members in V1 envelopes and validate schema references when
  constructing envelopes from source parts.
- Include adapter versions and parameters in new plan fingerprints; preserve
  existing serialized plans and replay identities.
- Respect hop budgets, check adapter cost arithmetic and negotiate a common
  representation for multi-source planning.
- Revalidate mutable buffer descriptors before storage/projection, align Rust
  and JSON view defaults, and prevent zero fitted-adapter handles.
- Concatenate Arrow IPC batches with their masks, enforce alignment presence
  semantics, refuse overflowing collation sizes and correct Arrow nullable flags.

## [0.2.12] - 2026-09-24

### Changed

- Requalify the unchanged V1 data contracts and provider bindings with the
  DAG-ML 0.3.27 release train. No wire or ABI shape changed.

## [0.2.11] - 2026-09-05

### Fixed

- Bound `.n4d` count-derived allocations by the actual checksummed payload and
  return validation errors on overflow/allocation failure.
- Resolve named view membership without silently ignoring partition/fold
  selectors or unknown fields; preserve host-resolved sample IDs and whole
  materialized training/prediction views.
- Validate explicit plan references, representation continuity and target rank;
  preserve adapter ambiguity diagnostics for user resolution.
- Keep published fingerprints stable when downstream crates enable
  `serde_json/preserve_order`.
- Release synchronous Python provider input buffers after each call and report
  the loaded native extension's real version. Generated extension binaries are
  no longer tracked as source files.

## [0.2.10] - 2026-09-02

### Added

- Additive `CoordinatorDataPlanEnvelope` v2 contract for identity-attested,
  terminal PREDICT cohorts, mirrored and validated against `dag-ml` 0.3.23.
- Native execution of the closed `by_filter` branch predicate in the in-memory
  provider, including metadata and tag selectors.
- Binding-level WASM provider lifecycle smoke coverage.

### Changed

- Raised the Rust MSRV to 1.85 and updated the locked hashing/runtime toolchain.
- Upgraded the Python binding to PyO3 0.29.2, track its standalone Cargo lock,
  audit that lock in CI, and require locked wheel builds. This closes
  `RUSTSEC-2026-0176` and `RUSTSEC-2026-0177`, which the workspace-only audit
  could not see while the wheel crate was excluded.
- Published package identity now advances past the immutable `v0.2.9` source;
  post-0.2.9 contracts are no longer represented as the already-published
  0.2.9 artifact.

## [0.2.0] - 2026-06-15

### Added
- `docs/adr/` — the five Phase-0 ADRs where the data layer is the primary
  enforcement site (compatibility ledger, schema evolution SLA, repetition-CV
  invariant, signal-type ownership, aggregation reducers), mirrored
  byte-identical from `dag-ml`. See `docs/adr/README.md`.
- Governance: `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `.github/` issue/PR templates, `CODEOWNERS`, `dependabot.yml`,
  `examples/README.md` audience matrix.
- Additive nirs4all integration fields on the v1 data contracts:
  `RepresentationSpec.signal_type`, per-source `ShapeContract`,
  `MetadataSchema`, `GroupSpec`, `FoldSpec` and `AugmentationMetadata`.
  Existing v1 JSON remains readable when these optional fields are absent.
- Exhaustive partition-style `FoldSet` JSON validation in core plus Python,
  WASM and C ABI bindings, including checks against `SampleRelationTable`
  group/origin boundaries so integration code can reject repetition leakage
  before handoff to `dag-ml`.
- Canonical `FoldSet` fingerprints exposed in Rust, Python, WASM and C ABI so
  OOF partitions can participate in replay and lineage checks.
- Shared `FoldSet` fixture and contract validation keep the canonical
  fingerprint byte-identical with `dag-ml` for the common JSON shape.
- Shared parity-oracle handoff manifest pins the first nirs4all-lite parity
  cases, fixtures, Python/WASM gates and invariants for the future consumer
  compatibility ledger.
- Python/WASM `contract_manifest_json()` exposes the versioned integration
  surface, supported contract ids, exported helper names and shared fixture
  digests for host/browser compatibility checks.
- ADR-11 structured error descriptors now expose stable `category`, `code`,
  `severity`, remediation hints and context in Rust, Python exception
  attributes, WASM error payloads and C ABI validation error payloads.
- Python/WASM smoke coverage for a `nirs4all-lite` schema fixture containing
  signal type, shape, metadata, group and fold contracts, plus fold leakage
  rejection.
- Python package facade now exposes validated contract wrappers
  (`DatasetSchema`, `ModelInputSpec`, `AdapterRegistry`, `DataPlan`,
  `SampleRelationTable`, `FoldSet`, `CoordinatorDataPlanEnvelope`) and typed
  planning/envelope helpers on top of the stable JSON functions.
- Python wheel metadata smoke now validates built wheel name/version,
  `Requires-Python`, `CeCILL-2.1 OR AGPL-3.0-or-later` license file, `abi3` tag,
  native extension, stubs and `py.typed` before install smokes run.
- CI now gates Rust documentation with `RUSTDOCFLAGS="-D warnings" cargo doc`
  and runs a workspace package dry-run so publishability regressions fail
  before release.
- Sphinx/MyST documentation site scaffold (`docs/conf.py`, `docs/index.md`,
  `docs/installation.md`, `docs/requirements.txt`) now builds in CI with
  warnings denied, closing the ADR-09 local docs gate before hosted publishing.
- ADR-14 managed-debt lint (`scripts/check_deprecations.py`) now rejects
  unexplained production-path `TODO`/`FIXME` markers and unmanaged
  `#[deprecated]` attributes in CI.
- Public Rust doc coverage now has a ratcheted CI gate
  (`scripts/check_public_docs.py`), making the current docstring debt visible
  without claiming the final 95% target is complete.
- ADR-10 publish-plan check (`scripts/release/check_publish_plan.py`) validates
  workspace internal dependency pinning and runs `cargo publish --dry-run` for
  currently publishable root crates before release.
- CI now gates the declared Rust MSRV with `RUST_MSRV: "1.83.0"` and
  `cargo check --workspace --all-targets`.
- CI now gates Rust dependencies with pinned `cargo-audit` and
  `cargo audit --deny warnings`.
- Web-target WASM packages are packed with `wasm-pack pack` in CI after smoke
  loading, so npm tarball regressions are caught before release.
- WASM npm tarball dry-run metadata smoke validates package name/version,
  integrity, bundled-dependency absence and required published files for the
  browser package.
- WASM smokes now validate generated npm metadata (`package.json` name,
  version, JS entry, typings, packaged files and required TypeScript exports)
  against the Rust contract manifest.
- Release metadata validation now checks Cargo workspace inheritance, internal
  path-dependency versions, Python PEP 440 wheel version, `abi3-py311`, MSRV
  pins, MSRV-sensitive dependency pins, CI tool pins, required governance files
  and the Sphinx docs-site / managed-debt / publish-plan gates before release.
- Public C ABI header snapshot validation now locks `dag_ml_data.h` through a
  checked-in SHA-256 manifest so ABI changes are explicit in review.
- Multi-target materialization now has a core
  `CoordinatorMultiTargetBlock` plus
  `dagmldata_coordinator_multi_target_arrow_json`, exporting one nullable f64
  Arrow column per target id with per-target validity masks.

### Fixed
- Workspace path dependencies now carry explicit SemVer requirements, so
  `cargo package --workspace --allow-dirty --no-verify` succeeds for all Rust
  crates instead of failing at publish packaging time.

## [0.1.0-alpha.0] - 2026-05-29

Foundation scaffold. Executable Rust crates with:

### Added
- **Schema & axes** — `DatasetSchema`, `SourceDescriptor`, `RepresentationSpec`,
  `AxisSpec` (wavelength/wavenumber/time native), validation of rank↔axes and
  coordinates↔size.
- **Planning** — `ModelInputSpec`, `DataPlan`, deterministic `plan_model_input`
  BFS/Dijkstra path solver over the `AdapterRegistry` (source-order independent).
- **Alignment / fusion / collation** — `inner`/`left`/`outer` sample alignment,
  pure-Rust multi-source feature fusion (reference-source repetitions, singleton
  broadcast, namespacing), numeric late-collation tensor kernel with
  presence/value-validity masks.
- **Relations** — `SampleRelationTable` (observation/sample/target/group/origin
  ids) with duplicate/group/origin validation.
- **Coordinator** — `CoordinatorDataPlanEnvelope` v1 (versioned, fingerprinted)
  with materialization-request validation.
- **Handles & buffers** — `CoordinatorHandleArena` (opaque data/view handles),
  `NumericFeatureBufferArena` (manifest / bind / project / release),
  `NumericFeatureMatrixF64`, `.n4d` file-backed buffer store with SHA-256
  integrity, optional Arrow IPC buffer provider.
- **Fingerprints** — deterministic `schema_fingerprint`, `data_plan_fingerprint`,
  `sample_relation_fingerprint` (SHA-256, source-order independent).
- **C ABI** (`crates/dag-ml-data-capi`, `include/dag_ml_data.h`) — in-memory
  provider with the full `DagMlDataVTable` lifecycle (materialize / make_view /
  view_identity / target_arrow / feature_arrow / release / destroy), Arrow C
  Data ABI smoke, branch_view contract.
- **CLI** (`dag-ml-data-cli`) — `fingerprint-schema`, `validate-envelope`,
  `materialize-envelope`, `plan-model-input`.
- **Python** — stdlib-only ctypes wrapper (`examples/python/dag_ml_data_provider.py`)
  and reusable provider smoke.
- Shared JSON Schemas + `conformance_pack.v1.json`, kept JSON-identical with
  `dag-ml` and validated by `scripts/validate_contracts.py`.

### Not yet implemented (tracked for the nirs4all integration)
- Object-level Python APIs above the JSON-contract PyO3 bindings and ctypes
  provider smoke (roadmap workstream D).

[Unreleased]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.15...HEAD
[0.2.15]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.14...v0.2.15
[0.2.14]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.13...v0.2.14
[0.2.13]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.12...v0.2.13
[0.2.12]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.11...v0.2.12
[0.2.11]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.10...v0.2.11
[0.2.10]: https://github.com/GBeurier/dag-ml-data/compare/v0.2.9...v0.2.10
[0.2.0]: https://github.com/GBeurier/dag-ml-data/releases/tag/v0.2.0
[0.1.0-alpha.0]: https://github.com/GBeurier/dag-ml-data/releases/tag/v0.1.0-alpha.0
