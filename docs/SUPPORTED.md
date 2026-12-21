# Supported Surface

This page describes the `dag-ml-data` 0.3.2. It separates
production-facing data contracts from conformance providers and backlog work.
The built-in scientific data-model catalogue helpers
(`builtin_data_models`, `builtin_representations`, `builtin_adapter_registry`,
`tabular_numeric_model_input_spec`) are available in Rust, Python and WASM.

## Support Levels

| Level | Meaning |
|---|---|
| Supported | Included in the release scope and covered by CI gates. |
| Conformance | Stable enough for binding authors and integration tests, but not a complete production backend. |
| Experimental | Public shape may exist, but release notes must call out limitations. |
| Backlog | Not part of the release promise. |

## dag-ml-data Surface

| Area | Level | Notes |
|---|---|---|
| Dataset schema, ids, axes and representation contracts | Supported | Rust validation, JSON-compatible structs and deterministic fingerprints are gated. |
| Built-in scientific data-model catalogue | Supported | Canonical `RepresentationSpec` constructors cover `signal_1d`, `signal_with_processings`, `raman_signal`, `ftir_signal`, `tabular_numeric`, `tabular_mixed`, `feature_block_set`, `series_mv`, genotype markers, images, `cube_hwb`, masks, `sample_metadata`, rank-1/rank-2 targets, `mass_spectrum` and text tokens; adapter declarations are planner contracts only. |
| Model-input planning and adapter path solving | Supported | Explicit references and known target ranks are validated; unresolved rank/adapter choices remain visible plan issues. |
| Coordinator data-plan envelopes v1 and v2 | Supported | V1 remains readable; additive V2 binds the terminal PREDICT cohort. Shared schema/fixture drift is checked against `dag-ml`. |
| Sample relations and FoldSet boundary validation | Supported | Group/origin/repetition leakage checks are exposed through Rust, C ABI, Python and WASM helpers. |
| Numeric feature buffers and `.n4d` persistence | Supported | Manifest, fingerprint, bind/project/release and file tamper checks are tested. |
| N-D tensor transport | Supported in Rust and C | Exact `u8`, `u16`, `i16`, `i32`, `u32`, `f32`, `f64` and Boolean transport with observation alignment and optional row presence. Rust callers can validate contiguous borrowed bytes with `NdTensorView::manifest` without storing a second payload. See [C ABI storage and ownership](ABI.md#n-d-tensor-storage). |
| Packed series and mixed table projection | Unreleased Rust API | Typed v1 blocks are gathered from exact observations over host-resolved DMD relations. See [Source payloads](SOURCE_PAYLOADS.md). |
| Fitted adapter refs/manifests/store | Supported | Portable URI/fingerprint validation and in-memory store ABI are covered. |
| In-memory provider vtable | Conformance | Full materialize/view/identity/target/feature lifecycle is tested; it is not a production storage backend. |
| Python `ctypes` provider package | Supported bounded slice | The platform wheel bundles an integrity-checked C ABI library. `PackageProvider` loads explicit envelope/target/`.n4d` package resources through the existing vtable; `InMemoryProvider` remains the conformance constructor. Source checkouts retain explicit-path and Cargo-target discovery. |
| WASM provider feature | Conformance | The opt-in `provider` feature is built and executed in Node CI over materialize/view/typed feature/collation/release. The published default npm artifact remains JSON-contract-only. |
| Arrow IPC feature-buffer reader | Conformance | Optional crate/feature path for IPC-backed numeric buffers. |
| `branch_view` modes `by_source`, `by_metadata`, `by_tag` | Supported | Executed natively by the in-memory provider. |
| `branch_view` mode `by_filter` | Supported, closed predicate | The provider executes only `{"metadata_equals": {…}, "tags_all": […]}` (at least one non-empty constraint); unknown, null, empty or mixed selector predicates fail as typed `data_contract_validation` before row projection. |
| IO bridge branch-view route | Supported integration route | `JsonInMemoryProvider → materialize → make_view(by_filter) → view_identity` filters supplied relation records verbatim; it never creates an effective fold assignment. |
| DataView partition/fold labels | Supported | Explicit sample IDs carry host-resolved membership. Without IDs, labels filter supplied relation metadata; full_train and already-bound predict select the whole handle. Unknown JSON fields are rejected. See [Architecture](ARCHITECTURE.md). |
| Production provider arenas beyond in-memory | Backlog | Host providers must implement native storage/filtering semantics. |
| nirs4all `SpectroDataset` connector | Backlog | Descoped to `nirs4all-io`; `dag-ml-data` remains NIRS-agnostic. |

## Regular grid coordinates

The 0.3 schema validator requires every regular grid coordinate to
be finite. Adjacent coordinates must increase for a positive step and
decrease for a negative step. Each zero-based axis index is converted to
binary64, multiplied by `step`, then added to `start`, with binary64 rounding
at each operation. The axis has a known size, `dtype: numeric`,
`ordered: true`, a finite `start` and a finite nonzero `step`. Grids that
overflow or map two adjacent indices to the same value report a validation
error with the axis and offending index or pair of indices. Adjust the grid
parameters or supply the actual coordinates as a finite, strictly ordered
explicit sequence. Validation uses binary64 bounds where they can prove strict
ordering across the whole range. When those bounds are inconclusive, the
validator checks the last pair and up to 65,536 other adjacent pairs. It
reports an inconclusive validation error if verifying the grid would require
more checks. Accepted schemas retain their existing fingerprints.

## Arrow dependency and compiler support

The IPC reader and the optional C ABI `arrow-ipc` feature require the patched
Arrow 60.1.0 family. The workspace compiler floor is Rust 1.88; the project
remains Rust 2021. This dependency repair does not change JSON schemas, C ABI
versions, numeric-buffer fingerprints or scientific data semantics.

The default provider wheel, JSON-only PyO3 binding, R provider and WASM
bindings do not activate this Rust Arrow dependency. Previously published
0.2.16 IPC-enabled Rust builds remain affected by RUSTSEC-2026-0442 and
require a rebuild using corrected source; a new lock does not repair them.

## Provider publication targets

The separate `dag-ml-data-provider` publisher targets Linux x86_64
(manylinux 2.28), macOS arm64 (11.0 minimum) and Windows x86_64 (MSVC),
using native builds and an installed-package smoke on each platform.
Successful release jobs qualify those exact wheels; the workflow definition
alone does not establish platform qualification. The first publication is
wheels only: source builds require a complete Git checkout. Provider tags use
`provider-vX.Y.Z`, independently of the existing `vX.Y.Z` PyO3, npm and Rust
release triggers. No other provider architectures are claimed here.

## Cross-Repo Contract With dag-ml

The release train keeps these artifacts JSON-identical with `dag-ml`:

- `coordinator_data_plan_envelope.schema.json`;
- `feature_fusion_selector.schema.json`;
- `coordinator_branch_view.schema.json`;
- `fitted_adapter_ref.schema.json`;
- `conformance_pack.v1.json`;
- `parity_oracle.v1.json`;
- shared `FoldSet` fixtures (`fold_set_cv_partition.json`,
  `fold_set_target_missing_resampled.json`).

The public vtable ABI version shared with `dag-ml` must remain guarded so
`dag_ml_data.h` and `dag_ml.h` compile in both include orders.

## Public-Signature Policy

The October 2026 corrective release completes the published V2 envelope and
scientific relation fields. Rust callers constructing `CoordinatorRelation` or
`CoordinatorDataMaterializationRequest` literals must supply the additive fields;
`CoordinatorRelation::new` supplies defaults. `CoordinatorRelation` and its set
implement `PartialEq`, because influence weights are floating point values.
The C header, provider vtable version 2 and layout are unchanged. Rich identity
exports append a `relation_json` Arrow string column; the seven legacy columns
retain their order, and simple identities retain their original shape.

New planner outputs attest `adapter_version` and `adapter_params` in each adapt
step's metadata. This intentionally changes new plan fingerprints. Existing
serialized plans and their fingerprints remain valid; replay must retain its
stored plan instead of substituting a newly planned conversion.

For the 0.2.x RC release window:

- no C ABI symbol, struct layout, JSON schema id/version, Rust public function,
  Python facade function, R package native surface or WASM export changes
  without an explicit contract entry and ABI/schema snapshot update;
- if such a change is accepted, downstream chains such as `nirs4all-core`,
  `nirs4all-web` and browser/Python smoke packages must be rebuilt before tag;
- documentation, CI jobs, tests and private benchmark helpers are allowed when
  they do not alter exported signatures.

## Post-0.2.x Backlog

1. Keep the documented mapping between `dag-ml` coordinator aggregation
   policies and data-side reducer vocabulary current (`robust_mean` /
   `exclude_outliers` remain data-side only unless a shared schema is added).
2. Wire signal-type expectations through paired `dag-ml` replay contracts before
   claiming coordinator-enforced signal-type predict checks.
3. Add persistent production host provider backends beyond the externally-fed in-memory integration route.
4. Keep the existing AddressSanitizer C ABI lane green through release.
5. Extend the current fingerprint performance probes to provider export paths.
