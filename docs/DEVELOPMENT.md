# Developer documentation

Start with [Architecture](ARCHITECTURE.md), [Rationale](RATIONALE.md),
[C ABI and ownership](ABI.md), [Supported surface](SUPPORTED.md), and the
[shared contract inventory](contracts/README.md). The Rust source, published
JSON schemas and C header define the implemented contracts. Public decisions
remain in [Architecture decisions](adr/README.md).

## Provider and projection contributions

Implement `DagMlDataProvider` for a new backend and keep its materialized
data and view state behind opaque handles. The generic provider trait covers
materialization, selection, identity, dense features, targets and release.
Return typed packed or mixed blocks through the Rust payload APIs documented in
[Source payloads](SOURCE_PAYLOADS.md). A host can retain its own immutable
payload alongside the DMD lifecycle instead of adding a callback to the shared
vtable. For new representation conversions, follow the
[adapter contribution example](PROJECTION_CONTRIBUTION.md).

In the C ABI crate, `provider.rs` owns the provider vtable, constructor
marshaling and handle callbacks. `arrow.rs` owns Arrow C Data marshaling and
release callbacks. `tensor.rs` owns borrowed tensor input and allocated tensor
export. Public C ABI Rust items are available from the crate root and the C
header defines their C spellings. Provider handles and exported allocations
have distinct lifetimes. See [ownership rules](ABI.md#ownership-rules).

## Errors and compatibility

Branch on the error code. Use the message and remediation hint for people.

| Surface | Available diagnostic |
| --- | --- |
| Rust | `DataError` variant, `descriptor()` and `error_code()` |
| C ABI | `DagMlDataStatusCode` and an optional `error_out`. Read the descriptor JSON and packed code with `dagmldata_last_error_json` and `dagmldata_last_error_code` on the calling thread immediately after a failure. Argument errors may carry a plain message in `error_out`. |
| PyO3 | `DagMlDataError` with descriptor attributes, including `category`, `code` and `context`. Validation, data-contract and compatibility errors have dedicated subclasses. |
| Python ctypes provider | `RuntimeError` with provider operation and status or text. The bundled C ABI retains the structured last-error accessors. |
| WASM and R | Core error descriptor encoded as JSON text in the thrown JS value or R error condition message. |

For example, materializing with a stale plan fingerprint yields
`compatibility/fingerprint_mismatch`. The context identifies the fingerprint
kind and the expected and actual values. Recompute the request from the
envelope that will materialize it. An N-D export for a tensor that was never
bound to the parent data handle yields `data/data_contract_validation`.
Check that the requested tensor covers the selected source's observations
and matches the materialized output representation. A released view yields
`runtime/unknown_handle` with the handle kind and value.

Envelope readers for v1 and v2 are supported contracts. The Arrow identity
prefix and shared data-provider vtable v2 have current binding consumers.
Retiring a reader, name or version requires a public
deprecation notice, active caller migration, and a fixture proving the
replacement and the refusal of the retired contract.

## Validation

Run from the repository root:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p dag-ml-data-cli -- fingerprint-schema examples/minimal_schema.json
DAG_ML_REPO=../dag-ml python3 scripts/validate_contracts.py --require-sibling
```

Use a sibling `dag-ml` checkout from the same release train for the shared
contract check. Additional binding, packaging and documentation gates are in
[CONTRIBUTING.md](https://github.com/GBeurier/dag-ml-data/blob/main/CONTRIBUTING.md)
and `.github/workflows/ci.yml`.

Fingerprint compatibility must also pass with an additive consumer feature:

```bash
cargo test -p dag-ml-data-core --features serde_json/preserve_order
```

## Local development records

Private specifications, implementation plans, historical acceptance records,
reviews and audits belong under the ignored `docs/_private/` directory:

- `README.md`: local inventory and provenance.
- `current/`: active work and implementation status snapshots.
- `design/`: original design sources.
- `archive/`: completed or superseded delivery records.
- `audits/YYYY-MM-DD/`: dated findings with the reviewed commit and evidence.

Private records are optional in a fresh clone and are excluded from the public
site. They must not be force-added or required by build/release checks. Publish
durable interface decisions, release support statements and contributor
instructions in the public documentation after review. Moving previously
tracked records to private storage does not remove their historical Git copies.
