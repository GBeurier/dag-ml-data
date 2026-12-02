# Performance Probes

`dag-ml-data` does not treat microbenchmarks as public API. The current
0.2.x RC probes are ignored Rust tests that can be run on demand in release
mode.

## Current Probes

| Probe | Command | Purpose |
|---|---|---|
| Numeric feature-buffer fingerprint | `cargo test -p dag-ml-data-core fingerprint_large_buffer_under_500ms --release -- --ignored --nocapture` | Checks deterministic hashing over a large numeric feature buffer. |
| N-D tensor fingerprint | `cargo test -p dag-ml-data-core tensor_fingerprint_large_payload_under_500ms --release -- --ignored --nocapture` | Checks deterministic hashing over a large tensor payload. |
| N-D tensor provider lifecycle | `cargo test --locked --release -p dag-ml-data-capi provider_nd_tensor_ -- --ignored --nocapture --test-threads=1` | Measures borrowed-input construction, repeated materialize/bind and reordered typed exports through the C ABI for RGB and an observation-masked cube. |

The provider probe asserts dtype, shape, reordered sample IDs and a sentinel
value in each selected end row. The cube test checks that an absent
observation and a present zero survive the same reordered view. It exercises
an axis-0 row mask. Per-voxel validity requires a different tensor contract.

The printed copy volumes count the borrowed input payload and the gathered
output payloads. Allocator overhead and temporary allocation growth are
measured separately by RSS. On Linux, build the release tests with
`cargo test --locked --release -p dag-ml-data-capi --lib --no-run`, then use
the unit-test executable path printed by Cargo. Measure each probe in a
fresh process:

```bash
/usr/bin/time -v TEST_EXECUTABLE tests::nd_tensor_probe::provider_nd_tensor_rgb_lifecycle --exact --ignored --nocapture
/usr/bin/time -v TEST_EXECUTABLE tests::nd_tensor_probe::provider_nd_tensor_row_masked_cube_lifecycle --exact --ignored --nocapture
```

Record the elapsed phases, maximum resident set size, host architecture and
build flags. Use repeated materialize/bind timings to evaluate changes to
fingerprint reuse. N-D tensor construction computes the immutable payload
fingerprint once. Manifests and every materialized binding reuse that digest.

## Policy

- Probes are private tests, not exported signatures.
- They should be run before releases and after buffer, tensor,
  content-hash or provider binding rewrites.
- Thresholds are generous sanity gates, not formal service-level objectives.
- If a probe becomes flaky on CI hardware, keep the measurement but move the
  threshold to a manual release checklist rather than weakening correctness
  tests.

## Next Baselines

Post-0.2.x, add probes for:

- provider `materialize` / `make_view` / Arrow export;
- fused feature export over provider-owned buffers;
- `.n4d` file-backed buffer load/store;
- Arrow IPC feature-buffer ingestion.
