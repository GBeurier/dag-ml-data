# Contributing a representation projection

The [first-pixel adapter fixture](https://github.com/GBeurier/dag-ml-data/blob/main/crates/dag-ml-data-core/tests/fixtures/image_first_pixel.adapter.json)
declares `image.first_pixel` version `1`. Its input is the built-in
`image_rgb/rgb_image` representation, a rank-four, uint8 tensor with axes
`(sample, height, width, channel)` and channels ordered R, G, B. The proposed
output is `table/tabular_numeric`, a rank-two table with axes
`(sample, feature)` and three numeric columns named `R`, `G` and `B`.

The zero-based `row` and `col` parameters select one pixel in each image.
Version `1` is deterministic and stateless. It requires no labels or fitted
parameters. The adapter is lossy because it discards all other pixels. The
planner uses its cost to compare eligible paths.

Deserialize the fixture as an `AdapterSpec` and pass it to
`AdapterRegistry::register_adapter` in the registry supplied to
`plan_model_input`. Keep the same adapter ID, version, parameters and model
port for replay. The generic `Adapt` step records that ID, the input and output
representations, fit scope, version and parameters. The existing plan JSON
carries those fields across bindings. Registration of this path requires no
new FFI entry point, language-specific adapter list or host fork.

The host executing the plan must supply the capability for the recorded
`(adapter_id, adapter_version)`. A first-pixel executor would validate the
requested coordinates against the image height and width, gather three
channels while keeping sample identity, and preserve the declared presence
and validity semantics. It must refuse an unsupported version or an
out-of-bounds pixel. The contributor fixture exercises planning only. A
registry declaration and an available plan each describe the operation the
executor would need.

## Standalone and ecosystem checks

Run the standalone example from the DMD checkout:

```bash
cargo test --locked -p dag-ml-data-core --test adapter_contribution
```

The test verifies the built-in endpoints, the version and parameter metadata,
the repeated plan fingerprint and the refusal under the default policy.
The caller can explicitly permit a lossy adapter through
`planning_policy.allow_lossy`.

For a shared-contract contribution, provision a compatible sibling
`dag-ml` checkout and validate both owners:

```bash
DAG_ML_REPO=../dag-ml python3 scripts/validate_contracts.py --require-sibling
DAG_ML_REPO=../dag-ml cargo test --locked -p dag-ml-data-capi --test c_header_smoke
```

For a projection that a host advertises as executable, add a test in that
host that exercises input materialization, the recorded adapter version and
parameters, and identity-selected result export. Include a small known-value
fixture and an unsupported-input refusal. Use the same definitions in the
planner and host fixture. Add a PR description with the representations,
axes, identity and validity semantics, parameters, execution capability and
commands run. A new measurement semantic or representation requires an
explicit owner registry and version decision.
