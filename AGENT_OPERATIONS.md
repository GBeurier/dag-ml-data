# Coding agent instructions for dag-ml-data

Use this runbook to implement the requested change and prepare its pull
request. Start from the public files linked below. A fresh clone provides
the required project context for a standalone contribution.

## Locate the change

1. Check the branch, remotes and worktree status. Preserve existing edits.
   Work on a focused topic branch based on the requested upstream branch.
   Use `main` when the request names no other base.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/DEVELOPMENT.md).
   Reproduce the behavior with a small fixture through the real planner,
   provider or binding entry point. Use the
   [supported surface](docs/SUPPORTED.md) to identify the relevant contracts.
3. Put generic schemas, identity, alignment and planning in
   [dag-ml-data-core](crates/dag-ml-data-core/src/). Keep the facade's
   re-exports coherent. Use [dag-ml-data-provider](crates/dag-ml-data-provider/src/)
   for the provider lifecycle and [dag-ml-data-capi](crates/dag-ml-data-capi/src/)
   for C adaptation. IO materializes datasets. DAG owns fit scheduling,
   execution and leakage policy. Methods owns numerical kernels.

## Implement and verify

- For a projection, start with the
  [adapter example](docs/PROJECTION_CONTRIBUTION.md). Declare the input and
  output representations, axes, dtype, mask and identity rules, version,
  parameters, fit scope, and any loss of information. Register the adapter
  through the existing registry. Verify planning, deterministic fingerprints
  and policy refusal. For an executable projection, verify the recorded
  adapter version and selected output in its executing host.
- For a provider change, follow the [payload guide](docs/SOURCE_PAYLOADS.md)
  and [ABI ownership rules](docs/ABI.md#ownership-rules). Use typed IDs and
  `DataError`. Test construction, materialization, reordered identity
  selection, returned dtype and masks, then handle and buffer release.
  Reuse the existing lifecycle and keep Rust allocations paired with their
  documented free functions.
- For a shared contract, follow the [contract inventory](docs/contracts/README.md)
  and the versioning rules in [CONTRIBUTING.md](CONTRIBUTING.md).
  Preserve versioned fingerprints and wire/ABI compatibility. Update affected
  shared schemas, fixtures and headers in coordination with DAG. Include
  an explicit version refusal where the contract requires one.

Select a focused test first. These examples exercise distinct change paths:

```sh
cargo test --locked -p dag-ml-data-core --test adapter_contribution
cargo test --locked -p dag-ml-data-capi --test c_header_smoke
python3 scripts/validate_contracts.py
```

For Rust changes, run formatting, Clippy and the workspace tests listed in
[CONTRIBUTING.md](CONTRIBUTING.md). Use the matching toolchain and binding
checks from [CI](.github/workflows/ci.yml). If you change a contract shared with
DAG, run `DAG_ML_REPO=../dag-ml python3 scripts/validate_contracts.py --require-sibling`
against a compatible sibling checkout. A standalone validator run establishes
the local contract result. Use the ABI snapshot and error taxonomy validators
for changes to those surfaces. Record commands, results and unexecuted checks.

## Prepare and open the PR

Review the complete diff and run `git diff --check`. Commit a focused
English change. Keep agent settings, credentials, generated builds, restricted
fixtures and private notes out of the commit.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Record the behavior,
test evidence, changed representations or scopes, any schema/ABI/fingerprint
impact, and the paired DAG PR when applicable. Update public docs and the
changelog when the behavior changes. When the request includes opening a PR,
verify the authenticated account and writable remote, push the topic branch
to an authorized remote or fork, and open the PR against the requested base
in `GBeurier/dag-ml-data`. Return the PR URL and verification results.

With GitHub CLI, set the repository, base and head explicitly in
`gh pr create`. Use `owner:branch` as the head for a fork and pass the
completed template with `--body-file`.

A PR request authorizes that proposal. Release and deployment use their own
workflow and authorization.
