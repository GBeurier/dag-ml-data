# Developing dag-ml-data with a coding agent

This guide is for contributors using a coding agent in a local checkout. Give
the agent one concrete contract, projection or provider change, including the
input shape, expected behavior and any compatibility requirement. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [Development](docs/DEVELOPMENT.md).
Include the relevant public contract and a small redistributable or synthetic
fixture. Public guides and the repository's tests are sufficient for a fresh
checkout.

## Give the agent the right context

- For a projection, start with the [projection contribution example](docs/PROJECTION_CONTRIBUTION.md).
  Specify input and output representations, axes, dtype, mask and identity
  rules, and whether the operation is lossy or fitted. Ask the agent to trace
  registration and planning. An executable projection also needs a host test
  of materialization and selected output.
- For a provider change, give the agent the [source payload guide](docs/SOURCE_PAYLOADS.md)
  and the [ABI ownership rules](docs/ABI.md#ownership-rules). Ask it to follow
  the public constructor, view selection, the buffers or handles returned
  to the caller, and the operations that release each resource.
- For a shared contract, give it the [contract inventory](docs/contracts/README.md)
  and the compatible DAG checkout. Include any required compatibility refusal.
  Keep numerical execution and fold scheduling with their respective owners.

A prompt for a projection contribution:

> Add a planning fixture for the supplied representation conversion. Preserve
> typed sample IDs, axes and validity. Verify the planned adapter version and
> parameters, and show how the planner refuses the operation under the default
> policy. Use the existing provider lifecycle where applicable. Report the
> public paths and the commands you exercised.

## Run and review the work

For the adapter example and a contract check in a standalone checkout:

```sh
cargo test --locked -p dag-ml-data-core --test adapter_contribution
python3 scripts/validate_contracts.py
```

For shared changes, run the paired checks described in
[Development](docs/DEVELOPMENT.md). For C ABI changes, use the C-header and
provider tests in [CONTRIBUTING.md](CONTRIBUTING.md). Ask the agent to identify
changed schema, ABI, fingerprint or fit-scope behavior. Review the selected
observations and exact payloads against the fixture, including the lifecycle
and any expected refusal. Record the commands and skips in the PR.

Keep personal agent instructions in ignored `AGENTS.md` or `CLAUDE.md`.
Store private plans and audit notes under ignored `docs/_private/`.
