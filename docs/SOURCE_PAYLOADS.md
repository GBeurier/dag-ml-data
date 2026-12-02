# Packed series and mixed tables

The unreleased Rust source payload APIs project exact observations in the
order of a DMD view's relations. A host keeps a `PackedSeries` or `MixedTable`
alongside its provider and calls `project` over the relations returned for
the current view handle. The selected source and observation IDs must match
the payload. Sample IDs come from the relations. Releasing a view through the
provider prevents further projections through that handle. The returned
blocks own their values.

## Packed series

`PackedSeriesData` carries one sequence per observation. Offsets measured in
time points bracket each sequence. Numeric values are f64 in time-major order
with a fixed channel count per point. Time coordinates, if present, are finite
f64 values in strict ascending order within each sequence. Units and ordered
channel names stay with the data.

Sequence presence and cell validity are independent. Equal offsets describe
an empty sequence. The presence flag tells whether that sequence was supplied.
A validity mask, when supplied, has one flag per channel value. This preserves
valid zeros and signed zeros when another cell is missing. A view rebuilds the
offsets without padding, truncation, resampling or conversion.

## Mixed tables

A `MixedTable` stores ordered boolean, signed i64, finite f64, text or
categorical columns. Each field can carry a unit and a validity mask. For
categorical columns, codes index an ordered declared vocabulary. A view keeps
column order, exact typed values and masks. Fields with different types stay
separate in the same row order.

The owned projection blocks serialize with `schema_version: 1`. The current
profile is Rust-only and uses the existing provider lifecycle and representation
IDs. File serialization and cross-language bindings need their own versioned
contracts and tests.

```bash
cargo test --locked -p dag-ml-data-core --test source_payload
```
