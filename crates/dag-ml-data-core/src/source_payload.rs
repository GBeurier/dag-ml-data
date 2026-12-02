//! Observation-keyed packed series and mixed tables.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{CoordinatorRelationSet, DataError, ObservationId, Result, SampleId, SourceId};

/// Version of the Rust packed series and mixed table projection DTOs.
pub const SOURCE_PAYLOAD_SCHEMA_VERSION: u32 = 1;

/// Packed f64 points, with channel varying fastest within each time point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackedSeriesData {
    /// Point boundaries, with one more boundary than observation rows.
    pub offsets: Vec<usize>,
    /// Number of values at each point.
    pub channel_count: usize,
    /// Optional ordered channel names.
    pub channel_names: Option<Vec<String>>,
    /// Optional ordered units, one per channel.
    pub channel_units: Option<Vec<Option<String>>>,
    /// Whether a sequence was present for each observation row.
    pub presence: Vec<bool>,
    /// One validity flag per channel value. Absence means every cell is valid.
    pub validity: Option<Vec<bool>>,
    /// Contiguous time-major values.
    pub values: Vec<f64>,
    /// Optional f64 coordinates in packed point order.
    pub time: Option<Vec<f64>>,
    /// Time coordinate unit when declared.
    pub time_unit: Option<String>,
}

/// Immutable series with an observation index shared by all its projections.
#[derive(Clone, Debug)]
pub struct PackedSeries {
    index: ObservationIndex,
    data: PackedSeriesData,
}

/// Packed payload in view relation order. Offsets restart at zero.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PackedSeriesBlock {
    /// Projection DTO version.
    pub schema_version: u32,
    /// Source of the selected series.
    pub source_id: SourceId,
    /// Exact observation IDs in projection order.
    pub observation_ids: Vec<ObservationId>,
    /// Sample IDs supplied by the view.
    pub sample_ids: Vec<SampleId>,
    /// Projected rows in the same order as both ID vectors.
    pub data: PackedSeriesData,
}

impl PackedSeries {
    /// Construct a series from validated fixed-width points and observation IDs.
    ///
    /// Equal offsets describe an empty row. The separate presence mask
    /// distinguishes a present empty sequence from an absent sequence.
    pub fn new(
        source_id: SourceId,
        observations: Vec<ObservationId>,
        data: PackedSeriesData,
    ) -> Result<Self> {
        let points = data.offsets.last().copied().unwrap_or_default();
        if data.channel_count == 0
            || data.offsets.len().checked_sub(1) != Some(observations.len())
            || data.offsets.first() != Some(&0)
            || data.offsets.windows(2).any(|range| range[0] > range[1])
            || data.presence.len() != observations.len()
            || points.checked_mul(data.channel_count) != Some(data.values.len())
            || data
                .validity
                .as_ref()
                .is_some_and(|mask| mask.len() != data.values.len())
            || data.values.iter().any(|value| !value.is_finite())
        {
            return Err(invalid(
                &source_id,
                "packed series offsets, channel values or masks are invalid",
            ));
        }
        if data
            .channel_names
            .as_ref()
            .is_some_and(|names| names.len() != data.channel_count || !unique_labels(names))
            || data.channel_units.as_ref().is_some_and(|units| {
                units.len() != data.channel_count
                    || units.iter().flatten().any(|unit| unit.trim().is_empty())
            })
        {
            return Err(invalid(
                &source_id,
                "packed series channel names or units are invalid",
            ));
        }
        if data
            .time_unit
            .as_ref()
            .is_some_and(|unit| unit.trim().is_empty())
            || data.time.as_ref().is_some_and(|time| {
                time.len() != points
                    || time.iter().any(|value| !value.is_finite())
                    || data.offsets.windows(2).any(|range| {
                        time[range[0]..range[1]]
                            .windows(2)
                            .any(|pair| pair[0] >= pair[1])
                    })
            })
        {
            return Err(invalid(
                &source_id,
                "packed series time must be finite and ordered within each row",
            ));
        }
        Ok(Self {
            index: ObservationIndex::new(source_id, observations)?,
            data,
        })
    }

    /// Source identity matched against the projection's relations.
    pub fn source_id(&self) -> &SourceId {
        &self.index.source_id
    }

    /// Select and reorder observations by DMD relations, preserving offsets,
    /// exact values, time, sequence presence and cell validity.
    pub fn project(&self, relations: &CoordinatorRelationSet) -> Result<PackedSeriesBlock> {
        let rows = self.index.select(relations)?;
        let mut offsets = vec![0];
        let mut values = Vec::new();
        let mut time = self.data.time.as_ref().map(|_| Vec::new());
        let mut validity = self.data.validity.as_ref().map(|_| Vec::new());
        for &row in &rows {
            let start = self.data.offsets[row];
            let end = self.data.offsets[row + 1];
            let cells = start * self.data.channel_count..end * self.data.channel_count;
            values.extend_from_slice(&self.data.values[cells.clone()]);
            if let Some((output, mask)) = validity.as_mut().zip(self.data.validity.as_ref()) {
                output.extend_from_slice(&mask[cells]);
            }
            if let Some((output, coords)) = time.as_mut().zip(self.data.time.as_ref()) {
                output.extend_from_slice(&coords[start..end]);
            }
            offsets.push(values.len() / self.data.channel_count);
        }
        Ok(PackedSeriesBlock {
            schema_version: SOURCE_PAYLOAD_SCHEMA_VERSION,
            source_id: self.source_id().clone(),
            observation_ids: relations
                .records
                .iter()
                .map(|row| row.observation_id.clone())
                .collect(),
            sample_ids: relations
                .records
                .iter()
                .map(|row| row.sample_id.clone())
                .collect(),
            data: PackedSeriesData {
                offsets,
                channel_count: self.data.channel_count,
                channel_names: self.data.channel_names.clone(),
                channel_units: self.data.channel_units.clone(),
                presence: select(&self.data.presence, &rows),
                validity,
                values,
                time,
                time_unit: self.data.time_unit.clone(),
            },
        })
    }
}

/// Column storage for a mixed table. Categorical codes index the ordered vocabulary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MixedColumnValues {
    Boolean {
        values: Vec<bool>,
    },
    Integer {
        values: Vec<i64>,
    },
    Float {
        values: Vec<f64>,
    },
    Text {
        values: Vec<String>,
    },
    Categorical {
        vocabulary: Vec<String>,
        codes: Vec<usize>,
    },
}

impl MixedColumnValues {
    fn len(&self) -> usize {
        match self {
            Self::Boolean { values } => values.len(),
            Self::Integer { values } => values.len(),
            Self::Float { values } => values.len(),
            Self::Text { values } => values.len(),
            Self::Categorical { codes, .. } => codes.len(),
        }
    }

    fn select(&self, rows: &[usize]) -> Self {
        match self {
            Self::Boolean { values } => Self::Boolean {
                values: select(values, rows),
            },
            Self::Integer { values } => Self::Integer {
                values: select(values, rows),
            },
            Self::Float { values } => Self::Float {
                values: select(values, rows),
            },
            Self::Text { values } => Self::Text {
                values: select(values, rows),
            },
            Self::Categorical { vocabulary, codes } => Self::Categorical {
                vocabulary: vocabulary.clone(),
                codes: select(codes, rows),
            },
        }
    }
}

/// One ordered table field with independent nullability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixedColumn {
    /// Exact field name.
    pub name: String,
    /// Measurement unit if known.
    pub unit: Option<String>,
    /// One flag per observation row. Absence means every value is observed.
    pub validity: Option<Vec<bool>>,
    /// Dtype-specific column storage.
    pub data: MixedColumnValues,
}

/// Immutable mixed table keyed by exact observation identity.
#[derive(Clone, Debug)]
pub struct MixedTable {
    index: ObservationIndex,
    columns: Vec<MixedColumn>,
}

/// Typed columns in view relation order, with field order and masks preserved.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MixedTableBlock {
    /// Projection DTO version.
    pub schema_version: u32,
    /// Source of the selected table.
    pub source_id: SourceId,
    /// Exact observation IDs in projection order.
    pub observation_ids: Vec<ObservationId>,
    /// Sample IDs supplied by the view.
    pub sample_ids: Vec<SampleId>,
    /// Declared column order.
    pub columns: Vec<MixedColumn>,
}

impl MixedTable {
    /// Construct a table from dtype-specific columns sharing one row identity index.
    pub fn new(
        source_id: SourceId,
        observations: Vec<ObservationId>,
        columns: Vec<MixedColumn>,
    ) -> Result<Self> {
        let mut names = BTreeSet::new();
        if columns.is_empty() {
            return Err(invalid(&source_id, "mixed table has no columns"));
        }
        for column in &columns {
            if column.name.trim().is_empty()
                || !names.insert(&column.name)
                || column
                    .unit
                    .as_ref()
                    .is_some_and(|unit| unit.trim().is_empty())
                || column.data.len() != observations.len()
                || column
                    .validity
                    .as_ref()
                    .is_some_and(|mask| mask.len() != observations.len())
            {
                return Err(invalid(
                    &source_id,
                    &format!(
                        "mixed table column `{}` has an invalid name, unit, length or mask",
                        column.name
                    ),
                ));
            }
            match &column.data {
                MixedColumnValues::Float { values }
                    if values.iter().any(|value| !value.is_finite()) =>
                {
                    return Err(invalid(
                        &source_id,
                        &format!("mixed column `{}` contains a nonfinite value", column.name),
                    ));
                }
                MixedColumnValues::Categorical { vocabulary, codes }
                    if vocabulary.is_empty()
                        || !unique_labels(vocabulary)
                        || codes.iter().any(|code| *code >= vocabulary.len()) =>
                {
                    return Err(invalid(
                        &source_id,
                        &format!(
                            "mixed column `{}` has an invalid categorical vocabulary or code",
                            column.name
                        ),
                    ));
                }
                _ => {}
            }
        }
        Ok(Self {
            index: ObservationIndex::new(source_id, observations)?,
            columns,
        })
    }

    /// Source identity matched against the projection's relations.
    pub fn source_id(&self) -> &SourceId {
        &self.index.source_id
    }

    /// Select and reorder observations without dtype coercion or imputation.
    pub fn project(&self, relations: &CoordinatorRelationSet) -> Result<MixedTableBlock> {
        let rows = self.index.select(relations)?;
        Ok(MixedTableBlock {
            schema_version: SOURCE_PAYLOAD_SCHEMA_VERSION,
            source_id: self.source_id().clone(),
            observation_ids: relations
                .records
                .iter()
                .map(|row| row.observation_id.clone())
                .collect(),
            sample_ids: relations
                .records
                .iter()
                .map(|row| row.sample_id.clone())
                .collect(),
            columns: self
                .columns
                .iter()
                .map(|column| MixedColumn {
                    name: column.name.clone(),
                    unit: column.unit.clone(),
                    validity: column.validity.as_ref().map(|mask| select(mask, &rows)),
                    data: column.data.select(&rows),
                })
                .collect(),
        })
    }
}

#[derive(Clone, Debug)]
struct ObservationIndex {
    source_id: SourceId,
    rows: BTreeMap<ObservationId, usize>,
}

impl ObservationIndex {
    fn new(source_id: SourceId, observations: Vec<ObservationId>) -> Result<Self> {
        let count = observations.len();
        let rows = observations
            .into_iter()
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect::<BTreeMap<_, _>>();
        if count == 0 || count != rows.len() {
            return Err(invalid(
                &source_id,
                "payload requires distinct observation IDs",
            ));
        }
        Ok(Self { source_id, rows })
    }

    fn select(&self, relations: &CoordinatorRelationSet) -> Result<Vec<usize>> {
        relations.validate()?;
        relations
            .records
            .iter()
            .map(|relation| {
                if relation.source_id.as_ref() != Some(&self.source_id) {
                    return Err(invalid(
                        &self.source_id,
                        "view includes a relation from another source",
                    ));
                }
                self.rows
                    .get(&relation.observation_id)
                    .copied()
                    .ok_or_else(|| {
                        invalid(
                            &self.source_id,
                            &format!(
                                "payload has no row for observation `{}`",
                                relation.observation_id
                            ),
                        )
                    })
            })
            .collect()
    }
}

fn select<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&row| values[row].clone()).collect()
}

fn unique_labels(labels: &[String]) -> bool {
    let mut seen = BTreeSet::new();
    labels
        .iter()
        .all(|label| !label.trim().is_empty() && seen.insert(label))
}

fn invalid(source_id: &SourceId, detail: &str) -> DataError {
    DataError::Validation(format!("source `{source_id}` {detail}"))
}
