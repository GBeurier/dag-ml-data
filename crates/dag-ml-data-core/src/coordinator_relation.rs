//! The rows of a dataset for a coordinator: which sample, source, target, group and origin
//! each observation belongs to. DAG-ML uses these types directly.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{DataError, Result};
use crate::ids::{validate_data_name, GroupId, ObservationId, SampleId, SourceId, TargetId};
use crate::shared::{Check, Shared};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinatorEntityUnitLevel {
    PhysicalSample,
    SourceSample,
    #[default]
    Observation,
    Combo,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinatorRelation {
    #[serde(default)]
    pub unit_level: CoordinatorEntityUnitLevel,
    #[serde(default)]
    pub unit_id: Option<String>,
    pub observation_id: ObservationId,
    pub sample_id: SampleId,
    #[serde(default)]
    pub source_id: Option<SourceId>,
    #[serde(default)]
    pub rep_id: Option<String>,
    #[serde(default)]
    pub target_id: Option<TargetId>,
    #[serde(default)]
    pub group_id: Option<GroupId>,
    #[serde(default)]
    pub origin_sample_id: Option<SampleId>,
    #[serde(default)]
    pub derived_unit_id: Option<String>,
    #[serde(default)]
    pub component_observation_ids: Vec<ObservationId>,
    #[serde(default)]
    pub sample_influence_weight: Option<f64>,
    #[serde(default)]
    pub quality_flag: Option<String>,
    #[serde(default)]
    pub is_augmented: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub excluded: bool,
    // The `by_metadata` and `by_tag` branch views select rows with these two. Like `excluded`,
    // they are written only when they say something, so that other rows keep their fingerprint.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn invalid<T>(message: String) -> Result<T> {
    Err(DataError::Validation(message))
}

impl CoordinatorRelation {
    pub fn new(observation_id: ObservationId, sample_id: SampleId) -> Self {
        Self {
            observation_id,
            sample_id,
            unit_level: CoordinatorEntityUnitLevel::Observation,
            unit_id: None,
            source_id: None,
            rep_id: None,
            target_id: None,
            group_id: None,
            origin_sample_id: None,
            derived_unit_id: None,
            component_observation_ids: Vec::new(),
            sample_influence_weight: None,
            quality_flag: None,
            is_augmented: false,
            excluded: false,
            metadata: BTreeMap::new(),
            tags: Vec::new(),
        }
    }

    pub fn effective_unit_id(&self) -> Result<Cow<'_, str>> {
        if let Some(unit_id) = self.text("unit_id", &self.unit_id)? {
            return Ok(unit_id.into());
        }
        match self.unit_level {
            CoordinatorEntityUnitLevel::PhysicalSample => Ok(self.sample_id.as_str().into()),
            CoordinatorEntityUnitLevel::Observation => Ok(self.observation_id.as_str().into()),
            CoordinatorEntityUnitLevel::SourceSample => match &self.source_id {
                Some(source) => Ok(format!("{}::{source}", self.sample_id).into()),
                None => invalid(format!(
                    "source-sample relation `{}` requires source_id",
                    self.observation_id
                )),
            },
            CoordinatorEntityUnitLevel::Combo => {
                match self.text("derived_unit_id", &self.derived_unit_id)? {
                    Some(unit) => Ok(unit.into()),
                    None => invalid(format!(
                        "combo relation `{}` requires derived_unit_id",
                        self.observation_id
                    )),
                }
            }
        }
    }

    fn text<'a>(&self, field: &str, value: &'a Option<String>) -> Result<Option<&'a str>> {
        let Some(value) = value.as_deref() else {
            return Ok(None);
        };
        if value.trim().is_empty() {
            return invalid(format!(
                "relation `{}` has empty {field}",
                self.observation_id
            ));
        }
        if value.chars().any(char::is_control) {
            return invalid(format!(
                "relation `{}` has a control character in {field}",
                self.observation_id
            ));
        }
        Ok(Some(value))
    }

    /// The unit of this row, once every field of the row is checked.
    fn checked_unit(&self) -> Result<Cow<'_, str>> {
        self.text("derived_unit_id", &self.derived_unit_id)?;
        self.text("quality_flag", &self.quality_flag)?;
        if let Some(rep_id) = &self.rep_id {
            validate_data_name(rep_id)?;
        }
        let weight = self.sample_influence_weight;
        if weight.is_some_and(|weight| !weight.is_finite() || weight <= 0.0) {
            return invalid(format!(
                "relation `{}` has invalid sample_influence_weight",
                self.observation_id
            ));
        }
        if self.unit_level != CoordinatorEntityUnitLevel::Combo
            && !self.component_observation_ids.is_empty()
        {
            return invalid(format!(
                "relation `{}` has component_observation_ids but is not a combo",
                self.observation_id
            ));
        }
        self.effective_unit_id()
    }

    fn check_combo(&self, rows: &RelationIndex<'_>) -> Result<()> {
        let row = &self.observation_id;
        if self.component_observation_ids.is_empty() {
            return invalid(format!(
                "combo relation `{row}` has no component observations"
            ));
        }
        if self.derived_unit_id.is_none() {
            return invalid(format!("combo relation `{row}` requires derived_unit_id"));
        }
        if let Some(origin) = &self.origin_sample_id {
            if origin != &self.sample_id {
                return invalid(format!(
                    "combo relation `{row}` origin sample `{origin}` differs from sample `{}`",
                    self.sample_id
                ));
            }
        }
        let mut components = BTreeSet::new();
        for component in &self.component_observation_ids {
            if component == row {
                return invalid(format!(
                    "combo relation `{row}` cannot list itself as a component"
                ));
            }
            if !components.insert(component) {
                return invalid(format!(
                    "combo relation `{row}` repeats component observation `{component}`"
                ));
            }
            match rows.sample_for_observation(component) {
                None => {
                    return invalid(format!(
                        "combo relation `{row}` references missing component observation `{component}`"
                    ))
                }
                Some(sample) if sample != &self.sample_id => {
                    return invalid(format!(
                        "combo relation `{row}` component observation `{component}` belongs to sample `{sample}` not `{}`",
                        self.sample_id
                    ))
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// The labels a sample shares with the samples it may not be separated from, besides its
    /// group. Every sample carries its own identity as an origin.
    pub fn hard_relations(&self) -> impl Iterator<Item = (&'static str, &str)> {
        let metadata = |key| self.metadata.get(key).and_then(serde_json::Value::as_str);
        [
            ("origin sample", Some(self.sample_id.as_str())),
            (
                "origin sample",
                self.origin_sample_id.as_ref().map(|id| id.as_str()),
            ),
            ("origin sample", metadata(DECLARED_ORIGIN_KEY)),
            ("independent unit", metadata(INDEPENDENT_UNIT_KEY)),
        ]
        .into_iter()
        .filter_map(|(kind, label)| Some((kind, label.filter(|label| !label.trim().is_empty())?)))
    }

    /// Every label that puts two samples in the same block.
    fn block_relations(&self) -> impl Iterator<Item = (&'static str, &str)> {
        let group = self.group_id.as_ref().map(|id| ("group", id.as_str()));
        group.into_iter().chain(self.hard_relations())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinatorRelationSet {
    #[serde(default)]
    pub records: Vec<CoordinatorRelation>,
}

/// Finds the rows of a [`CoordinatorRelationSet`]. Each map is made at its first use.
pub struct RelationIndex<'a> {
    records: &'a [CoordinatorRelation],
    by_observation: OnceCell<HashMap<&'a ObservationId, &'a CoordinatorRelation>>,
    /// The first row of each sample, and the number of its rows.
    by_sample: OnceCell<HashMap<&'a SampleId, (&'a CoordinatorRelation, usize)>>,
}

impl<'a> RelationIndex<'a> {
    pub fn observation(&self, observation_id: &ObservationId) -> Option<&'a CoordinatorRelation> {
        let rows = self.by_observation.get_or_init(|| {
            let mut rows = HashMap::with_capacity(self.records.len());
            for record in self.records {
                rows.entry(&record.observation_id).or_insert(record);
            }
            rows
        });
        rows.get(observation_id).copied()
    }

    pub fn sample_for_observation(&self, observation_id: &ObservationId) -> Option<&'a SampleId> {
        Some(&self.observation(observation_id)?.sample_id)
    }

    fn sample(&self, sample_id: &SampleId) -> Option<(&'a CoordinatorRelation, usize)> {
        let rows = self.by_sample.get_or_init(|| {
            let mut rows = HashMap::with_capacity(self.records.len());
            for record in self.records {
                rows.entry(&record.sample_id).or_insert((record, 0)).1 += 1;
            }
            rows
        });
        rows.get(sample_id).copied()
    }

    pub fn target_for_sample(&self, sample_id: &SampleId) -> Option<&'a TargetId> {
        self.sample(sample_id)?.0.target_id.as_ref()
    }

    pub fn group_for_sample(&self, sample_id: &SampleId) -> Option<&'a GroupId> {
        self.sample(sample_id)?.0.group_id.as_ref()
    }

    pub fn observation_count_for_sample(&self, sample_id: &SampleId) -> usize {
        self.sample(sample_id).map_or(0, |(_, count)| count)
    }
}

impl CoordinatorRelationSet {
    /// Check every row, that no two rows are the same observation or unit, and that a sample
    /// has one target and one group. An empty set is valid: the caller says if it needs rows.
    pub fn validate(&self) -> Result<()> {
        let mut observations = HashSet::with_capacity(self.records.len());
        let mut units = HashMap::with_capacity(self.records.len());
        let mut targets = HashMap::<&SampleId, &TargetId>::new();
        let mut groups = HashMap::<&SampleId, &GroupId>::new();
        for record in &self.records {
            let unit = record.checked_unit()?;
            if !observations.insert(&record.observation_id) {
                return invalid(format!(
                    "duplicate observation relation `{}`",
                    record.observation_id
                ));
            }
            if let Some(previous) = units.insert(unit, &record.observation_id) {
                return invalid(format!(
                    "relations `{previous}` and `{}` share effective unit id `{}`",
                    record.observation_id,
                    record.effective_unit_id()?
                ));
            }
            let sample = &record.sample_id;
            if let Some(target) = &record.target_id {
                if *targets.entry(sample).or_insert(target) != target {
                    return invalid(format!("sample `{sample}` maps to multiple targets"));
                }
            }
            if let Some(group) = &record.group_id {
                if *groups.entry(sample).or_insert(group) != group {
                    return invalid(format!("sample `{sample}` maps to multiple groups"));
                }
            }
        }
        let rows = self.index();
        let combo =
            |row: &&CoordinatorRelation| row.unit_level == CoordinatorEntityUnitLevel::Combo;
        let mut combos = self.records.iter().filter(combo);
        combos.try_for_each(|record| record.check_combo(&rows))
    }

    /// The identity of the rows, whatever their order. It differs from the key of the source
    /// table. Each row starts with its unit and then holds its own fields.
    pub fn fingerprint(&self) -> Result<String> {
        self.validate()?;
        self.compute_fingerprint()
    }

    /// The rows by name, for functions that look up many of them.
    pub fn index(&self) -> RelationIndex<'_> {
        RelationIndex {
            records: &self.records,
            by_observation: OnceCell::new(),
            by_sample: OnceCell::new(),
        }
    }

    /// Samples excluded from training. A sample is excluded if any of its rows is, so that it
    /// never trains through another source or repetition. It is still validated and predicted.
    pub fn excluded_sample_ids(&self) -> BTreeSet<SampleId> {
        let excluded = self.records.iter().filter(|record| record.excluded);
        excluded.map(|record| record.sample_id.clone()).collect()
    }

    pub fn sample_targets(&self) -> BTreeMap<SampleId, TargetId> {
        let target =
            |row: &CoordinatorRelation| Some((row.sample_id.clone(), row.target_id.clone()?));
        self.records.iter().filter_map(target).collect()
    }

    pub fn sample_groups(&self) -> BTreeMap<SampleId, GroupId> {
        let group =
            |row: &CoordinatorRelation| Some((row.sample_id.clone(), row.group_id.clone()?));
        self.records.iter().filter_map(group).collect()
    }

    /// The first label (its kind and its text) that a row of `other` shares with a row of
    /// this set.
    pub fn shared_specimen<'a>(&'a self, other: &'a Self) -> Option<(&'static str, &'a str)> {
        let labels = self.records.iter().flat_map(|row| row.hard_relations());
        let labels = labels.collect::<HashSet<_>>();
        let mut others = other.records.iter().flat_map(|row| row.hard_relations());
        others.find(|label| labels.contains(label))
    }

    /// Block of every sample that no fold may separate: samples joined by a group, an
    /// independent unit or an origin, transitively. Declared groups keep their own labels in
    /// `group_id`; a block that joins several groups takes the smallest of them. Empty when
    /// there are no groups and every sample stands alone.
    pub fn split_blocks(&self) -> Result<BTreeMap<SampleId, GroupId>> {
        let samples = self.records.iter().map(|record| &record.sample_id);
        let samples = Vec::from_iter(samples.collect::<BTreeSet<_>>());
        let positions = samples.iter().copied().zip(0..).collect::<HashMap<_, _>>();
        let mut labels = vec![Vec::new(); samples.len()];
        for record in &self.records {
            labels[positions[&record.sample_id]].extend(record.block_relations());
        }
        let blocks = joined_blocks(labels.into_iter());
        let groups = self.sample_groups();
        let alone = |(index, block): (usize, &usize)| index == *block;
        if groups.is_empty() && blocks.iter().enumerate().all(alone) {
            return Ok(BTreeMap::new());
        }
        // One kind of label throughout: groups when every sample has one.
        let grouped = groups.len() == samples.len();
        let mut labels = HashMap::<usize, &str>::new();
        for (sample, block) in samples.iter().zip(&blocks) {
            let label = if grouped {
                groups[*sample].as_str()
            } else {
                sample.as_str()
            };
            labels
                .entry(*block)
                .and_modify(|current| *current = label.min(current))
                .or_insert(label);
        }
        let mut names = HashMap::with_capacity(labels.len());
        for (block, label) in labels {
            names.insert(block, GroupId::new(label)?);
        }
        let rows = samples.iter().zip(&blocks);
        Ok(rows
            .map(|(sample, block)| ((*sample).clone(), names[block].clone()))
            .collect())
    }
}

impl Shared<CoordinatorRelationSet> {
    /// The records of `samples`, in the order of this set. It is this set when all stay.
    pub fn of_samples<'a>(&self, samples: impl IntoIterator<Item = &'a SampleId>) -> Self {
        let samples = samples.into_iter().collect::<HashSet<_>>();
        let kept = |record: &&CoordinatorRelation| samples.contains(&record.sample_id);
        if self.records.iter().all(|record| kept(&record)) {
            return self.clone();
        }
        let records = self.records.iter().filter(kept).cloned().collect();
        CoordinatorRelationSet { records }.into()
    }
}

impl Check for CoordinatorRelationSet {
    type Error = DataError;

    fn check(&self) -> Result<()> {
        self.validate()
    }

    fn compute_fingerprint(&self) -> Result<String> {
        let mut rows = Vec::with_capacity(self.records.len());
        for record in &self.records {
            rows.push((record.effective_unit_id()?, record));
        }
        rows.sort_by(|(left_unit, left), (right_unit, right)| {
            let left = (left_unit, &left.observation_id, &left.sample_id);
            left.cmp(&(right_unit, &right.observation_id, &right.sample_id))
        });
        let mut digest = Sha256::new();
        for (index, (unit, record)) in rows.into_iter().enumerate() {
            digest.update(if index == 0 { "[" } else { "," });
            digest.update(r#"{"effective_unit_id":"#);
            digest.update(serde_json::to_vec(&unit)?);
            digest.update(",");
            // The fields of the row, without its first brace.
            digest.update(&crate::stable_json::to_vec(record)?[1..]);
        }
        digest.update(if self.records.is_empty() { "[]" } else { "]" });
        Ok(crate::fingerprint::to_hex(&digest.finalize()))
    }
}

/// The block of each item: the first of the items that share a label with it, directly or
/// through others.
pub fn joined_blocks<'a>(
    items: impl ExactSizeIterator<Item = impl IntoIterator<Item = (&'a str, &'a str)>>,
) -> Vec<usize> {
    fn root(parents: &mut [usize], mut index: usize) -> usize {
        while parents[index] != index {
            parents[index] = parents[parents[index]];
            index = parents[index];
        }
        index
    }
    let mut parents = (0..items.len()).collect::<Vec<usize>>();
    let mut first = HashMap::<(&str, &str), usize>::new();
    for (item, labels) in items.enumerate() {
        for label in labels {
            let previous = *first.entry(label).or_insert(item);
            let (previous, own) = (root(&mut parents, previous), root(&mut parents, item));
            parents[own.max(previous)] = own.min(previous);
        }
    }
    (0..parents.len())
        .map(|index| root(&mut parents, index))
        .collect()
}

/// The number of independent samples among rows. `labels` holds, for each row, its sample, its
/// origin, its group and its unit: rows that share one, directly or through others, count once.
pub fn independent_samples(labels: &[Vec<(&str, &str)>]) -> usize {
    let blocks = joined_blocks(labels.iter().map(|row| row.iter().copied()));
    blocks.into_iter().collect::<BTreeSet<_>>().len()
}

/// Relation metadata naming the experimental unit a sample was measured on.
pub const INDEPENDENT_UNIT_KEY: &str = "independent_unit_id";
/// Relation metadata naming a declared origin that `group_id` does not carry.
/// Unlike `origin_sample_id`, the origin need not be a sample of the cohort.
pub const DECLARED_ORIGIN_KEY: &str = "io.origin_id";
