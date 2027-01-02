//! Shared V2 cohort identity. Phase scheduling and fitting policy belong to DAG.
use crate::coordinator::validate_fingerprint;
use crate::shared::Check;
use crate::{CoordinatorRelation, CoordinatorRelationSet, DataError, Result, SampleId, Shared};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::ops::{Deref, DerefMut};

/// The only roles that rows outside the cross-validation may have. The role says whether they
/// may carry targets that count in a score.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictCohortRole {
    ExternalTest,
    Inference,
}

/// The rows of a prediction. Its owners share it, and it is checked once: a change makes a copy when
/// it has another owner, and is checked again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PredictCohort(Shared<PredictCohortFields>);

/// What a [`PredictCohort`] holds. Its rows never supplement the training relations: cross-validation,
/// OOF, selection and training read those only. The lists of physical and origin samples keep
/// a producer from changing the cohort by dropping or reordering relation records.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictCohortFields {
    pub role: PredictCohortRole,
    pub physical_sample_ids: Vec<SampleId>,
    pub origin_sample_ids: Vec<SampleId>,
    pub target_names: Vec<String>,
    pub relation_fingerprint: String,
    pub relations: Shared<CoordinatorRelationSet>,
    pub data_content_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_content_fingerprint: Option<String>,
    pub cohort_fingerprint: String,
}

impl From<PredictCohortFields> for PredictCohort {
    fn from(fields: PredictCohortFields) -> Self {
        Self(fields.into())
    }
}

#[derive(Serialize)]
struct FingerprintInput<'a> {
    role: PredictCohortRole,
    physical_sample_ids: &'a [SampleId],
    origin_sample_ids: &'a [SampleId],
    target_names: &'a [String],
    relation_fingerprint: &'a str,
    relations: &'a CoordinatorRelationSet,
    data_content_fingerprint: &'a str,
    target_content_fingerprint: Option<&'a str>,
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(DataError::Validation(message.into()))
}

/// The sample that a row comes from.
fn origin(row: &CoordinatorRelation) -> &SampleId {
    row.origin_sample_id.as_ref().unwrap_or(&row.sample_id)
}

fn sorted<'a>(ids: impl Iterator<Item = &'a SampleId>) -> Vec<SampleId> {
    let ids = ids.collect::<BTreeSet<_>>();
    ids.into_iter().cloned().collect()
}

impl Deref for PredictCohort {
    type Target = PredictCohortFields;
    fn deref(&self) -> &PredictCohortFields {
        &self.0
    }
}

impl DerefMut for PredictCohort {
    fn deref_mut(&mut self) -> &mut PredictCohortFields {
        &mut self.0
    }
}

impl Check for PredictCohortFields {
    type Error = DataError;
    fn check(&self) -> Result<()> {
        validate_fingerprint("predict cohort", &self.cohort_fingerprint)?;
        if self.cohort_fingerprint != self.compute_fingerprint()? {
            return invalid("predict cohort fingerprint does not match canonical content");
        }
        Ok(())
    }

    fn compute_fingerprint(&self) -> Result<String> {
        self.validate_members()?;
        crate::fingerprint::typed_fingerprint(&FingerprintInput {
            role: self.role,
            physical_sample_ids: &self.physical_sample_ids,
            origin_sample_ids: &self.origin_sample_ids,
            target_names: &self.target_names,
            relation_fingerprint: &self.relation_fingerprint,
            relations: &self.relations,
            data_content_fingerprint: &self.data_content_fingerprint,
            target_content_fingerprint: self.target_content_fingerprint.as_deref(),
        })
    }
}

impl PredictCohortFields {
    fn validate_members(&self) -> Result<()> {
        for (label, ids) in [
            ("physical_sample_ids", &self.physical_sample_ids),
            ("origin_sample_ids", &self.origin_sample_ids),
        ] {
            if ids.is_empty() {
                return invalid(format!("predict cohort {label} must not be empty"));
            }
            if ids.windows(2).any(|pair| pair[0] >= pair[1]) {
                return invalid(format!(
                    "predict cohort {label} must be strictly sorted and unique"
                ));
            }
        }
        // The rows that a recipe without a model holds out have no target to name.
        let scored =
            self.role == PredictCohortRole::Inference || self.target_content_fingerprint.is_some();
        if self.target_names.is_empty() && scored {
            return invalid("predict cohort target_names must be a non-empty list");
        }
        let mut names = HashSet::new();
        for (index, name) in self.target_names.iter().enumerate() {
            if name.trim().is_empty() {
                return invalid(format!(
                    "predict cohort target_names[{index}] must be a non-empty string"
                ));
            }
            if !names.insert(name) {
                return invalid(format!(
                    "predict cohort target_names contains duplicate `{name}`"
                ));
            }
        }
        validate_fingerprint("predict cohort relation", &self.relation_fingerprint)?;
        validate_fingerprint(
            "predict cohort data content",
            &self.data_content_fingerprint,
        )?;
        if let Some(target) = &self.target_content_fingerprint {
            validate_fingerprint("predict cohort target content", target)?;
        }
        match (self.role, &self.target_content_fingerprint) {
            (PredictCohortRole::ExternalTest, None) if !self.target_names.is_empty() => {
                return invalid("external_test predict cohort requires target_content_fingerprint")
            }
            (PredictCohortRole::Inference, Some(_)) => {
                return invalid(
                    "inference predict cohort must not carry target_content_fingerprint",
                )
            }
            _ => {}
        }
        self.relations.validate()?;
        // Synthetic rows are never scored as external test evidence.
        if self.role == PredictCohortRole::ExternalTest {
            if let Some(record) = self.relations.records.iter().find(|r| r.is_augmented) {
                return invalid(format!(
                    "external_test predict cohort contains augmented relation `{}`",
                    record.observation_id
                ));
            }
        }
        if self.relation_fingerprint != self.relations.fingerprint()? {
            return invalid("predict cohort relation_fingerprint does not match relations");
        }
        let records = &self.relations.records;
        let same = |ids: &[SampleId], rows: HashSet<&SampleId>| {
            ids.len() == rows.len() && ids.iter().all(|id| rows.contains(id))
        };
        if !same(
            &self.physical_sample_ids,
            records.iter().map(|row| &row.sample_id).collect(),
        ) {
            return invalid(
                "predict cohort physical_sample_ids do not exactly cover relation samples",
            );
        }
        if !same(
            &self.origin_sample_ids,
            records.iter().map(origin).collect(),
        ) {
            return invalid(
                "predict cohort origin_sample_ids do not exactly cover relation origins",
            );
        }
        Ok(())
    }
}

impl PredictCohort {
    /// Build the cohort from its relation records. They are the only source of the physical and
    /// origin identities, which are sorted sets: the cohort does not depend on the row order.
    pub fn from_relations(
        role: PredictCohortRole,
        relations: impl Into<Shared<CoordinatorRelationSet>>,
        target_names: Vec<String>,
        data_content_fingerprint: String,
        target_content_fingerprint: Option<String>,
    ) -> Result<Self> {
        let relations = relations.into();
        let mut cohort = PredictCohortFields {
            physical_sample_ids: sorted(relations.records.iter().map(|row| &row.sample_id)),
            origin_sample_ids: sorted(relations.records.iter().map(origin)),
            relation_fingerprint: relations.fingerprint()?,
            role,
            relations,
            target_names,
            data_content_fingerprint,
            target_content_fingerprint,
            cohort_fingerprint: String::new(),
        };
        cohort.cohort_fingerprint = cohort.compute_fingerprint()?;
        Ok(Self(cohort.into()))
    }

    pub fn into_fields(self) -> PredictCohortFields {
        self.0.into_value()
    }

    /// The fingerprint of its members, as `cohort_fingerprint` must be.
    pub fn fingerprint(&self) -> Result<String> {
        self.compute_fingerprint()
    }

    pub fn validate(&self) -> Result<()> {
        self.0.validate()
    }

    /// Refuse an external test that shares a physical sample, an origin or an independent unit
    /// with the training rows. Inference may predict a known sample again.
    pub fn validate_disjoint(
        &self,
        training_relations: &Shared<CoordinatorRelationSet>,
    ) -> Result<()> {
        self.validate()?;
        training_relations.validate()?;
        if self.role == PredictCohortRole::Inference {
            return Ok(());
        }
        let rows = training_relations.records.iter();
        let training = rows
            .flat_map(|row| [&row.sample_id, origin(row)])
            .collect::<HashSet<_>>();
        let mut own = self
            .physical_sample_ids
            .iter()
            .chain(&self.origin_sample_ids);
        if let Some(sample_id) = own.find(|id| training.contains(id)) {
            return invalid(format!(
                "external_test predict cohort overlaps CV relation identity closure `{sample_id}`"
            ));
        }
        if let Some((kind, label)) = training_relations.shared_specimen(&self.relations) {
            return invalid(format!(
                "external_test predict cohort shares {kind} `{label}` with the training samples"
            ));
        }
        Ok(())
    }
}
