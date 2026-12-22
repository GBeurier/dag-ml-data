//! A fingerprint changes with the data, the identities and the relations, and with nothing else.
//! The expected digests come from a Python script that only uses `json`, `struct` and `hashlib`
//! on the documented byte layout; no digest was copied from this package.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data_core::{
    sample_relation_fingerprint, AugmentationMetadata, CoordinatorRelation, CoordinatorRelationSet,
    GroupId, NumericFeatureBuffer, NumericFeatureMatrixF64, ObservationId, OriginId, RepetitionId,
    RepresentationId, SampleId, SampleRelation, SampleRelationTable, SourceId, TargetId,
};
use serde_json::json;

/// SHA-256 of `{"rows":[...]}`, compact JSON, rows sorted by observation ID.
const RELATIONS_SHA256: &str = "0b6d217b5da79ac9a599e3f9c75e4e32b97a93901b06d377b007bd7a796fe650";
/// SHA-256 of the compact JSON list of records, sorted by unit ID.
const COORDINATOR_SHA256: &str = "e064054846bfe5d9367cbadc56729b9f12384c91544f2d5a3730a0c88478c85e";
/// SHA-256 of the byte layout that `NumericFeatureBuffer::fingerprint` documents.
const BUFFER_SHA256: &str = "4c6325dfccec64db450d80c76469653bc62340c5ba046edc50bde634fa22cf0b";

fn row(
    observation_id: &str,
    sample_id: &str,
    source: &str,
    group: &str,
    rep: &str,
) -> SampleRelation {
    SampleRelation {
        observation_id: ObservationId::new(observation_id).unwrap(),
        sample_id: SampleId::new(sample_id).unwrap(),
        source_id: Some(SourceId::new(source).unwrap()),
        target_id: Some(TargetId::new("y").unwrap()),
        group_id: Some(GroupId::new(group).unwrap()),
        origin_id: None,
        repetition_id: Some(RepetitionId::new(rep).unwrap()),
        augmented: false,
        excluded: false,
        metadata: BTreeMap::from([("site".to_string(), json!("north"))]),
        tags: Vec::new(),
        augmentation: None,
    }
}

fn relations() -> SampleRelationTable {
    let mut augmented = row("B.S1.0.aug", "S1", "B", "g1", "0");
    augmented.origin_id = Some(OriginId::new("B.S1.0").unwrap());
    augmented.augmented = true;
    SampleRelationTable {
        rows: vec![
            row("A.S1.0", "S1", "A", "g1", "0"),
            row("A.S1.1", "S1", "A", "g1", "1"),
            row("A.S2.0", "S2", "A", "g2", "0"),
            row("B.S1.0", "S1", "B", "g1", "0"),
            augmented,
            row("B.S2.0", "S2", "B", "g2", "0"),
        ],
    }
}

#[test]
fn relation_fingerprint_does_not_depend_on_row_order() {
    let table = relations();
    assert_eq!(
        sample_relation_fingerprint(&table).unwrap(),
        RELATIONS_SHA256
    );
    for shift in 1..table.rows.len() {
        let mut moved = table.clone();
        moved.rows.rotate_left(shift);
        assert_eq!(
            sample_relation_fingerprint(&moved).unwrap(),
            RELATIONS_SHA256
        );
        moved.rows.reverse();
        assert_eq!(
            sample_relation_fingerprint(&moved).unwrap(),
            RELATIONS_SHA256
        );
    }
}

#[test]
fn relation_fingerprint_changes_with_each_field() {
    type Change = fn(&mut Vec<SampleRelation>);
    let changes: [(&str, Change); 14] = [
        ("observation", |rows| {
            rows[0].observation_id = ObservationId::new("A.S1.9").unwrap();
        }),
        ("sample", |rows| {
            rows[0].sample_id = SampleId::new("S9").unwrap();
        }),
        ("source", |rows| {
            rows[0].source_id = Some(SourceId::new("B").unwrap());
        }),
        ("target", |rows| {
            rows[0].target_id = Some(TargetId::new("z").unwrap());
        }),
        ("group of the two rows of S2", |rows| {
            rows[2].group_id = Some(GroupId::new("g3").unwrap());
            rows[5].group_id = Some(GroupId::new("g3").unwrap());
        }),
        ("repetition", |rows| {
            rows[1].repetition_id = Some(RepetitionId::new("7").unwrap());
        }),
        ("origin", |rows| {
            rows[4].origin_id = Some(OriginId::new("A.S1.0").unwrap());
        }),
        ("augmented", |rows| {
            rows[4].augmented = false;
            rows[4].origin_id = None;
        }),
        ("excluded", |rows| rows[5].excluded = true),
        ("metadata", |rows| {
            rows[5].metadata.insert("site".to_string(), json!("south"));
        }),
        ("tags", |rows| rows[5].tags = vec!["review".to_string()]),
        ("augmentation", |rows| {
            rows[4].augmentation = Some(AugmentationMetadata {
                transform_id: "noise".to_string(),
                params_fingerprint: None,
                metadata: BTreeMap::new(),
            });
        }),
        ("one repetition less", |rows| {
            rows.remove(1);
        }),
        ("one repetition more", |rows| {
            rows.push(row("A.S1.2", "S1", "A", "g1", "2"));
        }),
    ];
    let mut digests = BTreeSet::from([RELATIONS_SHA256.to_string()]);
    for (name, change) in changes {
        let mut table = relations();
        change(&mut table.rows);
        let digest = sample_relation_fingerprint(&table).unwrap();
        assert!(digests.insert(digest), "{name} does not change the digest");
    }
}

fn coordinator_relations() -> CoordinatorRelationSet {
    let relation = |observation: &str, sample: &str, group: &str| {
        let mut value = CoordinatorRelation::new(
            ObservationId::new(observation).unwrap(),
            SampleId::new(sample).unwrap(),
        );
        value.group_id = Some(GroupId::new(group).unwrap());
        value
    };
    let mut augmented = relation("obs.b", "S1", "g1");
    augmented.origin_sample_id = Some(SampleId::new("S1").unwrap());
    augmented.is_augmented = true;
    CoordinatorRelationSet {
        records: vec![
            relation("obs.a", "S1", "g1"),
            augmented,
            relation("obs.c", "S2", "g2"),
        ],
    }
}

#[test]
fn coordinator_relation_fingerprint_does_not_depend_on_row_order() {
    let mut relations = coordinator_relations();
    assert_eq!(relations.fingerprint().unwrap(), COORDINATOR_SHA256);
    relations.records.reverse();
    assert_eq!(relations.fingerprint().unwrap(), COORDINATOR_SHA256);

    relations.records[0].group_id = Some(GroupId::new("g1").unwrap());
    assert_ne!(relations.fingerprint().unwrap(), COORDINATOR_SHA256);
}

fn matrix() -> NumericFeatureMatrixF64 {
    NumericFeatureMatrixF64 {
        feature_set_id: "x".to_string(),
        representation_id: RepresentationId::new("tabular_numeric").unwrap(),
        feature_names: vec!["f0".to_string(), "f1".to_string()],
        observation_ids: ["obs.a", "obs.b", "obs.c"]
            .map(|id| ObservationId::new(id).unwrap())
            .to_vec(),
        values: vec![1.0, 10.0, 2.0, 0.0, 3.0, 30.0],
        validity_mask: Some(vec![true, true, true, false, true, true]),
    }
}

fn digest(matrix: NumericFeatureMatrixF64) -> String {
    NumericFeatureBuffer::from_f64_matrix(matrix)
        .unwrap()
        .fingerprint()
        .unwrap()
}

#[test]
fn feature_fingerprint_is_the_sha256_of_the_documented_bytes() {
    assert_eq!(digest(matrix()), BUFFER_SHA256);

    // The number under a masked cell is not data.
    let mut other_masked_number = matrix();
    other_masked_number.values[3] = 99.0;
    assert_eq!(digest(other_masked_number), BUFFER_SHA256);
}

#[test]
fn feature_fingerprint_changes_with_values_and_row_identities() {
    // The smallest possible change of one number.
    let mut next_number = matrix();
    next_number.values[0] = f64::from_bits(1.0f64.to_bits() + 1);
    // The same numbers, but the spectra of obs.a and obs.c are exchanged.
    let mut exchanged_rows = matrix();
    exchanged_rows.observation_ids.swap(0, 2);
    let mut renamed_row = matrix();
    renamed_row.observation_ids[1] = ObservationId::new("obs.d").unwrap();
    let mut visible_cell = matrix();
    visible_cell.validity_mask = None;

    let mut digests = BTreeSet::from([BUFFER_SHA256.to_string()]);
    for changed in [next_number, exchanged_rows, renamed_row, visible_cell] {
        assert!(digests.insert(digest(changed)));
    }
}
