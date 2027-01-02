//! Relations are read by sample, group, target and origin ID, never by row position.
//! Every expected value is counted by hand.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data_core::{
    coordinator_relations_from_sample_table, AugmentationMetadata, CoordinatorEntityUnitLevel,
    CoordinatorRelation, CoordinatorRelationSet, FoldAssignment, FoldPartitionMode, FoldSet,
    FoldTrainExclusion, GroupId, ObservationId, OriginId, PredictCohort, PredictCohortRole,
    RepetitionId, SampleId, SampleRelation, SampleRelationTable, Shared, SourceId, TargetId,
};
use serde_json::json;

fn sample(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}

fn samples(values: &[&str]) -> Vec<SampleId> {
    values.iter().map(|value| sample(value)).collect()
}

fn row(observation_id: &str, sample_id: &str) -> SampleRelation {
    SampleRelation {
        observation_id: ObservationId::new(observation_id).unwrap(),
        sample_id: sample(sample_id),
        source_id: None,
        target_id: None,
        group_id: None,
        origin_id: None,
        repetition_id: None,
        augmented: false,
        excluded: false,
        metadata: BTreeMap::new(),
        tags: Vec::new(),
        augmentation: None,
    }
}

fn repetition(source: &str, sample_id: &str, index: usize) -> SampleRelation {
    let mut value = row(&format!("{source}.{sample_id}.{index}"), sample_id);
    value.source_id = Some(SourceId::new(source).unwrap());
    value.repetition_id = Some(RepetitionId::new(index.to_string()).unwrap());
    value
}

fn child(observation_id: &str, sample_id: &str, origin: &str) -> SampleRelation {
    let mut value = row(observation_id, sample_id);
    value.origin_id = Some(OriginId::new(origin).unwrap());
    value.augmented = true;
    value
}

fn grouped(mut value: SampleRelation, group: &str) -> SampleRelation {
    value.group_id = Some(GroupId::new(group).unwrap());
    value
}

fn table(rows: Vec<SampleRelation>) -> SampleRelationTable {
    SampleRelationTable { rows }
}

/// Folds are given as (train, validation).
fn fold_set(sample_ids: &[&str], folds: &[(&[&str], &[&str])]) -> FoldSet {
    FoldSet {
        id: "cv".to_string(),
        sample_ids: samples(sample_ids),
        folds: folds
            .iter()
            .enumerate()
            .map(|(index, (train, validation))| FoldAssignment {
                fold_id: format!("fold{index}"),
                train_sample_ids: samples(train),
                validation_sample_ids: samples(validation),
                metadata: BTreeMap::new(),
            })
            .collect(),
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    }
}

fn refusal(rows: Vec<SampleRelation>) -> String {
    table(rows).validate().unwrap_err().to_string()
}

/// Two samples with 2, 3 and 2 repetitions in the sources A, B and C: 14 rows.
fn heterogeneous_rows() -> Vec<SampleRelation> {
    let mut rows = Vec::new();
    for sample_id in ["S1", "S2"] {
        for (source, count) in [("A", 2), ("B", 3), ("C", 2)] {
            for index in 0..count {
                rows.push(repetition(source, sample_id, index));
            }
        }
    }
    rows
}

#[test]
fn every_repetition_stays_with_its_sample_and_source() {
    let mut rows = heterogeneous_rows();
    rows.reverse();
    rows.swap(0, 9);
    let converted = coordinator_relations_from_sample_table(&table(rows)).unwrap();

    assert_eq!(converted.records.len(), 14);
    let mut repetitions = BTreeMap::<(String, String), BTreeSet<String>>::new();
    for record in &converted.records {
        let source = record.source_id.as_ref().unwrap().to_string();
        let rep = record.rep_id.clone().unwrap();
        // The observation ID spells out the identity that the row must keep.
        assert_eq!(
            record.observation_id.to_string(),
            format!("{source}.{}.{rep}", record.sample_id)
        );
        repetitions
            .entry((record.sample_id.to_string(), source))
            .or_default()
            .insert(rep);
    }
    let two = BTreeSet::from(["0".to_string(), "1".to_string()]);
    let three = BTreeSet::from(["0".to_string(), "1".to_string(), "2".to_string()]);
    for sample_id in ["S1", "S2"] {
        for (source, expected) in [("A", &two), ("B", &three), ("C", &two)] {
            assert_eq!(
                &repetitions[&(sample_id.to_string(), source.to_string())],
                expected
            );
        }
    }
    assert_eq!(repetitions.len(), 6);
}

#[test]
fn conversion_does_not_depend_on_row_order() {
    let mut first = grouped(row("obs.b", "S2"), "g2");
    first.target_id = Some(TargetId::new("y").unwrap());
    first.metadata = BTreeMap::from([("site".to_string(), json!("south"))]);
    first.tags = vec!["review".to_string()];
    let mut second = grouped(row("obs.c", "S1"), "g1");
    second.metadata = BTreeMap::from([("site".to_string(), json!("north"))]);
    // The child comes before its origin in the table.
    let augmented = grouped(child("obs.a", "S1", "obs.c"), "g1");
    let rows = vec![augmented, first, second];
    let mut reversed = rows.clone();
    reversed.reverse();

    let converted = coordinator_relations_from_sample_table(&table(rows)).unwrap();
    assert_eq!(
        converted,
        coordinator_relations_from_sample_table(&table(reversed)).unwrap()
    );

    let [a, b, c] = converted.records.as_slice() else {
        panic!("expected three records");
    };
    assert_eq!(a.observation_id.as_str(), "obs.a");
    assert_eq!(a.sample_id, sample("S1"));
    assert_eq!(a.origin_sample_id, Some(sample("S1")));
    assert!(a.is_augmented);
    assert_eq!(b.observation_id.as_str(), "obs.b");
    assert_eq!(b.sample_id, sample("S2"));
    assert_eq!(b.group_id.as_ref().unwrap().as_str(), "g2");
    assert_eq!(b.target_id.as_ref().unwrap().as_str(), "y");
    assert_eq!(b.metadata["site"], json!("south"));
    assert_eq!(b.tags, vec!["review".to_string()]);
    assert_eq!(b.origin_sample_id, None);
    assert_eq!(c.observation_id.as_str(), "obs.c");
    assert_eq!(c.metadata["site"], json!("north"));
    assert!(c.tags.is_empty());
    assert!(!c.is_augmented);
}

#[test]
fn refusals_name_the_row() {
    let duplicate = refusal(vec![
        row("obs.1", "S1"),
        row("obs.2", "S2"),
        row("obs.1", "S3"),
    ]);
    assert!(
        duplicate.contains("duplicate observation id `obs.1`"),
        "{duplicate}"
    );

    // The two groups of S1 are not in neighbouring rows.
    let groups = refusal(vec![
        grouped(row("obs.1", "S1"), "g1"),
        grouped(row("obs.2", "S2"), "g2"),
        grouped(row("obs.3", "S1"), "g3"),
    ]);
    assert!(
        groups.contains("sample `S1` appears with conflicting groups `g1` and `g3`"),
        "{groups}"
    );

    let unknown = refusal(vec![row("obs.1", "S1"), child("aug.1", "S1", "obs.9")]);
    assert!(
        unknown.contains("origin `obs.9` is not present"),
        "{unknown}"
    );

    let mut without_origin = row("aug.1", "S1");
    without_origin.augmented = true;
    let missing = refusal(vec![row("obs.1", "S1"), without_origin]);
    assert!(
        missing.contains("augmented observation `aug.1` has no origin_id"),
        "{missing}"
    );

    let mut not_augmented = child("obs.2", "S2", "obs.1");
    not_augmented.augmented = false;
    let declared = refusal(vec![row("obs.1", "S1"), not_augmented]);
    assert!(
        declared.contains("non-augmented observation `obs.2` declares origin_id"),
        "{declared}"
    );

    let own = refusal(vec![child("aug.1", "S1", "aug.1")]);
    assert!(
        own.contains("observation `aug.1` cannot be its own origin"),
        "{own}"
    );
}

#[test]
fn fold_membership_is_read_by_sample_id() {
    // S1 and S2 share a group. The rows are listed in another order than the folds.
    let relations = table(vec![
        grouped(row("obs.4", "S4"), "g3"),
        grouped(row("obs.2", "S2"), "g1"),
        grouped(row("obs.3", "S3"), "g2"),
        grouped(row("obs.1b", "S1"), "g1"),
        grouped(row("obs.1a", "S1"), "g1"),
    ]);
    let ids = ["S1", "S2", "S3", "S4"];
    relations
        .validate_fold_set(&fold_set(
            &ids,
            &[
                (&["S4", "S3"], &["S2", "S1"]),
                (&["S1", "S2"], &["S3", "S4"]),
            ],
        ))
        .unwrap();

    // By position these folds look the same, but S1 and S2 are now apart.
    let error = relations
        .validate_fold_set(&fold_set(
            &ids,
            &[
                (&["S4", "S2"], &["S3", "S1"]),
                (&["S1", "S3"], &["S2", "S4"]),
            ],
        ))
        .unwrap_err()
        .to_string();
    assert!(error.contains("fold `fold0` leaks group `g1`"), "{error}");
}

#[test]
fn fold_set_refusals_name_the_sample() {
    let relations = table(vec![row("obs.1", "S1"), row("obs.2", "S2")]);
    let missing = relations
        .validate_fold_set(&fold_set(
            &["S1", "S3"],
            &[(&["S3"], &["S1"]), (&["S1"], &["S3"])],
        ))
        .unwrap_err()
        .to_string();
    assert!(
        missing.contains("missing relation sample `S2`"),
        "{missing}"
    );

    let unknown = fold_set(&["S1", "S2"], &[(&["S2"], &["S1"]), (&["S9"], &["S2"])])
        .validate()
        .unwrap_err()
        .to_string();
    assert!(
        unknown.contains("fold `fold1` references unknown sample `S9`"),
        "{unknown}"
    );

    let repeated = fold_set(
        &["S1", "S2", "S3"],
        &[(&["S1"], &["S2", "S3"]), (&["S3"], &["S1", "S2"])],
    )
    .validate()
    .unwrap_err()
    .to_string();
    assert!(
        repeated.contains("sample `S2` appears in validation 2 time(s)"),
        "{repeated}"
    );

    let duplicate = fold_set(
        &["S1", "S2"],
        &[(&["S2", "S2"], &["S1"]), (&["S1"], &["S2"])],
    )
    .validate()
    .unwrap_err()
    .to_string();
    assert!(
        duplicate.contains("contains duplicate sample `S2`"),
        "{duplicate}"
    );
}

/// Sources are identifiers: ASCII letters and digits, `_`, `-` and `.`, from 1 to 128 bytes.
/// Rows, groups and targets have names: any text of 1 to 128 characters without control characters.
#[test]
fn identifiers_and_names_follow_the_published_rules() {
    let longest = "x".repeat(128);
    let too_long = "x".repeat(129);
    let longest_name = "\u{e9}".repeat(128);
    let unsupported = Some("unsupported characters");
    let control = Some("control character");
    let cases = [
        ("a", None, None),
        ("A-b_c.9", None, None),
        (longest.as_str(), None, None),
        (
            too_long.as_str(),
            Some("longer than 128 bytes"),
            Some("longer than 128 characters"),
        ),
        (longest_name.as_str(), Some("longer than 128 bytes"), None),
        ("", Some("identifier is empty"), Some("name is empty")),
        ("  ", unsupported, Some("name is empty")),
        ("bad:id", unsupported, None),
        ("Lot 1 \u{e9}/1", unsupported, None),
        (" a ", unsupported, None),
        ("a\\b\"c'", unsupported, None),
        ("ble\u{301}", unsupported, None),
        ("a\n", unsupported, control),
        ("a\tb", unsupported, control),
        ("a\0b", unsupported, control),
    ];
    for (value, source, expected) in cases {
        let results = [
            (source, SourceId::new(value).map(|id| id.to_string())),
            (expected, ObservationId::new(value).map(|id| id.to_string())),
            (expected, SampleId::new(value).map(|id| id.to_string())),
            (expected, TargetId::new(value).map(|id| id.to_string())),
            (expected, GroupId::new(value).map(|id| id.to_string())),
            (expected, OriginId::new(value).map(|id| id.to_string())),
            (expected, RepetitionId::new(value).map(|id| id.to_string())),
        ];
        for (expected, result) in results {
            match expected {
                None => assert_eq!(result.unwrap(), value),
                Some(reason) => {
                    let error = result.unwrap_err();
                    assert_eq!(error.code(), "invalid_identifier");
                    assert!(error.to_string().contains(reason), "{error}");
                }
            }
        }
        // The same rule applies to a table that is read from JSON.
        for field in ["observation_id", "sample_id", "group_id"] {
            let mut wire = serde_json::to_value(row("obs.1", "S1")).unwrap();
            wire[field] = json!(value);
            let read = serde_json::from_value::<SampleRelationTable>(json!({ "rows": [wire] }));
            assert_eq!(read.is_ok(), expected.is_none(), "{field} {value:?}");
        }
    }
}

#[test]
fn augmentation_metadata_belongs_to_an_augmented_row() {
    let digest = "0123456789abcdef".repeat(4);
    let not_hexadecimal = format!("{}g", &digest[1..]);
    let longer = format!("{digest}0");
    let cases = [
        (true, "noise", Some(digest.as_str()), None),
        (true, "noise", None, None),
        (true, "noise", Some(&digest[1..]), Some("64-character hex")),
        (true, "noise", Some(&longer), Some("64-character hex")),
        (
            true,
            "noise",
            Some(&not_hexadecimal),
            Some("64-character hex"),
        ),
        (true, " ", Some(&digest), Some("transform_id is empty")),
        (
            false,
            "noise",
            Some(&digest),
            Some("non-augmented observation `obs.2` declares augmentation metadata"),
        ),
    ];
    for (augmented, transform_id, params_fingerprint, expected) in cases {
        let mut second = if augmented {
            child("aug.1", "S1", "obs.1")
        } else {
            row("obs.2", "S2")
        };
        second.augmentation = Some(AugmentationMetadata {
            transform_id: transform_id.to_string(),
            params_fingerprint: params_fingerprint.map(str::to_string),
            metadata: BTreeMap::new(),
        });
        let result = table(vec![row("obs.1", "S1"), second]).validate();
        match expected {
            None => result.unwrap(),
            Some(message) => {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(message), "{error}");
            }
        }
    }
}

/// Validation sets that overlap or leave samples out are accepted only when the fold set says so.
/// No other check is relaxed.
#[test]
fn resampled_folds_must_be_declared() {
    // S3 and S4 share a group.
    let relations = table(vec![
        grouped(row("obs.4", "S4"), "g3"),
        grouped(row("obs.2", "S2"), "g2"),
        grouped(row("obs.3", "S3"), "g3"),
        grouped(row("obs.1", "S1"), "g1"),
    ]);
    type Folds<'a> = &'a [(&'a [&'a str], &'a [&'a str])];
    let each_once: Folds = &[
        (&["S2", "S3", "S4"], &["S1"]),
        (&["S1", "S3", "S4"], &["S2"]),
        (&["S1", "S2"], &["S4", "S3"]),
    ];
    let twice: Folds = &[
        (&["S2", "S3", "S4"], &["S1"]),
        (&["S3", "S4"], &["S1", "S2"]),
        (&["S1", "S2"], &["S3", "S4"]),
    ];
    let left_out: Folds = &[(&["S2", "S3", "S4"], &["S1"]), (&["S1"], &["S3", "S4"])];
    let both_sides: Folds = &[(&["S1", "S2"], &["S2"])];
    let split_group: Folds = &[(&["S1", "S3"], &["S4"])];
    let partition = FoldPartitionMode::Partition;
    let resampled = FoldPartitionMode::Resampled;
    let cases = [
        (each_once, partition, None),
        (each_once, resampled, None),
        (twice, resampled, None),
        (left_out, resampled, None),
        (
            twice,
            partition,
            Some("sample `S1` appears in validation 2 time(s), expected exactly once"),
        ),
        (
            left_out,
            partition,
            Some("sample `S2` appears in validation 0 time(s), expected exactly once"),
        ),
        (
            both_sides,
            resampled,
            Some("fold `fold0` has train/validation overlap at sample `S2`"),
        ),
        (
            split_group,
            resampled,
            Some("fold `fold0` leaks group `g3`"),
        ),
    ];
    for (folds, mode, expected) in cases {
        let mut folds = fold_set(&["S1", "S2", "S3", "S4"], folds);
        folds.partition_mode = mode;
        let result = relations.validate_fold_set(&folds);
        match expected {
            None => result.unwrap(),
            Some(message) => {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(message), "{error}");
            }
        }
    }
}

#[test]
fn augmented_rows_stay_on_the_side_of_their_origin() {
    // Children that carry the sample ID of their origin follow it in every fold.
    let same_sample = table(vec![
        child("aug.1", "S1", "obs.1"),
        row("obs.1", "S1"),
        row("obs.2", "S2"),
        child("aug.2", "S1", "obs.1"),
    ]);
    same_sample
        .validate_fold_set(&fold_set(
            &["S1", "S2"],
            &[(&["S1"], &["S2"]), (&["S2"], &["S1"])],
        ))
        .unwrap();

    // A child with its own sample ID may not be apart from its origin, in either direction.
    let own_sample = table(vec![
        row("obs.1", "S1"),
        child("aug.1", "C1", "obs.1"),
        row("obs.2", "S2"),
    ]);
    let ids = ["S1", "C1", "S2"];
    own_sample
        .validate_fold_set(&fold_set(
            &ids,
            &[(&["S2"], &["S1", "C1"]), (&["S1", "C1"], &["S2"])],
        ))
        .unwrap();
    for (train, validation) in [(["S2", "S1"], ["C1"]), (["S2", "C1"], ["S1"])] {
        let mut folds = fold_set(&ids, &[(&train, &validation)]);
        folds.partition_mode = FoldPartitionMode::Resampled;
        let error = own_sample.validate_fold_set(&folds).unwrap_err();
        assert_eq!(error.code(), "relation_boundary_violation");
        assert!(
            error
                .to_string()
                .contains("fold `fold0` leaks augmentation origin `obs.1`"),
            "{error}"
        );
    }
}

/// Defect of DMD 0.3.2: the origin boundary compares a child with its direct origin only.
/// When the origin is in neither part of the fold, two children of one origin may be apart.
#[test]
#[ignore = "defect: siblings of one origin may be split when the fold does not hold the origin"]
fn siblings_of_one_origin_are_not_split() {
    let relations = table(vec![
        row("obs.1", "S1"),
        child("aug.1", "C1", "obs.1"),
        child("aug.2", "C2", "obs.1"),
        row("obs.2", "S2"),
    ]);
    let folds = fold_set(
        &["S1", "C1", "C2", "S2"],
        &[
            (&["C1", "S2"], &["C2"]),
            (&["S2"], &["S1", "C1"]),
            (&["S1", "C1", "C2"], &["S2"]),
        ],
    );
    assert!(relations.validate_fold_set(&folds).is_err());
}

/// Defect of DMD 0.3.2: same check, for a child of a child.
#[test]
#[ignore = "defect: an origin of an origin is not followed"]
fn the_origin_of_an_origin_is_followed() {
    let relations = table(vec![
        row("obs.1", "S1"),
        child("aug.1", "C1", "obs.1"),
        child("aug.2", "C2", "aug.1"),
        row("obs.2", "S2"),
    ]);
    let folds = fold_set(
        &["S1", "C1", "C2", "S2"],
        &[
            (&["S1", "S2"], &["C2"]),
            (&["S2"], &["S1", "C1"]),
            (&["S1", "C1", "C2"], &["S2"]),
        ],
    );
    assert!(relations.validate_fold_set(&folds).is_err());
}

/// Defect of DMD 0.3.2: two augmented rows may name each other, so no measured row is the origin.
#[test]
#[ignore = "defect: a cycle of origins is accepted"]
fn a_cycle_of_origins_is_refused() {
    let relations = table(vec![
        child("aug.1", "S1", "aug.2"),
        child("aug.2", "S2", "aug.1"),
    ]);
    assert!(relations.validate().is_err());
}

fn combo(sample_id: &str, components: &[&str]) -> CoordinatorRelation {
    let unit = format!("{sample_id}.{}", components.join("."));
    let mut value = CoordinatorRelation::new(
        ObservationId::new(unit.as_str()).unwrap(),
        sample(sample_id),
    );
    value.unit_level = CoordinatorEntityUnitLevel::Combo;
    value.derived_unit_id = Some(unit);
    value.origin_sample_id = Some(sample(sample_id));
    value.component_observation_ids = components
        .iter()
        .map(|component| ObservationId::new(*component).unwrap())
        .collect();
    value
}

#[test]
fn combinations_use_repetitions_of_one_sample() {
    let observations =
        coordinator_relations_from_sample_table(&table(heterogeneous_rows())).unwrap();
    // 2 x 3 x 2 combinations for S1, added to the 14 measured rows.
    let mut complete = observations.clone();
    for a in ["A.S1.0", "A.S1.1"] {
        for b in ["B.S1.0", "B.S1.1", "B.S1.2"] {
            for c in ["C.S1.0", "C.S1.1"] {
                complete.records.push(combo("S1", &[a, b, c]));
            }
        }
    }
    assert_eq!(complete.records.len(), 14 + 12);
    complete.validate().unwrap();

    for components in [
        ["A.S1.0", "B.S2.0"], // a repetition of another sample
        ["A.S1.0", "B.S1.9"], // a repetition that does not exist
        ["A.S1.0", "A.S1.0"], // the same repetition twice
    ] {
        let mut wrong = observations.clone();
        wrong.records.push(combo("S1", &components));
        assert!(wrong.validate().is_err(), "{components:?}");
    }
}

fn relation(observation_id: &str, sample_id: &str) -> CoordinatorRelation {
    CoordinatorRelation::new(
        ObservationId::new(observation_id).unwrap(),
        sample(sample_id),
    )
}

fn external_test(records: Vec<CoordinatorRelation>, data: &str, target: &str) -> PredictCohort {
    PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        CoordinatorRelationSet { records },
        vec!["y".to_string()],
        data.repeat(64),
        Some(target.repeat(64)),
    )
    .unwrap()
}

#[test]
fn external_test_rows_share_no_sample_and_no_origin_with_training() {
    let mut training_child = relation("aug.train", "S9");
    training_child.origin_sample_id = Some(sample("S3"));
    training_child.is_augmented = true;
    let training = Shared::from(CoordinatorRelationSet {
        records: vec![relation("obs.1", "S1"), training_child],
    });

    external_test(vec![relation("obs.2", "S2")], "a", "b")
        .validate_disjoint(&training)
        .unwrap();

    // Another observation of a training sample.
    let same_sample = external_test(vec![relation("obs.1b", "S1")], "a", "b");
    // A new sample ID whose origin was used for training.
    let mut from_training = relation("aug.test", "S4");
    from_training.origin_sample_id = Some(sample("S1"));
    let same_origin = external_test(vec![from_training], "a", "b");
    // The measured sample from which a training row was made.
    let origin_of_training = external_test(vec![relation("obs.3", "S3")], "a", "b");
    for cohort in [same_sample, same_origin, origin_of_training] {
        let error = cohort.validate_disjoint(&training).unwrap_err();
        assert!(
            error.to_string().contains("overlaps CV relation"),
            "{error}"
        );
    }
}

#[test]
fn only_an_external_test_without_targets_names_no_target() {
    let cohort = |role, names: &[&str], target: Option<&str>| {
        PredictCohort::from_relations(
            role,
            CoordinatorRelationSet {
                records: vec![relation("obs.1", "S1")],
            },
            names.iter().map(|name| name.to_string()).collect(),
            "a".repeat(64),
            target.map(|target| target.repeat(64)),
        )
    };
    let test = PredictCohortRole::ExternalTest;
    cohort(test, &[], None).unwrap();
    for (role, names, target, message) in [
        (
            test,
            &["y"][..],
            None,
            "requires target_content_fingerprint",
        ),
        (
            test,
            &[],
            Some("b"),
            "target_names must be a non-empty list",
        ),
        (
            PredictCohortRole::Inference,
            &[],
            None,
            "target_names must be a non-empty list",
        ),
    ] {
        let error = cohort(role, names, target).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn predict_cohort_identity_follows_rows_data_and_targets() {
    let records = || vec![relation("obs.1", "S1"), relation("obs.2", "S2")];
    let base = external_test(records(), "a", "b");
    base.validate().unwrap();
    assert_eq!(base.physical_sample_ids, samples(&["S1", "S2"]));
    assert_eq!(
        base.cohort_fingerprint,
        external_test(records(), "a", "b").cohort_fingerprint
    );

    let mut renamed = records();
    renamed[1].sample_id = sample("S3");
    let changed = [
        external_test(records(), "c", "b"),
        external_test(records(), "a", "c"),
        external_test(renamed, "a", "b"),
    ];
    for cohort in changed {
        assert_ne!(base.cohort_fingerprint, cohort.cohort_fingerprint);
    }

    let mut edited = base;
    edited.relations.records[1].sample_id = sample("S3");
    assert!(edited.validate().is_err());
}
