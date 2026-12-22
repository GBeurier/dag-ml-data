//! Features, targets and sources are joined by ID. The rows are stored in another order than the
//! relations on purpose: a join by position gives other numbers. Expected values are read by hand.

use dag_ml_data_core::{
    build_sample_alignment_plan, fuse_feature_blocks, source_sample_set_from_feature_block,
    AlignmentMode, AlignmentPolicy, CoordinatorDataMaterializationRequest,
    CoordinatorDataPlanEnvelope, CoordinatorFeatureBlock, CoordinatorFeatureRow,
    CoordinatorFeatureTable, CoordinatorHandleArena, CoordinatorTargetTable,
    CoordinatorTargetValue, DataView, FeatureFusionPolicy, ObservationId, RepresentationId, Result,
    SampleId, SourceFeatureBlock, SourceId, TargetId,
};
use serde_json::{json, Value};

fn sample(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}

/// The fixture holds S001 (base, rep1 and the augmented row aug0) and S002 (base).
fn arena() -> (CoordinatorHandleArena, u64) {
    let envelope: CoordinatorDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let request: CoordinatorDataMaterializationRequest = serde_json::from_str(include_str!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    ))
    .unwrap();
    let arena = CoordinatorHandleArena::new("controller:data.provider").unwrap();
    let handle = arena
        .materialize(&envelope, &request)
        .unwrap()
        .handle
        .handle;
    (arena, handle)
}

fn view(sample_ids: &[&str], include_augmented: bool) -> DataView {
    DataView {
        sample_ids: Some(sample_ids.iter().map(|id| sample(id)).collect()),
        include_augmented,
        ..Default::default()
    }
}

fn features() -> CoordinatorFeatureTable {
    let row = |id: &str, values: [f64; 2]| CoordinatorFeatureRow {
        observation_id: ObservationId::new(id).unwrap(),
        values: values.map(Value::from).to_vec(),
    };
    CoordinatorFeatureTable {
        feature_set_id: "x".to_string(),
        representation_id: RepresentationId::new("tabular_numeric").unwrap(),
        feature_names: vec!["f0".to_string(), "f1".to_string()],
        rows: vec![
            row("obs.S002.base", [4.0, 40.0]),
            row("obs.S001.aug0", [3.0, 30.0]),
            row("obs.S001.rep1", [2.0, 20.0]),
            row("obs.S001.base", [1.0, 10.0]),
        ],
    }
}

fn targets(values: &[(&str, Value)]) -> CoordinatorTargetTable {
    CoordinatorTargetTable {
        target_id: TargetId::new("y").unwrap(),
        values: values
            .iter()
            .map(|(id, value)| CoordinatorTargetValue {
                sample_id: sample(id),
                value: value.clone(),
            })
            .collect(),
    }
}

fn names<T: ToString>(ids: &[T]) -> Vec<String> {
    ids.iter().map(ToString::to_string).collect()
}

#[test]
fn features_follow_the_requested_ids_and_not_the_storage_order() {
    let (arena, data) = arena();
    let handle = |view: DataView| arena.make_view(data, &view).unwrap().handle.handle;

    let block = arena
        .feature_values(handle(view(&["S002", "S001"], false)), &features())
        .unwrap();
    assert_eq!(
        names(&block.observation_ids),
        ["obs.S002.base", "obs.S001.base", "obs.S001.rep1"]
    );
    assert_eq!(names(&block.sample_ids), ["S002", "S001", "S001"]);
    assert_eq!(
        block.values,
        [
            vec![json!(4.0), json!(40.0)],
            vec![json!(1.0), json!(10.0)],
            vec![json!(2.0), json!(20.0)],
        ]
    );

    let reversed = arena
        .feature_values(handle(view(&["S001", "S002"], false)), &features())
        .unwrap();
    assert_eq!(
        names(&reversed.observation_ids),
        ["obs.S001.base", "obs.S001.rep1", "obs.S002.base"]
    );
    assert_eq!(
        reversed.values,
        [
            vec![json!(1.0), json!(10.0)],
            vec![json!(2.0), json!(20.0)],
            vec![json!(4.0), json!(40.0)],
        ]
    );
}

#[test]
fn an_augmented_row_has_its_own_features_and_the_target_of_its_sample() {
    let (arena, data) = arena();
    let handle = arena
        .make_view(data, &view(&["S001"], true))
        .unwrap()
        .handle
        .handle;
    let block = arena.feature_values(handle, &features()).unwrap();
    let position = names(&block.observation_ids)
        .iter()
        .position(|id| id == "obs.S001.aug0")
        .unwrap();
    assert_eq!(block.values[position], [json!(3.0), json!(30.0)]);
    assert_eq!(block.values.len(), 3);

    let target = arena
        .target_values(
            handle,
            &targets(&[("S002", json!(7.0)), ("S001", json!(42.0))]),
        )
        .unwrap();
    assert_eq!(names(&target.sample_ids), ["S001"]);
    assert_eq!(target.values, [json!(42.0)]);
}

#[test]
fn targets_of_every_width_follow_the_requested_ids() {
    let (arena, data) = arena();
    let handle = arena
        .make_view(data, &view(&["S002", "S001"], false))
        .unwrap()
        .handle
        .handle;
    for (s001, s002) in [
        (json!(42.0), json!(7.0)),
        (json!([42.0, 43.0]), json!([7.0, 8.0])),
        (json!([42.0, 43.0, 44.0]), json!([7.0, 8.0, 9.0])),
        (json!("oak"), json!("birch")),
    ] {
        let block = arena
            .target_values(
                handle,
                &targets(&[("S001", s001.clone()), ("S002", s002.clone())]),
            )
            .unwrap();
        assert_eq!(names(&block.sample_ids), ["S002", "S001"]);
        assert_eq!(block.values, [s002, s001]);
    }
}

#[test]
fn missing_and_duplicate_rows_are_refused_with_their_name() {
    let (arena, data) = arena();
    let handle = arena
        .make_view(data, &view(&["S001", "S002"], false))
        .unwrap()
        .handle
        .handle;

    let missing = arena
        .target_values(handle, &targets(&[("S001", json!(42.0))]))
        .unwrap_err()
        .to_string();
    assert!(missing.contains("no value for sample `S002`"), "{missing}");

    let duplicate = arena
        .target_values(
            handle,
            &targets(&[
                ("S001", json!(42.0)),
                ("S002", json!(7.0)),
                ("S001", json!(41.0)),
            ]),
        )
        .unwrap_err()
        .to_string();
    assert!(duplicate.contains("duplicate sample `S001`"), "{duplicate}");

    let mut table = features();
    table.rows.pop();
    let missing = arena
        .feature_values(handle, &table)
        .unwrap_err()
        .to_string();
    assert!(
        missing.contains("no row for observation `obs.S001.base`"),
        "{missing}"
    );

    let mut table = features();
    table.rows.push(table.rows[0].clone());
    let duplicate = arena
        .feature_values(handle, &table)
        .unwrap_err()
        .to_string();
    assert!(
        duplicate.contains("duplicate observation `obs.S002.base`"),
        "{duplicate}"
    );
}

/// Defect of DMD 0.3.2: the view keeps S001 and says nothing about S999. A view with S999 alone
/// is refused.
#[test]
#[ignore = "defect: a requested sample that does not exist is dropped without a message"]
fn a_requested_sample_that_does_not_exist_is_refused_with_its_name() {
    let (arena, data) = arena();
    let error = arena
        .make_view(data, &view(&["S001", "S999"], true))
        .unwrap_err();
    assert!(error.to_string().contains("S999"), "{error}");
}

fn block(source_id: &str, feature: &str, rows: &[(&str, &str, f64)]) -> SourceFeatureBlock {
    SourceFeatureBlock {
        source_id: SourceId::new(source_id).unwrap(),
        block: CoordinatorFeatureBlock {
            feature_set_id: source_id.to_string(),
            representation_id: RepresentationId::new("tabular_numeric").unwrap(),
            feature_names: vec![feature.to_string()],
            observation_ids: rows
                .iter()
                .map(|(id, _, _)| ObservationId::new(*id).unwrap())
                .collect(),
            sample_ids: rows.iter().map(|(_, id, _)| sample(id)).collect(),
            values: rows
                .iter()
                .map(|(_, _, value)| vec![json!(value)])
                .collect(),
        },
    }
}

fn fuse(blocks: &[SourceFeatureBlock], mode: AlignmentMode) -> Result<CoordinatorFeatureBlock> {
    let sets = blocks
        .iter()
        .map(source_sample_set_from_feature_block)
        .collect::<Result<Vec<_>>>()?;
    let alignment = build_sample_alignment_plan(&sets, &AlignmentPolicy { mode })?;
    fuse_feature_blocks("fused", blocks, &alignment, &FeatureFusionPolicy::default())
}

/// NIR has two scans of S1 that are not neighbours. Chemistry lists the samples in another order.
fn nir() -> SourceFeatureBlock {
    block(
        "nir",
        "n0",
        &[
            ("nir.S1.0", "S1", 1.0),
            ("nir.S3.0", "S3", 3.0),
            ("nir.S1.1", "S1", 1.5),
            ("nir.S2.0", "S2", 2.0),
        ],
    )
}

#[test]
fn sources_are_joined_by_sample_id() {
    let chemistry = block(
        "chem",
        "c0",
        &[
            ("chem.S2", "S2", 20.0),
            ("chem.S1", "S1", 10.0),
            ("chem.S3", "S3", 30.0),
        ],
    );
    let fused = fuse(&[nir(), chemistry], AlignmentMode::Inner).unwrap();

    let mut rows = names(&fused.observation_ids)
        .into_iter()
        .zip(names(&fused.sample_ids))
        .zip(fused.values)
        .map(|((observation, sample), values)| (observation, sample, values))
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    let expected = [
        ("nir.S1.0", "S1", [1.0, 10.0]),
        ("nir.S1.1", "S1", [1.5, 10.0]),
        ("nir.S2.0", "S2", [2.0, 20.0]),
        ("nir.S3.0", "S3", [3.0, 30.0]),
    ]
    .map(|(observation, sample, values)| {
        (
            observation.to_string(),
            sample.to_string(),
            values.map(Value::from).to_vec(),
        )
    });
    assert_eq!(rows, expected);
}

#[test]
fn a_sample_without_one_source_is_left_out_or_marked() {
    let chemistry = || {
        block(
            "chem",
            "c0",
            &[("chem.S3", "S3", 30.0), ("chem.S1", "S1", 10.0)],
        )
    };

    let inner = fuse(&[nir(), chemistry()], AlignmentMode::Inner).unwrap();
    assert_eq!(inner.sample_ids.len(), 3);
    assert!(!names(&inner.sample_ids).contains(&"S2".to_string()));

    let left = fuse(&[nir(), chemistry()], AlignmentMode::Left).unwrap();
    assert_eq!(left.sample_ids.len(), 4);
    let position = names(&left.sample_ids)
        .iter()
        .position(|id| id == "S2")
        .unwrap();
    assert_eq!(left.values[position], [json!(2.0), Value::Null]);
}

#[test]
fn an_observation_that_occurs_twice_in_a_source_is_refused_with_its_name() {
    let chemistry = block(
        "chem",
        "c0",
        &[("chem.S1", "S1", 10.0), ("chem.S1", "S2", 20.0)],
    );
    let error = fuse(&[nir(), chemistry], AlignmentMode::Inner)
        .unwrap_err()
        .to_string();
    assert!(error.contains("chem.S1"), "{error}");
}
