//! The envelope that a host builds carries each relation row with its own annotations.
//! The relation digest comes from a Python script that only uses `json` and `hashlib`.

use dag_ml_data_core::{
    CoordinatorDataPlanEnvelope, DataPlan, DataPlanStepKind, DatasetSchema, SampleRelationTable,
};
use serde_json::{json, Value};

/// SHA-256 of `{"rows":[...]}`, compact JSON, rows sorted by observation ID.
const RELATIONS_SHA256: &str = "fbe87e8df81326f4fd6110bcd9ebb4f86d2754aeae540b5bbe2424eff7a412a4";
/// SHA-256 of the text `noise`.
const NOISE_SHA256: &str = "efe2a5c09e6d49d7eb735c9875f77404be5b887bb3f56378038968d4e3ff8198";

fn schema() -> DatasetSchema {
    serde_json::from_str(include_str!(
        "../../../examples/fixtures/oof_campaign/schema_nir_6_samples.json"
    ))
    .unwrap()
}

fn plan() -> DataPlan {
    serde_json::from_str(include_str!(
        "../../../examples/fixtures/oof_campaign/expected_data_plan_nir_to_tabular.json"
    ))
    .unwrap()
}

/// Three of the six samples of the schema, not in ID order, and one augmented row.
fn relations() -> SampleRelationTable {
    let row = |observation: &str, sample: &str, group: &str| {
        json!({
            "observation_id": observation, "sample_id": sample, "source_id": "nir",
            "target_id": "y", "group_id": group, "origin_id": null, "repetition_id": null,
        })
    };
    let mut excluded = row("obs.4", "S004", "B");
    excluded["excluded"] = json!(true);
    excluded["metadata"] = json!({"site": "south"});
    let mut augmented = row("aug.1", "S001", "A");
    augmented["origin_id"] = json!("obs.1");
    augmented["augmented"] = json!(true);
    augmented["augmentation"] =
        json!({"transform_id": "noise", "params_fingerprint": NOISE_SHA256});
    let mut reviewed = row("obs.3", "S003", "B");
    reviewed["metadata"] = json!({"site": "north"});
    reviewed["tags"] = json!(["review"]);
    let mut calibration = row("obs.1", "S001", "A");
    calibration["metadata"] = json!({"site": "north", "depth": 3});
    calibration["tags"] = json!(["calibration", "review"]);
    serde_json::from_value(json!({"rows": [excluded, augmented, reviewed, calibration]})).unwrap()
}

#[test]
fn envelope_keeps_the_annotations_of_each_row() {
    let built =
        CoordinatorDataPlanEnvelope::from_parts(&schema(), plan(), Some(&relations())).unwrap();
    assert_eq!(built.schema_version, 1);
    assert_eq!(
        built.relation_fingerprint.as_deref(),
        Some(RELATIONS_SHA256)
    );
    assert_eq!(built.plan.output_representation.as_str(), "tabular_numeric");
    let kinds: Vec<_> = built.plan.steps.iter().map(|step| &step.kind).collect();
    assert_eq!(
        kinds,
        [
            &DataPlanStepKind::Materialize,
            &DataPlanStepKind::Adapt,
            &DataPlanStepKind::Join
        ]
    );

    // A host reads the envelope from JSON.
    let wire = serde_json::to_string(&built).unwrap();
    let read: CoordinatorDataPlanEnvelope = serde_json::from_str(&wire).unwrap();
    read.validate().unwrap();
    assert_eq!(read, built);

    let wire: Value = serde_json::from_str(&wire).unwrap();
    let records = wire["coordinator_relations"]["records"].as_array().unwrap();
    // observation, sample, group, origin sample, augmented, excluded, metadata, tags
    let expected = [
        json!(["aug.1", "S001", "A", "S001", true, null, null, null]),
        json!([
            "obs.1", "S001", "A", null, false, null,
            {"depth": 3, "site": "north"}, ["calibration", "review"]
        ]),
        json!(["obs.3", "S003", "B", null, false, null, {"site": "north"}, ["review"]]),
        json!(["obs.4", "S004", "B", null, false, true, {"site": "south"}, null]),
    ];
    assert_eq!(records.len(), expected.len());
    for (record, expected) in records.iter().zip(expected) {
        let found: Vec<Value> = [
            "observation_id",
            "sample_id",
            "group_id",
            "origin_sample_id",
            "is_augmented",
            "excluded",
            "metadata",
            "tags",
        ]
        .iter()
        .map(|key| record.get(*key).cloned().unwrap_or(Value::Null))
        .collect();
        assert_eq!(Value::Array(found), expected);
        assert_eq!(record["source_id"], "nir");
        assert_eq!(record["target_id"], "y");
    }
}

/// Prediction rows go in `predict_cohort`. A second relation table at the root is not read.
#[test]
fn envelope_v2_takes_prediction_rows_only_from_the_predict_cohort() {
    let built =
        CoordinatorDataPlanEnvelope::from_parts(&schema(), plan(), Some(&relations())).unwrap();
    let mut without_cohort = serde_json::to_value(&built).unwrap();
    without_cohort["schema_version"] = json!(2);
    let mut second_table = without_cohort.clone();
    second_table["final_coordinator_relations"] = second_table["coordinator_relations"].clone();
    second_table["final_relation_fingerprint"] = json!(RELATIONS_SHA256);

    for (wire, expected) in [
        (without_cohort, "envelope V2 requires predict_cohort"),
        (second_table, "envelope V2 contains an unknown root field"),
    ] {
        let error = match serde_json::from_value::<CoordinatorDataPlanEnvelope>(wire) {
            Ok(envelope) => envelope.validate().unwrap_err().to_string(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains(expected), "{error}");
    }
}
