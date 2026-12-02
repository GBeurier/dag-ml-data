use dag_ml_data_core::{
    data_plan_fingerprint, plan_model_input, tabular_numeric_model_input_spec, AdapterRegistry,
    AdapterSpec, BuiltinDataModel, DataPlanRequest, DataPlanStepKind, DatasetSchema, FitScope,
    SourceDescriptor,
};
use serde_json::json;

#[test]
fn register_a_projection_between_existing_representations() {
    let adapter: AdapterSpec =
        serde_json::from_str(include_str!("fixtures/image_first_pixel.adapter.json")).unwrap();
    let rgb = BuiltinDataModel::RgbImage.representation();
    let table = BuiltinDataModel::TabularNumeric.representation();
    assert_eq!(adapter.input_type, rgb.type_id);
    assert_eq!(adapter.input_representation, rgb.id);
    assert_eq!(adapter.output_type, table.type_id);
    assert_eq!(adapter.output_representation, table.id);

    let mut schema: DatasetSchema =
        serde_json::from_value(json!({"dataset_id": "images", "sample_ids": ["a"], "sources": []}))
            .unwrap();
    let source: SourceDescriptor = serde_json::from_value(json!({
        "id": "image",
        "name": "Image",
        "type_id": rgb.type_id,
        "modality": "image",
        "native_representation": rgb,
        "sample_key": "sample_id",
        "granularity": "per_sample"
    }))
    .unwrap();
    schema.sources.push(source);
    let model_input = tabular_numeric_model_input_spec();
    let mut registry = AdapterRegistry::new();
    registry.register_adapter(adapter).unwrap();

    let mut request = DataPlanRequest::new("first-pixel");
    let refusal = plan_model_input(&schema, &model_input, &registry, &request).unwrap_err();
    assert!(refusal.to_string().contains("required model input port"));

    request.planning_policy.allow_lossy = true;
    let plan = plan_model_input(&schema, &model_input, &registry, &request).unwrap();
    assert!(plan.issues.is_empty());
    assert_eq!(plan.output_representation, table.id);
    let adapt = plan
        .steps
        .iter()
        .find(|step| step.kind == DataPlanStepKind::Adapt)
        .unwrap();
    assert_eq!(adapt.adapter_id.as_deref(), Some("image.first_pixel"));
    assert_eq!(adapt.fit_scope, FitScope::Stateless);
    assert_eq!(adapt.metadata["adapter_version"], "1");
    assert_eq!(
        adapt.metadata["adapter_params"],
        json!({"row": 0, "col": 0})
    );
    assert_eq!(
        data_plan_fingerprint(&plan).unwrap(),
        data_plan_fingerprint(
            &plan_model_input(&schema, &model_input, &registry, &request).unwrap()
        )
        .unwrap()
    );
}
