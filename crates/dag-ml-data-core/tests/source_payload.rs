use dag_ml_data_core::{
    CoordinatorRelation, CoordinatorRelationSet, MixedColumn, MixedColumnValues, MixedTable,
    ObservationId, PackedSeries, PackedSeriesData, SampleId, SourceId,
};
use serde_json::Value;

#[test]
fn v1_view_projections_preserve_raw_payload_and_identity() {
    let source = SourceId::new("input").unwrap();
    let observations =
        ["obs.a", "obs.b", "obs.c", "obs.d"].map(|id| ObservationId::new(id).unwrap());
    let samples = ["001", "002", "003", "004"].map(|id| SampleId::new(id).unwrap());
    let view = CoordinatorRelationSet {
        records: [2, 1, 0, 3]
            .into_iter()
            .map(|index| {
                let mut row =
                    CoordinatorRelation::new(observations[index].clone(), samples[index].clone());
                row.source_id = Some(source.clone());
                row
            })
            .collect(),
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/source_payload.v1.json")).unwrap();
    let input = PackedSeriesData {
        offsets: vec![0, 2, 2, 3, 3],
        channel_count: 1,
        channel_names: Some(vec!["rain".into()]),
        channel_units: Some(vec![Some("mm".into())]),
        presence: vec![true, false, true, true],
        validity: Some(vec![true, false, true]),
        values: vec![-0.0, 0.0, 3.0],
        time: Some(vec![0.0, 2.0, 4.0]),
        time_unit: Some("day".into()),
    };
    let series = PackedSeries::new(source.clone(), observations.to_vec(), input.clone()).unwrap();
    let selected = series.project(&view).unwrap();
    assert_eq!(selected.data.values[1].to_bits(), (-0.0f64).to_bits());
    assert_eq!(serde_json::to_value(selected).unwrap(), fixture["series"]);
    let mut invalid_offsets = input;
    invalid_offsets.offsets = vec![0, 2, 1, 3, 3];
    assert!(PackedSeries::new(source.clone(), observations.to_vec(), invalid_offsets).is_err());

    let table = MixedTable::new(
        source,
        observations.to_vec(),
        vec![
            MixedColumn {
                name: "count".into(),
                unit: None,
                validity: Some(vec![true, false, true, true]),
                data: MixedColumnValues::Integer {
                    values: vec![0, 0, 9_007_199_254_740_993, 2],
                },
            },
            MixedColumn {
                name: "rating".into(),
                unit: None,
                validity: None,
                data: MixedColumnValues::Categorical {
                    vocabulary: vec!["high".into(), "low".into()],
                    codes: vec![1, 1, 0, 0],
                },
            },
        ],
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(table.project(&view).unwrap()).unwrap(),
        fixture["table"]
    );
    let mut wrong_source = view.clone();
    wrong_source.records[0].source_id = Some(SourceId::new("other").unwrap());
    assert!(table
        .project(&wrong_source)
        .unwrap_err()
        .to_string()
        .contains("another source"));
    let mut missing = view;
    missing.records[0].observation_id = ObservationId::new("unknown").unwrap();
    assert!(series
        .project(&missing)
        .unwrap_err()
        .to_string()
        .contains("no row for observation"));
}
