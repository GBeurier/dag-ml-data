use super::*;
use crate::{arrow::build_identity_arrow, provider::empty_vtable};
use dag_ml_data_core::{
    CoordinatorDataPlanEnvelope, ObservationId, RepresentationId, SampleId, SourceId,
};
use std::ffi::CStr;

mod camera_tensors;
mod nd_tensor_probe;

#[test]
fn arrow_consumer_imports_nullable_identity_fields() {
    let envelope: CoordinatorDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let (_array, schema) = build_identity_arrow(&envelope).unwrap();
    let imported = arrow_schema::Schema::try_from(unsafe {
        &*((&schema as *const ArrowSchema).cast::<arrow_schema::ffi::FFI_ArrowSchema>())
    })
    .unwrap();
    assert!(imported.field_with_name("group_id").unwrap().is_nullable());
    assert!(imported.field_with_name("target_id").unwrap().is_nullable());
    assert!(!imported
        .field_with_name("observation_id")
        .unwrap()
        .is_nullable());
    // Drop through our owning types, not the borrowed consumer layout.
    let mut schema = schema;
    unsafe {
        schema.release.unwrap()(&mut schema);
    }
    let mut array = _array;
    unsafe {
        array.release.unwrap()(&mut array);
    }
}

#[test]
fn fingerprints_schema_json_over_abi() {
    let schema = include_bytes!("../../../examples/minimal_schema.json");
    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_schema_fingerprint_json(
            schema.as_ptr(),
            schema.len(),
            &mut fingerprint,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(!fingerprint.ptr.is_null());
    assert!(error.ptr.is_null());

    unsafe {
        dagmldata_string_free(fingerprint);
    }
}

#[test]
fn schema_fingerprint_abi_validates_nirs4all_core_contract_fields() {
    let schema = include_bytes!(
        "../../../examples/fixtures/oof_campaign/schema_nirs4all_core_contract.json"
    );
    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_schema_fingerprint_json(
            schema.as_ptr(),
            schema.len(),
            &mut fingerprint,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(!fingerprint.ptr.is_null());
    assert!(error.ptr.is_null());
    unsafe {
        dagmldata_string_free(fingerprint);
    }

    let mut invalid: serde_json::Value = serde_json::from_slice(schema).unwrap();
    invalid["sources"][0]["shape_contract"]["axis_sizes"]["wavelength"]["exact"] =
        serde_json::json!(999);
    let invalid = serde_json::to_vec(&invalid).unwrap();
    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_schema_fingerprint_json(
            invalid.as_ptr(),
            invalid.len(),
            &mut fingerprint,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(fingerprint.ptr.is_null());
    assert!(!error.ptr.is_null());
    let message = unsafe { CStr::from_ptr(error.ptr.cast()) }
        .to_str()
        .unwrap()
        .to_string();
    assert!(message.contains("shape contract"));
    unsafe {
        dagmldata_string_free(error);
    }
}

#[test]
fn last_error_accessors_expose_structured_taxonomy() {
    // Malformed JSON -> compatibility (8) / serialization_error (1) -> 0x0008_0001.
    let malformed = b"{";
    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_schema_fingerprint_json(
            malformed.as_ptr(),
            malformed.len(),
            &mut fingerprint,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert_eq!(dagmldata_last_error_code(), 0x0008_0001);

    let mut last = DagMlDataString::default();
    let last_status = unsafe { dagmldata_last_error_json(&mut last) };
    assert_eq!(last_status, DagMlDataStatusCode::Ok);
    assert!(!last.ptr.is_null());
    let json = unsafe { CStr::from_ptr(last.ptr.cast()) }
        .to_str()
        .unwrap()
        .to_string();
    let descriptor: serde_json::Value =
        serde_json::from_str(&json).expect("last error descriptor json");
    assert_eq!(descriptor["category"], "compatibility");
    assert_eq!(descriptor["code"], "serialization_error");
    unsafe {
        dagmldata_string_free(error);
        dagmldata_string_free(last);
    }
}

#[test]
fn last_error_records_boundary_argument_errors() {
    // A null-pointer (InvalidArgument) failure must still update the
    // thread-local so it is never stale relative to the returned error.
    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_schema_fingerprint_json(std::ptr::null(), 0, &mut fingerprint, &mut error)
    };
    assert_eq!(status, DagMlDataStatusCode::InvalidArgument);
    assert_eq!(dagmldata_last_error_code(), C_ABI_ARGUMENT_ERROR_CODE);

    let mut last = DagMlDataString::default();
    let last_status = unsafe { dagmldata_last_error_json(&mut last) };
    assert_eq!(last_status, DagMlDataStatusCode::Ok);
    let json = unsafe { CStr::from_ptr(last.ptr.cast()) }
        .to_str()
        .unwrap()
        .to_string();
    let descriptor: serde_json::Value =
        serde_json::from_str(&json).expect("boundary descriptor json");
    assert_eq!(descriptor["category"], "validation");
    assert_eq!(descriptor["code"], "c_abi_argument");
    unsafe {
        dagmldata_string_free(error);
        dagmldata_string_free(last);
    }
}

#[test]
fn validates_fold_set_json_over_abi() {
    let fold_set = br#"{
  "id": "cv.repetition.safe",
  "sample_ids": ["S001", "S002"],
  "folds": [
    {
      "fold_id": "fold:0",
      "train_sample_ids": ["S002"],
      "validation_sample_ids": ["S001"]
    },
    {
      "fold_id": "fold:1",
      "train_sample_ids": ["S001"],
      "validation_sample_ids": ["S002"]
    }
  ]
}"#;
    let mut error = DagMlDataString::default();
    let status =
        unsafe { dagmldata_fold_set_validate_json(fold_set.as_ptr(), fold_set.len(), &mut error) };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut fingerprint = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fold_set_fingerprint_json(
            fold_set.as_ptr(),
            fold_set.len(),
            &mut fingerprint,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    let fingerprint = unsafe { string_value(fingerprint) };
    assert_eq!(fingerprint.len(), 64);
    assert!(error.ptr.is_null());

    let mut invalid: serde_json::Value = serde_json::from_slice(fold_set).unwrap();
    invalid["folds"][0]["validation_sample_ids"] = serde_json::json!(["S001", "S002"]);
    let invalid = serde_json::to_vec(&invalid).unwrap();
    let mut error = DagMlDataString::default();
    let status =
        unsafe { dagmldata_fold_set_validate_json(invalid.as_ptr(), invalid.len(), &mut error) };

    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("train/validation overlap"),
        "unexpected: {message}"
    );
}

#[test]
fn validates_aggregation_policy_json_over_abi() {
    // valid: robust_mean with an in-range trim_fraction
    let ok = br#"{"reducer":"robust_mean","trim_fraction":0.1}"#;
    let mut error = DagMlDataString::default();
    let status =
        unsafe { dagmldata_aggregation_policy_validate_json(ok.as_ptr(), ok.len(), &mut error) };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    // unknown key is rejected at the boundary
    let unknown = br#"{"reducer":"mean","skipna":false}"#;
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_aggregation_policy_validate_json(unknown.as_ptr(), unknown.len(), &mut error)
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    // string_value takes ownership and frees the error string.
    let message = unsafe { string_value(error) };
    assert!(!message.is_empty());

    // cross-parameter contamination is refused (mean takes no params)
    let contaminated = br#"{"reducer":"mean","trim_fraction":0.1}"#;
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_aggregation_policy_validate_json(
            contaminated.as_ptr(),
            contaminated.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("does not accept parameter"),
        "unexpected: {message}"
    );
}

#[test]
fn fold_set_abi_rejects_relation_group_leakage() {
    let fold_set = br#"{
  "id": "cv.repetition.safe",
  "sample_ids": ["S001", "S002"],
  "folds": [
    {
      "fold_id": "fold:0",
      "train_sample_ids": ["S002"],
      "validation_sample_ids": ["S001"]
    },
    {
      "fold_id": "fold:1",
      "train_sample_ids": ["S001"],
      "validation_sample_ids": ["S002"]
    }
  ]
}"#;
    let relations = include_bytes!(
        "../../../examples/fixtures/oof_campaign/sample_relations_grouped_augmented.json"
    );
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fold_set_validate_against_relations_json(
            fold_set.as_ptr(),
            fold_set.len(),
            relations.as_ptr(),
            relations.len(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut leaking_relations: serde_json::Value = serde_json::from_slice(relations).unwrap();
    for row in leaking_relations["rows"].as_array_mut().unwrap() {
        if row["sample_id"] == "S002" {
            row["group_id"] = serde_json::json!("plant.A");
        }
    }
    let leaking_relations = serde_json::to_vec(&leaking_relations).unwrap();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fold_set_validate_against_relations_json(
            fold_set.as_ptr(),
            fold_set.len(),
            leaking_relations.as_ptr(),
            leaking_relations.len(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(error) };
    assert!(message.contains("leaks group"), "unexpected: {message}");
}

#[test]
fn validates_fitted_adapter_ref_through_abi() {
    let payload = br#"{
  "schema_version": 1,
  "adapter_id": "snv",
  "adapter_version": "1.0.0",
  "params_fingerprint": "12121212121212121212121212121212121212121212121212121212121212ab"
}"#;
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fitted_adapter_ref_validate_json(payload.as_ptr(), payload.len(), 0, &mut error)
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut portable_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fitted_adapter_ref_validate_json(
            payload.as_ptr(),
            payload.len(),
            1,
            &mut portable_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(portable_error) };
    assert!(message.contains("is not portable"), "unexpected: {message}");
}

#[test]
fn fitted_adapter_store_register_materialize_release_round_trips_through_abi() {
    let mut store = DagMlDataFittedAdapterStoreHandle::default();
    let status = unsafe { dagmldata_inmemory_fitted_adapter_store_new(&mut store) };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(!store.ptr.is_null());

    let ref_payload = br#"{
  "schema_version": 1,
  "adapter_id": "snv",
  "adapter_version": "1.0.0",
  "params_fingerprint": "12121212121212121212121212121212121212121212121212121212121212ab"
}"#;
    let mut register_handle: u64 = 0;
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_fitted_adapter_store_register_json(
            store,
            ref_payload.as_ptr(),
            ref_payload.len(),
            &mut register_handle,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    assert_eq!(register_handle, 1);

    let request_payload = br#"{
  "adapter_id": "snv",
  "params_fingerprint": "12121212121212121212121212121212121212121212121212121212121212ab"
}"#;
    let mut materialize_handle: u64 = 0;
    let mut materialize_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_fitted_adapter_store_materialize_json(
            store,
            request_payload.as_ptr(),
            request_payload.len(),
            &mut materialize_handle,
            &mut materialize_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(materialize_error.ptr.is_null());
    assert_eq!(materialize_handle, register_handle);

    let bad_request = br#"{
  "adapter_id": "snv",
  "params_fingerprint": "5555555555555555555555555555555555555555555555555555555555555555"
}"#;
    let mut bad_handle: u64 = 0;
    let mut bad_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_fitted_adapter_store_materialize_json(
            store,
            bad_request.as_ptr(),
            bad_request.len(),
            &mut bad_handle,
            &mut bad_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(bad_error) };
    assert!(
        message.contains("params fingerprint mismatch"),
        "unexpected: {message}"
    );

    let mut released: u8 = 0;
    let status = unsafe {
        dagmldata_inmemory_fitted_adapter_store_release(store, b"snv".as_ptr(), 3, &mut released)
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_eq!(released, 1);

    unsafe { dagmldata_inmemory_fitted_adapter_store_destroy(store) };
}

#[test]
fn provider_attached_fitted_adapter_store_materializes_handles() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let mut provider_vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_json(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            &mut provider_vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut store = DagMlDataFittedAdapterStoreHandle::default();
    let status = unsafe { dagmldata_inmemory_fitted_adapter_store_new(&mut store) };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(!store.ptr.is_null());

    let ref_payload = br#"{
  "schema_version": 1,
  "adapter_id": "snv",
  "adapter_version": "1.0.0",
  "params_fingerprint": "12121212121212121212121212121212121212121212121212121212121212ab"
}"#;
    let mut adapter_handle: u64 = 0;
    let status = unsafe {
        dagmldata_inmemory_fitted_adapter_store_register_json(
            store,
            ref_payload.as_ptr(),
            ref_payload.len(),
            &mut adapter_handle,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_eq!(adapter_handle, 1);

    // Materializing through the provider BEFORE attaching the store is rejected.
    let request_payload = br#"{
  "adapter_id": "snv",
  "params_fingerprint": "12121212121212121212121212121212121212121212121212121212121212ab"
}"#;
    let mut materialize_handle: u64 = 0;
    let status = unsafe {
        dagmldata_inmemory_provider_materialize_fitted_adapter_json(
            &provider_vtable,
            request_payload.as_ptr(),
            request_payload.len(),
            &mut materialize_handle,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::InvalidArgument);
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("no fitted-adapter store attached"),
        "unexpected: {message}"
    );

    // Attach the store, then materialize through the provider succeeds.
    let mut attach_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_attach_fitted_adapter_store(
            &provider_vtable,
            store,
            &mut attach_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(attach_error.ptr.is_null());

    let mut materialize_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_materialize_fitted_adapter_json(
            &provider_vtable,
            request_payload.as_ptr(),
            request_payload.len(),
            &mut materialize_handle,
            &mut materialize_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_eq!(materialize_handle, 1);
    assert!(materialize_error.ptr.is_null());

    // Detach by passing a null handle.
    let null_handle = DagMlDataFittedAdapterStoreHandle::default();
    let mut detach_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_attach_fitted_adapter_store(
            &provider_vtable,
            null_handle,
            &mut detach_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut detached_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_materialize_fitted_adapter_json(
            &provider_vtable,
            request_payload.as_ptr(),
            request_payload.len(),
            &mut materialize_handle,
            &mut detached_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::InvalidArgument);
    let detached_message = unsafe { string_value(detached_error) };
    assert!(detached_message.contains("no fitted-adapter store attached"));

    unsafe {
        dagmldata_inmemory_fitted_adapter_store_destroy(store);
        dagmldata_inmemory_provider_destroy(&mut provider_vtable);
    }
}

#[test]
fn rejects_bad_fitted_adapter_manifest_through_abi() {
    let payload = br#"{
  "schema_version": 1,
  "entries": [
    {
      "adapter_id": "snv",
      "fitted_adapter": {
        "schema_version": 1,
        "adapter_id": "snv",
        "adapter_version": "1.0.0",
        "params_fingerprint": "bad"
      }
    }
  ]
}"#;
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_fitted_adapter_manifest_validate_json(
            payload.as_ptr(),
            payload.len(),
            0,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("params fingerprint"),
        "unexpected: {message}"
    );
}

#[test]
fn exports_coordinator_identity_arrow_over_abi() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_identity_arrow_json(
            envelope.as_ptr(),
            envelope.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    assert!(!array.is_null());
    assert!(!schema.is_null());
    unsafe {
        assert_eq!((*array).length, 4);
        assert_eq!((*array).n_children, 7);
        assert_eq!((*schema).n_children, 7);
        assert_eq!(CStr::from_ptr((*schema).format).to_str().unwrap(), "+s");
        let schema_children =
            slice::from_raw_parts((*schema).children, (*schema).n_children as usize);
        let array_children = slice::from_raw_parts((*array).children, (*array).n_children as usize);
        let first_child = schema_children[0];
        assert_eq!(
            CStr::from_ptr((*first_child).name).to_str().unwrap(),
            "observation_id"
        );
        assert_eq!(CStr::from_ptr((*first_child).format).to_str().unwrap(), "u");
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.aug0".to_string()),
                Some("obs.S001.base".to_string()),
                Some("obs.S001.rep1".to_string()),
                Some("obs.S002.base".to_string()),
            ]
        );
        assert_eq!(
            utf8_values(array_children[4]),
            vec![Some("S001".to_string()), None, None, None]
        );
        assert_eq!(
            bool_values(array_children[6]),
            vec![true, false, false, false]
        );
        dagmldata_arrow_array_free(array);
        dagmldata_arrow_schema_free(schema);
    }
}

#[test]
fn exports_coordinator_target_arrow_over_abi() {
    let envelope: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let materialization_request: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    ))
    .unwrap();
    let request = serde_json::json!({
        "envelope": envelope,
        "materialization_request": materialization_request,
        "view": {
            "sample_ids": ["S001"],
            "include_augmented": false
        },
        "target_table": {
            "target_id": "y",
            "values": [
                {"sample_id": "S001", "value": 42.0},
                {"sample_id": "S002", "value": 7.0}
            ]
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_target_arrow_json(
            request.as_ptr(),
            request.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!((*array).length, 1);
        assert_eq!((*array).n_children, 3);
        assert_eq!(CStr::from_ptr((*schema).format).to_str().unwrap(), "+s");
        let array_children = slice::from_raw_parts((*array).children, (*array).n_children as usize);
        assert_eq!(
            utf8_values(array_children[0]),
            vec![Some("S001".to_string())]
        );
        assert_eq!(f64_values(array_children[2]), vec![Some(42.0)]);
        dagmldata_arrow_array_free(array);
        dagmldata_arrow_schema_free(schema);
    }
}

#[test]
fn exports_coordinator_multi_target_arrow_over_abi() {
    let envelope: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let materialization_request: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    ))
    .unwrap();
    let request = serde_json::json!({
        "envelope": envelope,
        "materialization_request": materialization_request,
        "view": {
            "sample_ids": ["S002", "S001"],
            "include_augmented": false
        },
        "target_tables": [
            {
                "target_id": "y",
                "values": [
                    {"sample_id": "S001", "value": 42.0},
                    {"sample_id": "S002", "value": 7.0}
                ]
            },
            {
                "target_id": "protein",
                "values": [
                    {"sample_id": "S001", "value": 12.5}
                ]
            }
        ]
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_multi_target_arrow_json(
            request.as_ptr(),
            request.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!((*array).length, 2);
        assert_eq!((*array).n_children, 3);
        assert_eq!(CStr::from_ptr((*schema).format).to_str().unwrap(), "+s");
        let array_children = slice::from_raw_parts((*array).children, (*array).n_children as usize);
        assert_eq!(
            utf8_values(array_children[0]),
            vec![Some("S002".to_string()), Some("S001".to_string())]
        );
        assert_eq!(f64_values(array_children[1]), vec![Some(7.0), Some(42.0)]);
        assert_eq!(f64_values(array_children[2]), vec![None, Some(12.5)]);
        let schema_children =
            slice::from_raw_parts((*schema).children, (*schema).n_children as usize);
        assert_eq!(
            CStr::from_ptr((*schema_children[1]).name).to_str().unwrap(),
            "y"
        );
        assert_eq!(
            CStr::from_ptr((*schema_children[2]).name).to_str().unwrap(),
            "protein"
        );
        dagmldata_arrow_array_free(array);
        dagmldata_arrow_schema_free(schema);
    }
}

#[test]
fn exports_coordinator_feature_arrow_over_abi() {
    let envelope: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let materialization_request: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    ))
    .unwrap();
    let request = serde_json::json!({
        "envelope": envelope,
        "materialization_request": materialization_request,
        "view": {
            "sample_ids": ["S001"],
            "columns": ["f1"],
            "include_augmented": false
        },
        "feature_table": {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "rows": [
                {"observation_id": "obs.S001.base", "values": [1.0, 10.0]},
                {"observation_id": "obs.S001.rep1", "values": [2.0, 20.0]},
                {"observation_id": "obs.S001.aug0", "values": [3.0, 30.0]},
                {"observation_id": "obs.S002.base", "values": [4.0, 40.0]}
            ]
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_feature_arrow_json(
            request.as_ptr(),
            request.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!((*array).length, 2);
        assert_eq!((*array).n_children, 3);
        let array_children = slice::from_raw_parts((*array).children, (*array).n_children as usize);
        let schema_children =
            slice::from_raw_parts((*schema).children, (*schema).n_children as usize);
        assert_eq!(
            CStr::from_ptr((*schema_children[2]).name).to_str().unwrap(),
            "f1"
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.base".to_string()),
                Some("obs.S001.rep1".to_string()),
            ]
        );
        assert_eq!(f64_values(array_children[2]), vec![Some(10.0), Some(20.0)]);
        dagmldata_arrow_array_free(array);
        dagmldata_arrow_schema_free(schema);
    }
}

#[test]
fn exports_coordinator_feature_fusion_arrow_over_abi() {
    let request = serde_json::json!({
        "schema_version": 1,
        "feature_set_id": "fused",
        "sources": [
            {
                "source_id": "nir",
                "block": {
                    "feature_set_id": "nir_x",
                    "representation_id": "tabular_numeric",
                    "feature_names": ["n0"],
                    "observation_ids": ["obs.S001.r1", "obs.S001.r2", "obs.S002.r1"],
                    "sample_ids": ["S001", "S001", "S002"],
                    "values": [[1.0], [2.0], [3.0]]
                }
            },
            {
                "source_id": "chem",
                "block": {
                    "feature_set_id": "chem_x",
                    "representation_id": "tabular_numeric",
                    "feature_names": ["c0"],
                    "observation_ids": ["chem.S001", "chem.S002"],
                    "sample_ids": ["S001", "S002"],
                    "values": [[10.0], [20.0]]
                }
            }
        ],
        "alignment": {
            "mode": "inner",
            "sample_ids": ["S001", "S002"],
            "masks": [
                {"source_id": "nir", "sample_ids": ["S001", "S002"], "present": [true, true]},
                {"source_id": "chem", "sample_ids": ["S001", "S002"], "present": [true, true]}
            ]
        },
        "source_layout": {
            "kind": "by_source_concat",
            "source_order": ["nir", "chem"],
            "blocks": [
                {
                    "source_id": "nir",
                    "preprocessing_output": {
                        "feature_set_id": "nir_x",
                        "representation_id": "tabular_numeric",
                        "adapter_id": "preprocess_nir",
                        "fit_scope": "fold_train"
                    },
                    "column_start": 0,
                    "column_count": 1,
                    "feature_names": ["n0"]
                },
                {
                    "source_id": "chem",
                    "preprocessing_output": {
                        "feature_set_id": "chem_x",
                        "representation_id": "tabular_numeric",
                        "adapter_id": "preprocess_chem",
                        "fit_scope": "fold_train"
                    },
                    "column_start": 1,
                    "column_count": 1,
                    "feature_names": ["c0"]
                }
            ],
            "concat": {
                "feature_set_id": "fused",
                "representation_id": "tabular_numeric",
                "axis": "feature",
                "total_column_count": 2,
                "preserve_source_order": true,
                "namespace_columns": true
            }
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_feature_fusion_arrow_json(
            request.as_ptr(),
            request.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!((*array).length, 3);
        assert_eq!((*array).n_children, 4);
        let array_children = slice::from_raw_parts((*array).children, (*array).n_children as usize);
        let schema_children =
            slice::from_raw_parts((*schema).children, (*schema).n_children as usize);
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.r1".to_string()),
                Some("obs.S001.r2".to_string()),
                Some("obs.S002.r1".to_string()),
            ]
        );
        assert_eq!(
            CStr::from_ptr((*schema_children[2]).name).to_str().unwrap(),
            "nir.n0"
        );
        assert_eq!(
            CStr::from_ptr((*schema_children[3]).name).to_str().unwrap(),
            "chem.c0"
        );
        assert_eq!(
            f64_values(array_children[2]),
            vec![Some(1.0), Some(2.0), Some(3.0)]
        );
        assert_eq!(
            f64_values(array_children[3]),
            vec![Some(10.0), Some(10.0), Some(20.0)]
        );
        dagmldata_arrow_array_free(array);
        dagmldata_arrow_schema_free(schema);
    }
}

#[test]
fn exports_coordinator_feature_collation_json_over_abi() {
    let request = serde_json::json!({
        "feature_block": {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "observation_ids": ["obs.S001", "obs.S002"],
            "sample_ids": ["S001", "S002"],
            "values": [[1.0, null], [3.0, 4.0]]
        },
        "policy": {
            "emit_mask": true
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut out_json = DagMlDataString::default();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_feature_collation_json(
            request.as_ptr(),
            request.len(),
            &mut out_json,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    assert!(!out_json.ptr.is_null());
    let tensor_json = unsafe { string_value(out_json) };
    let tensor: serde_json::Value = serde_json::from_str(&tensor_json).unwrap();
    assert_eq!(tensor["shape"], serde_json::json!([2, 2]));
    assert_eq!(tensor["values"], serde_json::json!([1.0, 0.0, 3.0, 4.0]));
    assert_eq!(
        tensor["presence_mask"],
        serde_json::json!([true, true, true, true])
    );
    assert_eq!(
        tensor["validity_mask"],
        serde_json::json!([true, false, true, true])
    );
}

#[test]
fn exports_coordinator_feature_collation_tensor_f64_over_abi() {
    let request = serde_json::json!({
        "feature_block": {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "observation_ids": ["obs.S001", "obs.S002"],
            "sample_ids": ["S001", "S002"],
            "values": [[1.0, null], [3.0, 4.0]]
        },
        "policy": {
            "emit_mask": true
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut tensor = DagMlDataTensorF64::default();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_feature_collation_tensor_f64_json(
            request.as_ptr(),
            request.len(),
            &mut tensor,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!(tensor.abi_version, DAG_ML_DATA_TENSOR_F64_ABI_VERSION);
        assert_eq!(borrowed_string(&tensor.block_id), "x");
        assert_eq!(
            borrowed_string(&tensor.representation_id),
            "tabular_numeric"
        );
        assert_eq!(
            string_array_values(tensor.observation_ids),
            vec!["obs.S001", "obs.S002"]
        );
        assert_eq!(string_array_values(tensor.sample_ids), vec!["S001", "S002"]);
        assert_eq!(usize_array_values(tensor.shape), vec![2, 2]);
        assert_eq!(f64_array_values(tensor.values), vec![1.0, 0.0, 3.0, 4.0]);
        assert_eq!(u8_array_values(tensor.presence_mask), vec![1, 1, 1, 1]);
        assert_eq!(u8_array_values(tensor.validity_mask), vec![1, 0, 1, 1]);
        assert_eq!(string_array_values(tensor.feature_names), vec!["f0", "f1"]);
        dagmldata_tensor_f64_free(tensor);
    }
}

#[test]
fn exports_coordinator_feature_collation_tensor_f32_over_abi() {
    let request = serde_json::json!({
        "feature_block": {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "observation_ids": ["obs.S001", "obs.S002"],
            "sample_ids": ["S001", "S002"],
            "values": [[1.0, null], [3.0, 4.5]]
        },
        "policy": {
            "emit_mask": true
        }
    });
    let request = serde_json::to_vec(&request).unwrap();
    let mut tensor = DagMlDataTensorF32::default();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_feature_collation_tensor_f32_json(
            request.as_ptr(),
            request.len(),
            &mut tensor,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!(tensor.abi_version, DAG_ML_DATA_TENSOR_F32_ABI_VERSION);
        assert_eq!(borrowed_string(&tensor.block_id), "x");
        assert_eq!(
            borrowed_string(&tensor.representation_id),
            "tabular_numeric"
        );
        assert_eq!(
            string_array_values(tensor.observation_ids),
            vec!["obs.S001", "obs.S002"]
        );
        assert_eq!(string_array_values(tensor.sample_ids), vec!["S001", "S002"]);
        assert_eq!(usize_array_values(tensor.shape), vec![2, 2]);
        assert_eq!(
            f32_array_values(tensor.values),
            vec![1.0_f32, 0.0, 3.0, 4.5]
        );
        assert_eq!(u8_array_values(tensor.presence_mask), vec![1, 1, 1, 1]);
        assert_eq!(u8_array_values(tensor.validity_mask), vec![1, 0, 1, 1]);
        assert_eq!(string_array_values(tensor.feature_names), vec!["f0", "f1"]);
        dagmldata_tensor_f32_free(tensor);
    }

    let overflow_request = serde_json::json!({
        "feature_block": {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0"],
            "observation_ids": ["obs.S001"],
            "sample_ids": ["S001"],
            "values": [[1.0e40]]
        },
        "policy": {"emit_mask": false}
    });
    let overflow_request = serde_json::to_vec(&overflow_request).unwrap();
    let mut overflow_tensor = DagMlDataTensorF32::default();
    let mut overflow_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_coordinator_feature_collation_tensor_f32_json(
            overflow_request.as_ptr(),
            overflow_request.len(),
            &mut overflow_tensor,
            &mut overflow_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert_eq!(
        overflow_tensor.abi_version,
        DAG_ML_DATA_TENSOR_F32_ABI_VERSION
    );
    assert!(overflow_tensor.values.ptr.is_null());
    let overflow_message = unsafe { string_value(overflow_error) };
    assert!(
        overflow_message.contains("does not round-trip into a finite f32"),
        "unexpected overflow error: {overflow_message}"
    );
}

#[test]
fn inmemory_provider_feature_arrow_accepts_fusion_selector_json() {
    let (envelope, materialization_request) = multisource_provider_fixture();
    let target_tables = b"[]";
    let feature_tables = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "nir_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["n0"],
            "rows": [
                {"observation_id": "obs.S001.r1", "values": [1.0]},
                {"observation_id": "obs.S001.r2", "values": [2.0]},
                {"observation_id": "obs.S002.r1", "values": [3.0]}
            ]
        },
        {
            "feature_set_id": "chem_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["c0"],
            "rows": [
                {"observation_id": "chem.S001", "values": [10.0]},
                {"observation_id": "chem.S002", "values": [20.0]}
            ]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let materialize = vtable.materialize.unwrap();
    let status = unsafe {
        materialize(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S001", "S002"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let make_view = vtable.make_view.unwrap();
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let fusion_selector = serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "feature_set_id": "fused",
        "sources": [
            {"source_id": "nir", "feature_set_id": "nir_x"},
            {"source_id": "chem", "feature_set_id": "chem_x"}
        ],
        "alignment": {
            "mode": "inner",
            "sample_ids": ["S001", "S002"],
            "masks": [
                {"source_id": "nir", "sample_ids": ["S001", "S002"], "present": [true, true]},
                {"source_id": "chem", "sample_ids": ["S001", "S002"], "present": [true, true]}
            ]
        }
    }))
    .unwrap();
    let mut feature_array = std::ptr::null_mut();
    let mut feature_schema = std::ptr::null_mut();
    let feature_arrow = vtable.feature_arrow.unwrap();
    let status = unsafe {
        feature_arrow(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: fusion_selector.as_ptr(),
                len: fusion_selector.len(),
            },
            &mut feature_array,
            &mut feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        assert_eq!((*feature_array).length, 3);
        assert_eq!((*feature_array).n_children, 4);
        let array_children = slice::from_raw_parts(
            (*feature_array).children,
            (*feature_array).n_children as usize,
        );
        let schema_children = slice::from_raw_parts(
            (*feature_schema).children,
            (*feature_schema).n_children as usize,
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.r1".to_string()),
                Some("obs.S001.r2".to_string()),
                Some("obs.S002.r1".to_string()),
            ]
        );
        assert_eq!(
            CStr::from_ptr((*schema_children[2]).name).to_str().unwrap(),
            "nir.n0"
        );
        assert_eq!(
            CStr::from_ptr((*schema_children[3]).name).to_str().unwrap(),
            "chem.c0"
        );
        assert_eq!(
            f64_values(array_children[2]),
            vec![Some(1.0), Some(2.0), Some(3.0)]
        );
        assert_eq!(
            f64_values(array_children[3]),
            vec![Some(10.0), Some(10.0), Some(20.0)]
        );
        dagmldata_arrow_array_free(feature_array);
        dagmldata_arrow_schema_free(feature_schema);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_make_view_forwards_branch_view_by_source_filter() {
    // The C ABI provider's `provider_make_view` deserializes a
    // `DataView` JSON, which carries `branch_view`. The arena
    // intersects `view.source_ids` (if any) with the branch
    // selector's `source_ids` (BySource mode) before filtering
    // relations. This test pins that contract end-to-end through
    // the C ABI by selecting only the NIR source and asserting
    // that the chem observation does not appear in view_identity.
    let (envelope, materialization_request) = multisource_provider_fixture();
    let target_tables = b"[]";
    let feature_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let materialize = vtable.materialize.unwrap();
    let status = unsafe {
        materialize(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let branch_view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S001", "S002"],
        "source_ids": ["nir", "chem"],
        "include_augmented": false,
        "branch_view": {
            "view_id": "branch_view:nir-only",
            "branch_id": "branch:nir",
            "mode": "by_source",
            "selector": {
                "source_ids": ["nir"]
            }
        }
    }))
    .unwrap();
    let mut view_handle = 0;
    let make_view = vtable.make_view.unwrap();
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: branch_view_json.as_ptr(),
                len: branch_view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(
        status,
        DagMlDataStatusCode::Ok,
        "make_view must accept a by_source branch_view payload"
    );

    let mut identity_array = std::ptr::null_mut();
    let mut identity_schema = std::ptr::null_mut();
    let view_identity = vtable.view_identity.unwrap();
    let status = unsafe {
        view_identity(
            vtable.user_data,
            view_handle,
            &mut identity_array,
            &mut identity_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        // NIR fixture has 3 observations across S001 (r1 + r2) and
        // S002 (r1). The chem observation `chem.S001` must be
        // filtered out by the branch selector.
        assert_eq!((*identity_array).length, 3);
        let array_children = slice::from_raw_parts(
            (*identity_array).children,
            (*identity_array).n_children as usize,
        );
        let observation_ids = utf8_values(array_children[0]);
        assert_eq!(
            observation_ids,
            vec![
                Some("obs.S001.r1".to_string()),
                Some("obs.S001.r2".to_string()),
                Some("obs.S002.r1".to_string())
            ],
            "branch_view by_source must restrict the identity table to the selected source"
        );
        dagmldata_arrow_array_free(identity_array);
        dagmldata_arrow_schema_free(identity_schema);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_make_view_refuses_unconstrained_branch_view_selector() {
    // A syntactically valid branch view with an empty by_metadata selector
    // must fail as a contract validation error rather than returning an
    // unfiltered view. Native by_metadata/by_tag/by_filter execution is
    // covered by the core/provider tests; this ABI test locks the typed
    // refusal path independently of JSON parsing.
    use dag_ml_data_core::DataView;
    let (envelope, materialization_request) = multisource_provider_fixture();
    let target_tables = b"[]";
    let feature_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut data_handle = 0;
    let materialize = vtable.materialize.unwrap();
    let status = unsafe {
        materialize(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let by_metadata_view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S001", "S002"],
        "source_ids": ["nir", "chem"],
        "include_augmented": false,
        "branch_view": {
            "view_id": "branch_view:by-metadata",
            "branch_id": "branch:metadata",
            "mode": "by_metadata",
            "selector": {
                "metadata": {}
            }
        }
    }))
    .unwrap();
    // Sanity guard: the JSON parses as a DataView at the core level, so
    // the C ABI's refusal below is validation rather than parse failure.
    let parsed: DataView = serde_json::from_slice(&by_metadata_view_json)
        .expect("by_metadata DataView JSON must parse via dag-ml-data-core");
    assert!(parsed.branch_view.is_some());
    let mut view_handle = 0;
    let make_view = vtable.make_view.unwrap();
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: by_metadata_view_json.as_ptr(),
                len: by_metadata_view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(
        status,
        DagMlDataStatusCode::ValidationError,
        "make_view must refuse an unconstrained branch_view selector"
    );
    assert_eq!(view_handle, 0);

    // A valid native predicate plus an unknown sibling selector key must
    // fail during JSON decoding, before the provider can select rows. This
    // prevents a misspelled constraint from silently widening a branch.
    let unknown_selector_key_json = serde_json::to_vec(&serde_json::json!({
        "branch_view": {
            "view_id": "branch_view:unknown-selector-key",
            "branch_id": "branch:unknown-selector-key",
            "mode": "by_filter",
            "selector": {
                "filter": {"metadata_equals": {"io.partition": "train"}},
                "tags_al": ["clean"]
            }
        }
    }))
    .unwrap();
    assert!(
        serde_json::from_slice::<DataView>(&unknown_selector_key_json).is_err(),
        "unknown selector keys must not be silently ignored"
    );
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: unknown_selector_key_json.as_ptr(),
                len: unknown_selector_key_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(
        status,
        DagMlDataStatusCode::ValidationError,
        "C ABI make_view must refuse an unknown selector key before projection"
    );
    assert_eq!(view_handle, 0);

    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_feature_collation_uses_provider_buffers_and_fusion_selector() {
    let (envelope, materialization_request) = multisource_provider_fixture();
    let target_tables = b"[]";
    let feature_tables = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "nir_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["n0"],
            "rows": [
                {"observation_id": "obs.S001.r1", "values": [1.0]},
                {"observation_id": "obs.S001.r2", "values": [2.0]},
                {"observation_id": "obs.S002.r1", "values": [3.0]}
            ]
        },
        {
            "feature_set_id": "chem_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["c0"],
            "rows": [
                {"observation_id": "chem.S001", "values": [10.0]},
                {"observation_id": "chem.S002", "values": [20.0]}
            ]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S001", "S002"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let status = unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let selector = serde_json::to_vec(&serde_json::json!({
        "fusion": {
            "schema_version": 1,
            "feature_set_id": "fused",
            "sources": [
                {"source_id": "nir", "feature_set_id": "nir_x", "columns": ["n0"]},
                {"source_id": "chem", "feature_set_id": "chem_x", "columns": ["c0"]}
            ],
            "alignment": {
                "mode": "inner",
                "sample_ids": ["S001", "S002"],
                "masks": [
                    {"source_id": "nir", "sample_ids": ["S001", "S002"], "present": [true, true]},
                    {"source_id": "chem", "sample_ids": ["S001", "S002"], "present": [true, true]}
                ]
            },
            "source_layout": {
                "kind": "by_source_concat",
                "source_order": ["nir", "chem"],
                "blocks": [
                    {
                        "source_id": "nir",
                        "preprocessing_output": {
                            "feature_set_id": "nir_x",
                            "representation_id": "tabular_numeric",
                            "adapter_id": "preprocess_nir",
                            "fit_scope": "fold_train"
                        },
                        "column_start": 0,
                        "column_count": 1,
                        "feature_names": ["n0"]
                    },
                    {
                        "source_id": "chem",
                        "preprocessing_output": {
                            "feature_set_id": "chem_x",
                            "representation_id": "tabular_numeric",
                            "adapter_id": "preprocess_chem",
                            "fit_scope": "fold_train"
                        },
                        "column_start": 1,
                        "column_count": 1,
                        "feature_names": ["c0"]
                    }
                ],
                "concat": {
                    "feature_set_id": "fused",
                    "representation_id": "tabular_numeric",
                    "axis": "feature",
                    "total_column_count": 2,
                    "preserve_source_order": true,
                    "namespace_columns": true
                }
            }
        },
        "policy": {
            "emit_mask": true
        }
    }))
    .unwrap();
    let mut out_json = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut out_json,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    let tensor_json = unsafe { string_value(out_json) };
    let tensor: serde_json::Value = serde_json::from_str(&tensor_json).unwrap();
    assert_eq!(tensor["shape"], serde_json::json!([3, 2]));
    assert_eq!(
        tensor["observation_ids"],
        serde_json::json!(["obs.S001.r1", "obs.S001.r2", "obs.S002.r1"])
    );
    assert_eq!(
        tensor["values"],
        serde_json::json!([1.0, 10.0, 2.0, 10.0, 3.0, 20.0])
    );
    assert_eq!(
        tensor["feature_names"],
        serde_json::json!(["nir.n0", "chem.c0"])
    );
    assert_eq!(
        tensor["presence_mask"],
        serde_json::json!([true, true, true, true, true, true])
    );

    let mut tensor = DagMlDataTensorF64::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut tensor,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!(usize_array_values(tensor.shape), vec![3, 2]);
        assert_eq!(
            string_array_values(tensor.observation_ids),
            vec!["obs.S001.r1", "obs.S001.r2", "obs.S002.r1"]
        );
        assert_eq!(
            f64_array_values(tensor.values),
            vec![1.0, 10.0, 2.0, 10.0, 3.0, 20.0]
        );
        assert_eq!(
            string_array_values(tensor.feature_names),
            vec!["nir.n0", "chem.c0"]
        );
        assert_eq!(
            u8_array_values(tensor.presence_mask),
            vec![1, 1, 1, 1, 1, 1]
        );
        dagmldata_tensor_f64_free(tensor);
    }

    unsafe {
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

/// Phase B: a contiguous uint8 RGB ND tensor `[N,H,W]` round-trips through
/// the provider — constructed from a borrowed view, bound at materialize,
/// and exported view-filtered + axis-0-gathered in relation order.
#[test]
fn inmemory_provider_new_with_tensor_views_contiguous_u8_round_trips() {
    use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec, TypeId};

    let representation_id = RepresentationId::new("rgb_image").unwrap();
    let native_representation = RepresentationSpec {
        id: representation_id.clone(),
        type_id: TypeId::new("image").unwrap(),
        rank: Some(2),
        axes: vec![
            AxisSpec {
                name: "sample".to_string(),
                kind: AxisKind::Sample,
                unit: None,
                size: Some(3),
                variable: false,
                coordinate: None,
            },
            AxisSpec {
                name: "pixel".to_string(),
                kind: AxisKind::Feature,
                unit: None,
                size: Some(4),
                variable: false,
                coordinate: None,
            },
        ],
        container: "pil_image_batch".to_string(),
        dtype: Some("uint8".to_string()),
        sparse: false,
        ragged: false,
        signal_type: None,
    };
    let schema = single_source_dataset_schema("image", "image", native_representation);
    let (envelope, materialization_request) =
        single_modality_provider_fixture(&schema, &representation_id);

    // [3, 2, 2] contiguous uint8 tensor over obs.s1..s3.
    let tensor_id = bytes_view(b"rgb");
    let repr = bytes_view(b"rgb_image");
    let container = bytes_view(b"pil_image_batch");
    let observation_ids = [
        bytes_view(b"obs.s1"),
        bytes_view(b"obs.s2"),
        bytes_view(b"obs.s3"),
    ];
    let shape = [3usize, 2, 2];
    let data: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let views = [DagMlDataBorrowedTensorView {
        abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
        tensor_id,
        representation_id: repr,
        container,
        dtype: DagMlDataTensorDType::U8 as u32,
        data: data.as_ptr(),
        data_len: data.len(),
        shape: shape.as_ptr(),
        strides_bytes: std::ptr::null(),
        rank: shape.len(),
        observation_ids: observation_ids.as_ptr(),
        sample_ids: std::ptr::null(),
        ids_len: observation_ids.len(),
        row_presence_mask: std::ptr::null(),
        row_presence_len: 0,
    }];
    let target_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_tensor_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            views.as_ptr(),
            views.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    // View selects s3 then s1; the export gathers those axis-0 rows in order.
    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["s3", "s1"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let status = unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let selector = serde_json::to_vec(&serde_json::json!({"tensor_id": "rgb"})).unwrap();
    let mut tensor = DagMlDataOwnedTensor::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_nd_tensor_export_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut tensor,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!(tensor.dtype, DagMlDataTensorDType::U8);
        assert_eq!(usize_array_values(tensor.shape), vec![2, 2, 2]);
        // s3 row (bytes 8..12) then s1 row (0..4).
        assert_eq!(u8_array_values(tensor.data), vec![8, 9, 10, 11, 0, 1, 2, 3]);
        assert_eq!(
            string_array_values(tensor.observation_ids),
            vec!["obs.s3", "obs.s1"]
        );
        assert_eq!(string_array_values(tensor.sample_ids), vec!["s3", "s1"]);
        dagmldata_nd_tensor_free(tensor);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

/// Phase B: a STRIDED borrowed tensor is gathered into canonical row-major
/// bytes (strides discarded). [3,2] u8 with a 1-byte row pad.
#[test]
fn inmemory_provider_new_with_tensor_views_gathers_strided_input() {
    use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec, TypeId};

    let representation_id = RepresentationId::new("rgb_image").unwrap();
    let native_representation = RepresentationSpec {
        id: representation_id.clone(),
        type_id: TypeId::new("image").unwrap(),
        rank: Some(2),
        axes: vec![
            AxisSpec {
                name: "sample".to_string(),
                kind: AxisKind::Sample,
                unit: None,
                size: Some(3),
                variable: false,
                coordinate: None,
            },
            AxisSpec {
                name: "pixel".to_string(),
                kind: AxisKind::Feature,
                unit: None,
                size: Some(2),
                variable: false,
                coordinate: None,
            },
        ],
        container: "ndarray".to_string(),
        dtype: Some("uint8".to_string()),
        sparse: false,
        ragged: false,
        signal_type: None,
    };
    let schema = single_source_dataset_schema("image", "image", native_representation);
    let (envelope, materialization_request) =
        single_modality_provider_fixture(&schema, &representation_id);

    let observation_ids = [
        bytes_view(b"obs.s1"),
        bytes_view(b"obs.s2"),
        bytes_view(b"obs.s3"),
    ];
    let shape = [3usize, 2];
    // Row stride 3 (1 byte trailing pad), element stride 1: rows are
    // [10,11,_], [20,21,_], [30,31,_].
    let strides = [3isize, 1];
    let data: [u8; 9] = [10, 11, 99, 20, 21, 99, 30, 31, 99];
    let views = [DagMlDataBorrowedTensorView {
        abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
        tensor_id: bytes_view(b"rgb"),
        representation_id: bytes_view(b"rgb_image"),
        container: bytes_view(b"ndarray"),
        dtype: DagMlDataTensorDType::U8 as u32,
        data: data.as_ptr(),
        data_len: data.len(),
        shape: shape.as_ptr(),
        strides_bytes: strides.as_ptr(),
        rank: shape.len(),
        observation_ids: observation_ids.as_ptr(),
        sample_ids: std::ptr::null(),
        ids_len: observation_ids.len(),
        row_presence_mask: std::ptr::null(),
        row_presence_len: 0,
    }];
    let target_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_tensor_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            views.as_ptr(),
            views.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut data_handle = 0;
    unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["s1", "s2", "s3"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    let selector = serde_json::to_vec(&serde_json::json!({"tensor_id": "rgb"})).unwrap();
    let mut tensor = DagMlDataOwnedTensor::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_nd_tensor_export_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut tensor,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        assert_eq!(usize_array_values(tensor.shape), vec![3, 2]);
        // Strides discarded: canonical contiguous bytes, no pad byte 99.
        assert_eq!(u8_array_values(tensor.data), vec![10, 11, 20, 21, 30, 31]);
        dagmldata_nd_tensor_free(tensor);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

/// Phase B: the constructor rejects a contiguous view whose data length does
/// not match `shape * element_size`.
#[test]
fn inmemory_provider_new_with_tensor_views_rejects_bad_data_len() {
    let observation_ids = [bytes_view(b"obs.s1"), bytes_view(b"obs.s2")];
    let shape = [2usize, 2];
    let data: [u8; 3] = [1, 2, 3]; // expected 4 bytes
    let views = [DagMlDataBorrowedTensorView {
        abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
        tensor_id: bytes_view(b"rgb"),
        representation_id: bytes_view(b"rgb_image"),
        container: bytes_view(b"ndarray"),
        dtype: DagMlDataTensorDType::U8 as u32,
        data: data.as_ptr(),
        data_len: data.len(),
        shape: shape.as_ptr(),
        strides_bytes: std::ptr::null(),
        rank: shape.len(),
        observation_ids: observation_ids.as_ptr(),
        sample_ids: std::ptr::null(),
        ids_len: observation_ids.len(),
        row_presence_mask: std::ptr::null(),
        row_presence_len: 0,
    }];
    let representation_id = RepresentationId::new("rgb_image").unwrap();
    let schema = {
        use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec, TypeId};
        single_source_dataset_schema(
            "image",
            "image",
            RepresentationSpec {
                id: representation_id.clone(),
                type_id: TypeId::new("image").unwrap(),
                rank: Some(2),
                axes: vec![
                    AxisSpec {
                        name: "sample".to_string(),
                        kind: AxisKind::Sample,
                        unit: None,
                        size: Some(3),
                        variable: false,
                        coordinate: None,
                    },
                    AxisSpec {
                        name: "pixel".to_string(),
                        kind: AxisKind::Feature,
                        unit: None,
                        size: Some(2),
                        variable: false,
                        coordinate: None,
                    },
                ],
                container: "ndarray".to_string(),
                dtype: Some("uint8".to_string()),
                sparse: false,
                ragged: false,
                signal_type: None,
            },
        )
    };
    let (envelope, _request) = single_modality_provider_fixture(&schema, &representation_id);
    let target_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_tensor_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            views.as_ptr(),
            views.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(vtable.user_data.is_null());
    unsafe {
        dagmldata_string_free(error);
    }
}

/// Phase B: an out-of-range dtype code is rejected (not UB) — the borrowed
/// view carries `dtype` as a raw u32.
#[test]
fn inmemory_provider_new_with_tensor_views_rejects_unknown_dtype() {
    use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec, TypeId};

    let observation_ids = [bytes_view(b"obs.s1")];
    let shape = [1usize, 2];
    let data: [u8; 2] = [1, 2];
    let views = [DagMlDataBorrowedTensorView {
        abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
        tensor_id: bytes_view(b"rgb"),
        representation_id: bytes_view(b"rgb_image"),
        container: bytes_view(b"ndarray"),
        dtype: 99, // unknown code
        data: data.as_ptr(),
        data_len: data.len(),
        shape: shape.as_ptr(),
        strides_bytes: std::ptr::null(),
        rank: shape.len(),
        observation_ids: observation_ids.as_ptr(),
        sample_ids: std::ptr::null(),
        ids_len: observation_ids.len(),
        row_presence_mask: std::ptr::null(),
        row_presence_len: 0,
    }];
    let representation_id = RepresentationId::new("rgb_image").unwrap();
    let schema = single_source_dataset_schema(
        "image",
        "image",
        RepresentationSpec {
            id: representation_id.clone(),
            type_id: TypeId::new("image").unwrap(),
            rank: Some(2),
            axes: vec![
                AxisSpec {
                    name: "sample".to_string(),
                    kind: AxisKind::Sample,
                    unit: None,
                    size: Some(3),
                    variable: false,
                    coordinate: None,
                },
                AxisSpec {
                    name: "pixel".to_string(),
                    kind: AxisKind::Feature,
                    unit: None,
                    size: Some(2),
                    variable: false,
                    coordinate: None,
                },
            ],
            container: "ndarray".to_string(),
            dtype: Some("uint8".to_string()),
            sparse: false,
            ragged: false,
            signal_type: None,
        },
    );
    let (envelope, _request) = single_modality_provider_fixture(&schema, &representation_id);
    let target_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_tensor_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            views.as_ptr(),
            views.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(vtable.user_data.is_null());
    unsafe {
        dagmldata_string_free(error);
    }
}

/// Phase A: prove that one modality-neutral provider transports several
/// distinct modalities through a single code path.
///
/// Each case is a different modality expressed purely with the generic
/// contract vocabulary — a free `modality` string plus an `AxisKind`
/// (`Wavelength`, `Feature`, `Time`, `Variant`). The vocabulary has no
/// modality-specific *types*: the only modality-bearing fields are free
/// strings (`modality`, `type_id`, the representation id) and the generic
/// `AxisKind` enum, and the provider code path never branches on any of
/// them. The modality schema is threaded through the provider for real —
/// the envelope's `schema_fingerprint` is the digest of the modality
/// `DatasetSchema`, so a different `AxisKind`/`modality` yields a different
/// digest that the request must carry to materialize. The loop body that
/// drives the provider (`new_with_f64_features_json -> materialize ->
/// make_view -> feature_arrow`) is byte-for-byte identical for every case
/// and asserts the same materialized output, so the only thing that varies
/// between modalities is the schema. That is the "zero per-modality code"
/// claim made concrete. The companion negative test
/// `inmemory_provider_refuses_feature_buffer_with_mismatched_representation`
/// shows the provider really binds on the representation rather than
/// special-casing these names.
#[test]
fn inmemory_provider_materializes_modalities_through_one_provider_code_path() {
    use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec, SignalKind, TypeId};

    struct ModalityCase {
        representation_id: &'static str,
        modality: &'static str,
        type_id: &'static str,
        axis_name: &'static str,
        axis_kind: AxisKind,
        axis_unit: Option<&'static str>,
        container: &'static str,
        signal_type: Option<SignalKind>,
    }

    let cases = [
        ModalityCase {
            representation_id: "signal_1d",
            modality: "nir",
            type_id: "dense_signal",
            axis_name: "wavelength",
            axis_kind: AxisKind::Wavelength,
            axis_unit: Some("nm"),
            container: "ndarray",
            signal_type: Some(SignalKind::Reflectance),
        },
        ModalityCase {
            representation_id: "tabular_numeric",
            modality: "tabular",
            type_id: "table",
            axis_name: "feature",
            axis_kind: AxisKind::Feature,
            axis_unit: None,
            container: "dataframe",
            signal_type: None,
        },
        ModalityCase {
            representation_id: "time_series",
            modality: "timeseries",
            type_id: "dense_series",
            axis_name: "time",
            axis_kind: AxisKind::Time,
            axis_unit: Some("s"),
            container: "ndarray",
            signal_type: None,
        },
        ModalityCase {
            representation_id: "marker_panel",
            modality: "markers",
            type_id: "genotype",
            axis_name: "variant",
            axis_kind: AxisKind::Variant,
            axis_unit: None,
            container: "ndarray",
            signal_type: None,
        },
    ];

    for case in cases {
        let representation_id = RepresentationId::new(case.representation_id).unwrap();

        // 1. The generic contract vocabulary expresses this modality with no
        //    modality-specific type: a `SourceDescriptor` carrying the free
        //    `modality` string and a native representation whose non-sample
        //    axis is the modality's `AxisKind`.
        let native_representation = RepresentationSpec {
            id: representation_id.clone(),
            type_id: TypeId::new(case.type_id).unwrap(),
            rank: Some(2),
            axes: vec![
                AxisSpec {
                    name: "sample".to_string(),
                    kind: AxisKind::Sample,
                    unit: None,
                    size: Some(3),
                    variable: false,
                    coordinate: None,
                },
                AxisSpec {
                    name: case.axis_name.to_string(),
                    kind: case.axis_kind.clone(),
                    unit: case.axis_unit.map(str::to_string),
                    size: Some(2),
                    variable: false,
                    coordinate: None,
                },
            ],
            container: case.container.to_string(),
            dtype: Some("float64".to_string()),
            sparse: false,
            ragged: false,
            signal_type: case.signal_type,
        };
        let schema =
            single_source_dataset_schema(case.modality, case.type_id, native_representation);
        schema.validate().unwrap();
        let source = &schema.sources[0];
        assert_eq!(source.modality, case.modality);
        assert_eq!(source.native_representation.axes[1].kind, case.axis_kind);
        assert_eq!(source.native_representation.id, representation_id);

        // 2. The same provider code path transports this modality. Only the
        //    modality schema changes between iterations; the envelope's
        //    schema_fingerprint is the digest of that schema, so the
        //    modality is bound into materialize-time validation.
        let (envelope, materialization_request) =
            single_modality_provider_fixture(&schema, &representation_id);
        let target_tables = b"[]";
        let feature_matrices = serde_json::to_vec(&serde_json::json!([
            {
                "feature_set_id": "x",
                "representation_id": case.representation_id,
                "feature_names": ["f0", "f1"],
                "observation_ids": ["obs.s1", "obs.s2", "obs.s3"],
                "values": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
                "validity_mask": [true, true, true, true, true, true]
            }
        ]))
        .unwrap();
        let mut vtable = empty_vtable();
        let mut error = DagMlDataString::default();
        let status = unsafe {
            dagmldata_inmemory_provider_new_with_f64_features_json(
                envelope.as_ptr(),
                envelope.len(),
                target_tables.as_ptr(),
                target_tables.len(),
                feature_matrices.as_ptr(),
                feature_matrices.len(),
                &mut vtable,
                &mut error,
            )
        };
        assert_eq!(status, DagMlDataStatusCode::Ok);
        assert!(error.ptr.is_null());

        let mut data_handle = 0;
        let status = unsafe {
            vtable.materialize.unwrap()(
                vtable.user_data,
                0,
                DagMlDataBytesView {
                    ptr: materialization_request.as_ptr(),
                    len: materialization_request.len(),
                },
                &mut data_handle,
            )
        };
        assert_eq!(status, DagMlDataStatusCode::Ok);

        let view_json = serde_json::to_vec(&serde_json::json!({
            "sample_ids": ["s1", "s2", "s3"],
            "include_augmented": false
        }))
        .unwrap();
        let mut view_handle = 0;
        let status = unsafe {
            vtable.make_view.unwrap()(
                vtable.user_data,
                data_handle,
                DagMlDataBytesView {
                    ptr: view_json.as_ptr(),
                    len: view_json.len(),
                },
                &mut view_handle,
            )
        };
        assert_eq!(status, DagMlDataStatusCode::Ok);

        let mut feature_array = std::ptr::null_mut();
        let mut feature_schema = std::ptr::null_mut();
        let feature_set_name = b"x";
        let status = unsafe {
            vtable.feature_arrow.unwrap()(
                vtable.user_data,
                view_handle,
                DagMlDataBytesView {
                    ptr: feature_set_name.as_ptr(),
                    len: feature_set_name.len(),
                },
                &mut feature_array,
                &mut feature_schema,
            )
        };
        assert_eq!(status, DagMlDataStatusCode::Ok);
        unsafe {
            // Columns: [observation_id, sample_id, f0, f1] — identical for
            // every modality.
            assert_eq!((*feature_array).n_children, 4);
            let array_children = slice::from_raw_parts(
                (*feature_array).children,
                (*feature_array).n_children as usize,
            );
            assert_eq!(
                utf8_values(array_children[0]),
                vec![
                    Some("obs.s1".to_string()),
                    Some("obs.s2".to_string()),
                    Some("obs.s3".to_string()),
                ]
            );
            assert_eq!(
                utf8_values(array_children[1]),
                vec![
                    Some("s1".to_string()),
                    Some("s2".to_string()),
                    Some("s3".to_string()),
                ]
            );
            assert_eq!(
                f64_values(array_children[2]),
                vec![Some(1.0), Some(2.0), Some(3.0)]
            );
            assert_eq!(
                f64_values(array_children[3]),
                vec![Some(10.0), Some(20.0), Some(30.0)]
            );
            dagmldata_arrow_array_free(feature_array);
            dagmldata_arrow_schema_free(feature_schema);
            vtable.release.unwrap()(vtable.user_data, view_handle);
            vtable.release.unwrap()(vtable.user_data, data_handle);
            dagmldata_inmemory_provider_destroy(&mut vtable);
        }
    }
}

/// Companion to `inmemory_provider_materializes_modalities_through_one_provider_code_path`:
/// the modality transport is real binding, not name special-casing. The
/// schema/plan materialize `tabular_numeric`, but the feature buffer is
/// tagged with a different representation (`signal_1d`). The provider binds
/// feature buffers by representation at materialize time, so the buffer is
/// never bound and `feature_arrow` is refused. This is what stops the
/// positive test from passing vacuously if the provider ignored the
/// representation.
#[test]
fn inmemory_provider_refuses_feature_buffer_with_mismatched_representation() {
    use dag_ml_data_core::{AxisKind, AxisSpec, RepresentationSpec};

    let materialized = RepresentationId::new("tabular_numeric").unwrap();
    let native_representation = RepresentationSpec {
        id: materialized.clone(),
        type_id: dag_ml_data_core::TypeId::new("table").unwrap(),
        rank: Some(2),
        axes: vec![
            AxisSpec {
                name: "sample".to_string(),
                kind: AxisKind::Sample,
                unit: None,
                size: Some(3),
                variable: false,
                coordinate: None,
            },
            AxisSpec {
                name: "feature".to_string(),
                kind: AxisKind::Feature,
                unit: None,
                size: Some(2),
                variable: false,
                coordinate: None,
            },
        ],
        container: "dataframe".to_string(),
        dtype: Some("float64".to_string()),
        sparse: false,
        ragged: false,
        signal_type: None,
    };
    let schema = single_source_dataset_schema("tabular", "table", native_representation);
    schema.validate().unwrap();
    let (envelope, materialization_request) =
        single_modality_provider_fixture(&schema, &materialized);

    // The feature buffer is tagged with a representation that does NOT match
    // the materialized output representation.
    let feature_matrices = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "x",
            "representation_id": "signal_1d",
            "feature_names": ["f0", "f1"],
            "observation_ids": ["obs.s1", "obs.s2", "obs.s3"],
            "values": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
            "validity_mask": [true, true, true, true, true, true]
        }
    ]))
    .unwrap();
    let target_tables = b"[]";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_matrices.as_ptr(),
            feature_matrices.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["s1", "s2", "s3"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let status = unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut feature_array = std::ptr::null_mut();
    let mut feature_schema = std::ptr::null_mut();
    let feature_set_name = b"x";
    let status = unsafe {
        vtable.feature_arrow.unwrap()(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: feature_set_name.as_ptr(),
                len: feature_set_name.len(),
            },
            &mut feature_array,
            &mut feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(feature_array.is_null());
    assert!(feature_schema.is_null());

    unsafe {
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_refuses_unbound_feature_buffers_for_source_scoped_handle() {
    let (envelope, materialization_request) = multisource_provider_fixture();
    let mut materialization_request: serde_json::Value =
        serde_json::from_slice(&materialization_request).unwrap();
    materialization_request["source_ids"] = serde_json::json!(["nir"]);
    let materialization_request = serde_json::to_vec(&materialization_request).unwrap();
    let target_tables = b"[]";
    let feature_tables = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "nir_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["n0"],
            "rows": [
                {"observation_id": "obs.S001.r1", "values": [1.0]},
                {"observation_id": "obs.S001.r2", "values": [2.0]},
                {"observation_id": "obs.S002.r1", "values": [3.0]}
            ]
        },
        {
            "feature_set_id": "chem_x",
            "representation_id": "tabular_numeric",
            "feature_names": ["c0"],
            "rows": [
                {"observation_id": "chem.S001", "values": [10.0]},
                {"observation_id": "chem.S002", "values": [20.0]}
            ]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut data_manifest_json = DagMlDataString::default();
    let mut data_manifest_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut data_manifest_json,
            &mut data_manifest_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(data_manifest_error.ptr.is_null());
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(data_manifest_json) }).unwrap();
    assert_eq!(manifests.as_array().unwrap().len(), 1);
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("nir_x"));
    assert_eq!(manifests[0]["source_ids"], serde_json::json!(["nir"]));

    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S001", "S002"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let status = unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut chem_array = std::ptr::null_mut();
    let mut chem_schema = std::ptr::null_mut();
    let feature_set_name = b"chem_x";
    let status = unsafe {
        vtable.feature_arrow.unwrap()(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: feature_set_name.as_ptr(),
                len: feature_set_name.len(),
            },
            &mut chem_array,
            &mut chem_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(chem_array.is_null());
    assert!(chem_schema.is_null());

    let selector = serde_json::to_vec(&serde_json::json!({
        "fusion": {
            "schema_version": 1,
            "feature_set_id": "bad_fused",
            "sources": [
                {"source_id": "chem", "feature_set_id": "chem_x"}
            ],
            "alignment": {
                "mode": "inner",
                "sample_ids": ["S001", "S002"],
                "masks": [
                    {"source_id": "chem", "sample_ids": ["S001", "S002"], "present": [true, true]}
                ]
            }
        },
        "policy": {
            "emit_mask": true
        }
    }))
    .unwrap();
    let mut out_json = DagMlDataString::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut out_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(out_json.ptr.is_null());
    unsafe {
        dagmldata_string_free(error);
    }

    let mut tensor = DagMlDataTensorF64::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut tensor,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(tensor.values.ptr.is_null());
    unsafe {
        dagmldata_string_free(error);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_accepts_typed_f64_feature_matrices() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = b"[]";
    let feature_matrices = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "observation_ids": [
                "obs.S001.base",
                "obs.S001.rep1",
                "obs.S001.aug0",
                "obs.S002.base"
            ],
            "values": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 0.0],
            "validity_mask": [true, true, true, true, true, true, true, false]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_matrices.as_ptr(),
            feature_matrices.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let view_json = serde_json::to_vec(&serde_json::json!({
        "sample_ids": ["S002", "S001"],
        "include_augmented": false
    }))
    .unwrap();
    let mut view_handle = 0;
    let status = unsafe {
        vtable.make_view.unwrap()(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut feature_array = std::ptr::null_mut();
    let mut feature_schema = std::ptr::null_mut();
    let feature_set_name = b"x";
    let status = unsafe {
        vtable.feature_arrow.unwrap()(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: feature_set_name.as_ptr(),
                len: feature_set_name.len(),
            },
            &mut feature_array,
            &mut feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        let array_children = slice::from_raw_parts(
            (*feature_array).children,
            (*feature_array).n_children as usize,
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S002.base".to_string()),
                Some("obs.S001.base".to_string()),
                Some("obs.S001.rep1".to_string()),
            ]
        );
        assert_eq!(
            f64_values(array_children[2]),
            vec![Some(4.0), Some(1.0), Some(2.0)]
        );
        assert_eq!(
            f64_values(array_children[3]),
            vec![None, Some(10.0), Some(20.0)]
        );
        dagmldata_arrow_array_free(feature_array);
        dagmldata_arrow_schema_free(feature_schema);
    }

    let selector = serde_json::to_vec(&serde_json::json!({
        "feature_set_id": "x",
        "policy": {
            "emit_mask": true
        }
    }))
    .unwrap();
    let mut tensor = DagMlDataTensorF64::default();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut tensor,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    unsafe {
        assert_eq!(usize_array_values(tensor.shape), vec![3, 2]);
        assert_eq!(
            f64_array_values(tensor.values),
            vec![4.0, 0.0, 1.0, 10.0, 2.0, 20.0]
        );
        assert_eq!(
            u8_array_values(tensor.validity_mask),
            vec![1, 0, 1, 1, 1, 1]
        );
        dagmldata_tensor_f64_free(tensor);
        vtable.release.unwrap()(vtable.user_data, view_handle);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_accepts_borrowed_f64_feature_matrix_views() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = b"[]";
    let feature_names = [bytes_view(b"f0"), bytes_view(b"f1")];
    let observation_ids = [
        bytes_view(b"obs.S001.base"),
        bytes_view(b"obs.S001.rep1"),
        bytes_view(b"obs.S001.aug0"),
        bytes_view(b"obs.S002.base"),
    ];
    let values = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 0.0];
    let validity_mask = [1_u8, 1, 1, 1, 1, 1, 1, 0];
    let matrices = [DagMlDataFeatureMatrixF64View {
        feature_set_id: bytes_view(b"x"),
        representation_id: bytes_view(b"tabular_numeric"),
        feature_names: feature_names.as_ptr(),
        feature_names_len: feature_names.len(),
        observation_ids: observation_ids.as_ptr(),
        observation_ids_len: observation_ids.len(),
        values: values.as_ptr(),
        values_len: values.len(),
        validity_mask: validity_mask.as_ptr(),
        validity_mask_len: validity_mask.len(),
    }];
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            matrices.as_ptr(),
            matrices.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut manifest_json = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut manifest_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));
    assert_eq!(manifests[0]["source_ids"], serde_json::json!(["nir"]));

    let mut invalid_vtable = empty_vtable();
    let invalid_mask = [2_u8];
    let invalid = [DagMlDataFeatureMatrixF64View {
        validity_mask: invalid_mask.as_ptr(),
        validity_mask_len: invalid_mask.len(),
        ..matrices[0]
    }];
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_views(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            invalid.as_ptr(),
            invalid.len(),
            &mut invalid_vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(invalid_vtable.user_data.is_null());
    unsafe {
        dagmldata_string_free(error);
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn inmemory_provider_accepts_borrowed_f64_feature_matrix_columnar_views() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = b"[]";
    let feature_names = [bytes_view(b"f0"), bytes_view(b"f1")];
    let observation_ids = [
        bytes_view(b"obs.S001.base"),
        bytes_view(b"obs.S001.rep1"),
        bytes_view(b"obs.S001.aug0"),
        bytes_view(b"obs.S002.base"),
    ];
    let f0_values = [1.0_f64, 2.0, 3.0, 4.0];
    let f1_values = [10.0_f64, 20.0, 30.0, 0.0];
    let f0_mask = [1_u8, 1, 1, 1];
    let f1_mask = [1_u8, 1, 1, 0];
    let columns = [
        DagMlDataF64ColumnView {
            values: f0_values.as_ptr(),
            values_len: f0_values.len(),
            validity_mask: f0_mask.as_ptr(),
            validity_mask_len: f0_mask.len(),
        },
        DagMlDataF64ColumnView {
            values: f1_values.as_ptr(),
            values_len: f1_values.len(),
            validity_mask: f1_mask.as_ptr(),
            validity_mask_len: f1_mask.len(),
        },
    ];
    let matrices = [DagMlDataFeatureMatrixF64ColumnarView {
        feature_set_id: bytes_view(b"x"),
        representation_id: bytes_view(b"tabular_numeric"),
        feature_names: feature_names.as_ptr(),
        feature_names_len: feature_names.len(),
        observation_ids: observation_ids.as_ptr(),
        observation_ids_len: observation_ids.len(),
        columns: columns.as_ptr(),
        columns_len: columns.len(),
    }];
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_columns(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            matrices.as_ptr(),
            matrices.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut manifest_json = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut manifest_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));
    assert_eq!(manifests[0]["source_ids"], serde_json::json!(["nir"]));

    let mut invalid_vtable = empty_vtable();
    let short_column = [1.0_f64, 2.0];
    let invalid_columns = [DagMlDataF64ColumnView {
        values: short_column.as_ptr(),
        values_len: short_column.len(),
        validity_mask: std::ptr::null(),
        validity_mask_len: 0,
    }];
    let invalid = [DagMlDataFeatureMatrixF64ColumnarView {
        feature_set_id: bytes_view(b"x"),
        representation_id: bytes_view(b"tabular_numeric"),
        feature_names: feature_names.as_ptr(),
        feature_names_len: 1,
        observation_ids: observation_ids.as_ptr(),
        observation_ids_len: observation_ids.len(),
        columns: invalid_columns.as_ptr(),
        columns_len: invalid_columns.len(),
    }];
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_columns(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            invalid.as_ptr(),
            invalid.len(),
            &mut invalid_vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(invalid_vtable.user_data.is_null());

    let mut invalid_mask_vtable = empty_vtable();
    let bad_mask = [2_u8, 1, 1, 1];
    let bad_mask_columns = [
        DagMlDataF64ColumnView {
            values: f0_values.as_ptr(),
            values_len: f0_values.len(),
            validity_mask: bad_mask.as_ptr(),
            validity_mask_len: bad_mask.len(),
        },
        DagMlDataF64ColumnView {
            values: f1_values.as_ptr(),
            values_len: f1_values.len(),
            validity_mask: f1_mask.as_ptr(),
            validity_mask_len: f1_mask.len(),
        },
    ];
    let bad_mask_matrices = [DagMlDataFeatureMatrixF64ColumnarView {
        feature_set_id: bytes_view(b"x"),
        representation_id: bytes_view(b"tabular_numeric"),
        feature_names: feature_names.as_ptr(),
        feature_names_len: feature_names.len(),
        observation_ids: observation_ids.as_ptr(),
        observation_ids_len: observation_ids.len(),
        columns: bad_mask_columns.as_ptr(),
        columns_len: bad_mask_columns.len(),
    }];
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_columns(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            bad_mask_matrices.as_ptr(),
            bad_mask_matrices.len(),
            &mut invalid_mask_vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(invalid_mask_vtable.user_data.is_null());

    let mut mixed_mask_vtable = empty_vtable();
    let mixed_mask_columns = [
        DagMlDataF64ColumnView {
            values: f0_values.as_ptr(),
            values_len: f0_values.len(),
            validity_mask: std::ptr::null(),
            validity_mask_len: 0,
        },
        DagMlDataF64ColumnView {
            values: f1_values.as_ptr(),
            values_len: f1_values.len(),
            validity_mask: f1_mask.as_ptr(),
            validity_mask_len: f1_mask.len(),
        },
    ];
    let mixed_mask_matrices = [DagMlDataFeatureMatrixF64ColumnarView {
        feature_set_id: bytes_view(b"x"),
        representation_id: bytes_view(b"tabular_numeric"),
        feature_names: feature_names.as_ptr(),
        feature_names_len: feature_names.len(),
        observation_ids: observation_ids.as_ptr(),
        observation_ids_len: observation_ids.len(),
        columns: mixed_mask_columns.as_ptr(),
        columns_len: mixed_mask_columns.len(),
    }];
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_f64_feature_columns(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            mixed_mask_matrices.as_ptr(),
            mixed_mask_matrices.len(),
            &mut mixed_mask_vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(mixed_mask_vtable.user_data.is_null());
    let mixed_mask_error = unsafe { string_value(error) };
    assert!(
        mixed_mask_error.contains("either all columns must supply a validity_mask or none"),
        "unexpected mixed-mask error: {mixed_mask_error}"
    );

    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn file_backed_provider_loads_persisted_buffer_store() {
    use dag_ml_data_core::buffer::{NumericFeatureBufferStore, NumericFeatureMatrixF64Columnar};
    use dag_ml_data_core::ids::{ObservationId, RepresentationId};

    let matrix = NumericFeatureMatrixF64Columnar {
        feature_set_id: "x".to_string(),
        representation_id: RepresentationId::new("tabular_numeric").unwrap(),
        feature_names: vec!["f0".to_string(), "f1".to_string()],
        observation_ids: vec![
            ObservationId::new("obs.S001.base").unwrap(),
            ObservationId::new("obs.S001.rep1").unwrap(),
            ObservationId::new("obs.S001.aug0").unwrap(),
            ObservationId::new("obs.S002.base").unwrap(),
        ],
        columns: vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]],
        validity_masks: None,
    };
    let store = NumericFeatureBufferStore::from_f64_column_matrices(vec![matrix]).unwrap();
    let path = std::env::temp_dir().join(format!(
        "dag_ml_data_file_backed_provider_{}.n4d",
        std::process::id()
    ));
    dag_ml_data_core::buffer_file_store::write_store_to_path(&store, &path).unwrap();

    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = b"[]";
    let path_str = path.to_string_lossy().into_owned();
    let path_bytes = path_str.as_bytes();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_from_file(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            path_bytes.as_ptr(),
            path_bytes.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut manifest_json = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut manifest_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));

    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn file_backed_provider_rejects_missing_path() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let missing_path = b"/tmp/dag_ml_data_definitely_missing.n4d";
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_from_file(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            missing_path.as_ptr(),
            missing_path.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(vtable.user_data.is_null());
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("failed to read feature buffer store"),
        "unexpected: {message}"
    );
}

struct FetcherTestState {
    f0_values: Vec<f64>,
    f0_mask: Vec<u8>,
    f1_values: Vec<f64>,
    f1_mask: Vec<u8>,
    feature_set_id: Vec<u8>,
    representation_id: Vec<u8>,
    feature_names: Vec<DagMlDataBytesView>,
    observation_ids: Vec<DagMlDataBytesView>,
    columns_storage: Vec<DagMlDataF64ColumnView>,
    feature_name_strings: Vec<Vec<u8>>,
    observation_id_strings: Vec<Vec<u8>>,
    destroyed: bool,
}

impl FetcherTestState {
    fn new() -> Self {
        let feature_name_strings = vec![b"f0".to_vec(), b"f1".to_vec()];
        let observation_id_strings = vec![
            b"obs.S001.base".to_vec(),
            b"obs.S001.rep1".to_vec(),
            b"obs.S001.aug0".to_vec(),
            b"obs.S002.base".to_vec(),
        ];
        FetcherTestState {
            f0_values: vec![1.0, 2.0, 3.0, 4.0],
            f0_mask: vec![1, 1, 1, 1],
            f1_values: vec![10.0, 20.0, 30.0, 40.0],
            f1_mask: vec![1, 1, 1, 1],
            feature_set_id: b"x".to_vec(),
            representation_id: b"tabular_numeric".to_vec(),
            feature_names: Vec::new(),
            observation_ids: Vec::new(),
            columns_storage: Vec::new(),
            feature_name_strings,
            observation_id_strings,
            destroyed: false,
        }
    }
}

unsafe extern "C" fn fetcher_callback(
    user_data: *mut c_void,
    feature_set_id: DagMlDataBytesView,
    _content_fingerprint: DagMlDataBytesView,
    out_view: *mut DagMlDataFeatureMatrixF64ColumnarView,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    let state = &mut *user_data.cast::<FetcherTestState>();
    let requested = std::slice::from_raw_parts(feature_set_id.ptr, feature_set_id.len);
    if requested != state.feature_set_id.as_slice() {
        set_error_message(error_out, "fetcher saw unexpected feature_set_id");
        return DagMlDataStatusCode::ValidationError;
    }
    state.feature_names = state
        .feature_name_strings
        .iter()
        .map(|name| DagMlDataBytesView {
            ptr: name.as_ptr(),
            len: name.len(),
        })
        .collect();
    state.observation_ids = state
        .observation_id_strings
        .iter()
        .map(|id| DagMlDataBytesView {
            ptr: id.as_ptr(),
            len: id.len(),
        })
        .collect();
    state.columns_storage = vec![
        DagMlDataF64ColumnView {
            values: state.f0_values.as_ptr(),
            values_len: state.f0_values.len(),
            validity_mask: state.f0_mask.as_ptr(),
            validity_mask_len: state.f0_mask.len(),
        },
        DagMlDataF64ColumnView {
            values: state.f1_values.as_ptr(),
            values_len: state.f1_values.len(),
            validity_mask: state.f1_mask.as_ptr(),
            validity_mask_len: state.f1_mask.len(),
        },
    ];
    *out_view = DagMlDataFeatureMatrixF64ColumnarView {
        feature_set_id: DagMlDataBytesView {
            ptr: state.feature_set_id.as_ptr(),
            len: state.feature_set_id.len(),
        },
        representation_id: DagMlDataBytesView {
            ptr: state.representation_id.as_ptr(),
            len: state.representation_id.len(),
        },
        feature_names: state.feature_names.as_ptr(),
        feature_names_len: state.feature_names.len(),
        observation_ids: state.observation_ids.as_ptr(),
        observation_ids_len: state.observation_ids.len(),
        columns: state.columns_storage.as_ptr(),
        columns_len: state.columns_storage.len(),
    };
    DagMlDataStatusCode::Ok
}

unsafe extern "C" fn fetcher_destroy(user_data: *mut c_void) {
    let state = &mut *user_data.cast::<FetcherTestState>();
    state.destroyed = true;
}

unsafe extern "C" fn fetcher_failure(
    _user_data: *mut c_void,
    _feature_set_id: DagMlDataBytesView,
    _content_fingerprint: DagMlDataBytesView,
    _out_view: *mut DagMlDataFeatureMatrixF64ColumnarView,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    set_error_message(error_out, "fetcher deliberately refused");
    DagMlDataStatusCode::ValidationError
}

/// Misbehaving callback: writes the columnar view normally AND
/// populates `error_out` even though it returns `Ok`. The provider
/// must free that error string defensively so we do not leak host
/// memory. Verified by inspection rather than a Miri leak check.
unsafe extern "C" fn fetcher_ok_with_error_string(
    user_data: *mut c_void,
    feature_set_id: DagMlDataBytesView,
    content_fingerprint: DagMlDataBytesView,
    out_view: *mut DagMlDataFeatureMatrixF64ColumnarView,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    let status = fetcher_callback(
        user_data,
        feature_set_id,
        content_fingerprint,
        out_view,
        error_out,
    );
    set_error_message(error_out, "ignored on success");
    status
}

#[test]
fn buffer_fetcher_provider_loads_columnar_matrix_through_callback() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let mut state = FetcherTestState::new();
    let fetcher = DagMlDataBufferFetcherVTable {
        abi_version: DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION,
        user_data: (&mut state as *mut FetcherTestState).cast::<c_void>(),
        fetch_columnar: Some(fetcher_callback),
        destroy: Some(fetcher_destroy),
    };
    let feature_set = b"x";
    let fingerprint = b"deadbeef".to_vec();
    let requests = [DagMlDataBufferFetchRequest {
        feature_set_id: DagMlDataBytesView {
            ptr: feature_set.as_ptr(),
            len: feature_set.len(),
        },
        content_fingerprint: DagMlDataBytesView {
            ptr: fingerprint.as_ptr(),
            len: fingerprint.len(),
        },
    }];
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_buffer_fetcher(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            fetcher,
            requests.as_ptr(),
            requests.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    assert!(
        state.destroyed,
        "fetcher destroy must be invoked exactly once"
    );

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);

    let mut manifest_json = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut manifest_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));

    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn buffer_fetcher_provider_propagates_callback_failure_and_invokes_destroy() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let mut state = FetcherTestState::new();
    let fetcher = DagMlDataBufferFetcherVTable {
        abi_version: DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION,
        user_data: (&mut state as *mut FetcherTestState).cast::<c_void>(),
        fetch_columnar: Some(fetcher_failure),
        destroy: Some(fetcher_destroy),
    };
    let feature_set = b"x";
    let fingerprint = b"deadbeef".to_vec();
    let requests = [DagMlDataBufferFetchRequest {
        feature_set_id: DagMlDataBytesView {
            ptr: feature_set.as_ptr(),
            len: feature_set.len(),
        },
        content_fingerprint: DagMlDataBytesView {
            ptr: fingerprint.as_ptr(),
            len: fingerprint.len(),
        },
    }];
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_buffer_fetcher(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            fetcher,
            requests.as_ptr(),
            requests.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(vtable.user_data.is_null());
    assert!(state.destroyed, "destroy must run even when fetcher fails");
    let message = unsafe { string_value(error) };
    assert!(
        message.contains("fetcher deliberately refused"),
        "unexpected: {message}"
    );
}

#[test]
fn buffer_fetcher_provider_frees_error_string_on_success_path() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let mut state = FetcherTestState::new();
    let fetcher = DagMlDataBufferFetcherVTable {
        abi_version: DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION,
        user_data: (&mut state as *mut FetcherTestState).cast::<c_void>(),
        fetch_columnar: Some(fetcher_ok_with_error_string),
        destroy: Some(fetcher_destroy),
    };
    let feature_set = b"x";
    let fingerprint = b"deadbeef".to_vec();
    let requests = [DagMlDataBufferFetchRequest {
        feature_set_id: DagMlDataBytesView {
            ptr: feature_set.as_ptr(),
            len: feature_set.len(),
        },
        content_fingerprint: DagMlDataBytesView {
            ptr: fingerprint.as_ptr(),
            len: fingerprint.len(),
        },
    }];
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_buffer_fetcher(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            fetcher,
            requests.as_ptr(),
            requests.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    // The constructor must have consumed the spurious error string the
    // callback wrote despite returning Ok; the public `error_out`
    // remains untouched on the success path.

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
}

#[test]
fn buffer_fetcher_provider_rejects_wrong_abi_version() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let mut state = FetcherTestState::new();
    let fetcher = DagMlDataBufferFetcherVTable {
        abi_version: DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION + 1,
        user_data: (&mut state as *mut FetcherTestState).cast::<c_void>(),
        fetch_columnar: Some(fetcher_callback),
        destroy: Some(fetcher_destroy),
    };
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_new_with_buffer_fetcher(
            envelope.as_ptr(),
            envelope.len(),
            b"[]".as_ptr(),
            2,
            fetcher,
            std::ptr::null(),
            0,
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::InvalidArgument);
    assert!(state.destroyed, "destroy must run on abi version mismatch");
    let message = unsafe { string_value(error) };
    assert!(message.contains("abi_version"), "unexpected: {message}");
}

#[cfg(feature = "arrow-ipc")]
#[test]
fn arrow_ipc_provider_loads_buffer_store_from_disk() {
    use arrow_array::{Float64Array, RecordBatch, StringArray};
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::collections::HashMap;
    use std::sync::Arc;

    let mut metadata = HashMap::new();
    metadata.insert("dag_ml_data.feature_set_id".to_string(), "x".to_string());
    metadata.insert(
        "dag_ml_data.representation_id".to_string(),
        "tabular_numeric".to_string(),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("observation_id", DataType::Utf8, false),
            Field::new("f0", DataType::Float64, true),
            Field::new("f1", DataType::Float64, true),
        ],
        metadata,
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                "obs.S001.base",
                "obs.S001.rep1",
                "obs.S001.aug0",
                "obs.S002.base",
            ])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0])),
        ],
    )
    .unwrap();

    let path = std::env::temp_dir().join(format!(
        "dag_ml_data_arrow_ipc_provider_{}.arrow",
        std::process::id()
    ));
    {
        let mut file = std::fs::File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(&mut file, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = b"[]";
    let path_str = path.to_string_lossy().into_owned();
    let path_bytes = path_str.as_bytes();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_from_arrow_ipc(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            path_bytes.as_ptr(),
            path_bytes.len(),
            &mut vtable,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());

    let mut data_handle = 0;
    let status = unsafe {
        vtable.materialize.unwrap()(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let mut manifest_json = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut manifest_json,
            &mut error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));

    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn inmemory_provider_vtable_materializes_views_identity_targets_and_features() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let materialization_request = include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    );
    let target_tables = serde_json::to_vec(&serde_json::json!([
        {
            "target_id": "y",
            "values": [
                {"sample_id": "S001", "value": 42.0},
                {"sample_id": "S002", "value": 7.0}
            ]
        }
    ]))
    .unwrap();
    let feature_tables = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0", "f1"],
            "rows": [
                {"observation_id": "obs.S001.base", "values": [1.0, 10.0]},
                {"observation_id": "obs.S001.rep1", "values": [2.0, 20.0]},
                {"observation_id": "obs.S001.aug0", "values": [3.0, 30.0]},
                {"observation_id": "obs.S002.base", "values": [4.0, 40.0]}
            ]
        },
        {
            "feature_set_id": "x_bad_representation",
            "representation_id": "dense_signal",
            "feature_names": ["f0"],
            "rows": [
                {"observation_id": "obs.S001.base", "values": [1.0]},
                {"observation_id": "obs.S001.rep1", "values": [2.0]},
                {"observation_id": "obs.S001.aug0", "values": [3.0]},
                {"observation_id": "obs.S002.base", "values": [4.0]}
            ]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            target_tables.as_ptr(),
            target_tables.len(),
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(error.ptr.is_null());
    assert!(!vtable.user_data.is_null());

    let mut manifest_json = DagMlDataString::default();
    let mut manifest_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_buffer_manifest_json(
            &vtable,
            &mut manifest_json,
            &mut manifest_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(manifest_error.ptr.is_null());
    let manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(manifest_json) }).unwrap();
    assert_eq!(manifests.as_array().unwrap().len(), 2);
    assert_eq!(manifests[0]["schema_version"], serde_json::json!(1));
    assert_eq!(manifests[0]["feature_set_id"], serde_json::json!("x"));
    assert_eq!(manifests[0]["row_count"], serde_json::json!(4));
    assert_eq!(manifests[0]["feature_count"], serde_json::json!(2));
    assert_eq!(manifests[0]["estimated_value_bytes"], serde_json::json!(64));
    assert_eq!(
        manifests[0]["buffer_fingerprint"].as_str().unwrap().len(),
        64
    );

    let mut data_handle = 0;
    let materialize = vtable.materialize.unwrap();
    let status = unsafe {
        materialize(
            vtable.user_data,
            0,
            DagMlDataBytesView {
                ptr: materialization_request.as_ptr(),
                len: materialization_request.len(),
            },
            &mut data_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_eq!(data_handle, 1);
    let mut data_manifest_json = DagMlDataString::default();
    let mut data_manifest_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut data_manifest_json,
            &mut data_manifest_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert!(data_manifest_error.ptr.is_null());
    let data_manifests: serde_json::Value =
        serde_json::from_str(&unsafe { string_value(data_manifest_json) }).unwrap();
    assert_eq!(data_manifests.as_array().unwrap().len(), 1);
    assert_eq!(data_manifests[0]["feature_set_id"], serde_json::json!("x"));
    assert_eq!(data_manifests[0]["source_ids"], serde_json::json!(["nir"]));

    let view_json = serde_json::to_vec(
        &serde_json::json!({"sample_ids": ["S001"], "columns": ["f1"], "include_augmented": false}),
    )
    .unwrap();
    let mut view_handle = 0;
    let make_view = vtable.make_view.unwrap();
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_eq!(view_handle, 2);

    let mut identity_array = std::ptr::null_mut();
    let mut identity_schema = std::ptr::null_mut();
    let view_identity = vtable.view_identity.unwrap();
    let status = unsafe {
        view_identity(
            vtable.user_data,
            view_handle,
            &mut identity_array,
            &mut identity_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        assert_eq!((*identity_array).length, 2);
        let array_children = slice::from_raw_parts(
            (*identity_array).children,
            (*identity_array).n_children as usize,
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.base".to_string()),
                Some("obs.S001.rep1".to_string()),
            ]
        );
        dagmldata_arrow_array_free(identity_array);
        dagmldata_arrow_schema_free(identity_schema);
    }

    let mut target_array = std::ptr::null_mut();
    let mut target_schema = std::ptr::null_mut();
    let target_arrow = vtable.target_arrow.unwrap();
    let target_name = b"y";
    let status = unsafe {
        target_arrow(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: target_name.as_ptr(),
                len: target_name.len(),
            },
            &mut target_array,
            &mut target_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        assert_eq!((*target_array).length, 1);
        let array_children = slice::from_raw_parts(
            (*target_array).children,
            (*target_array).n_children as usize,
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![Some("S001".to_string())]
        );
        assert_eq!(f64_values(array_children[2]), vec![Some(42.0)]);
        dagmldata_arrow_array_free(target_array);
        dagmldata_arrow_schema_free(target_schema);
    }

    let mut feature_array = std::ptr::null_mut();
    let mut feature_schema = std::ptr::null_mut();
    let feature_arrow = vtable.feature_arrow.unwrap();
    let feature_set_name = b"x";
    let status = unsafe {
        feature_arrow(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: feature_set_name.as_ptr(),
                len: feature_set_name.len(),
            },
            &mut feature_array,
            &mut feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    unsafe {
        assert_eq!((*feature_array).length, 2);
        assert_eq!((*feature_array).n_children, 3);
        let array_children = slice::from_raw_parts(
            (*feature_array).children,
            (*feature_array).n_children as usize,
        );
        assert_eq!(
            utf8_values(array_children[0]),
            vec![
                Some("obs.S001.base".to_string()),
                Some("obs.S001.rep1".to_string()),
            ]
        );
        assert_eq!(f64_values(array_children[2]), vec![Some(10.0), Some(20.0)]);
        dagmldata_arrow_array_free(feature_array);
        dagmldata_arrow_schema_free(feature_schema);
    }
    let bad_feature_set_name = b"x_bad_representation";
    let mut bad_feature_array = std::ptr::null_mut();
    let mut bad_feature_schema = std::ptr::null_mut();
    let status = unsafe {
        feature_arrow(
            vtable.user_data,
            view_handle,
            DagMlDataBytesView {
                ptr: bad_feature_set_name.as_ptr(),
                len: bad_feature_set_name.len(),
            },
            &mut bad_feature_array,
            &mut bad_feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(bad_feature_array.is_null());
    assert!(bad_feature_schema.is_null());

    let bad_selector = serde_json::to_vec(&serde_json::json!({
        "feature_set_id": "x_bad_representation",
        "policy": {
            "emit_mask": true
        }
    }))
    .unwrap();
    let mut bad_tensor_json = DagMlDataString::default();
    let mut bad_tensor_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: bad_selector.as_ptr(),
                len: bad_selector.len(),
            },
            &mut bad_tensor_json,
            &mut bad_tensor_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(bad_tensor_json.ptr.is_null());
    unsafe {
        dagmldata_string_free(bad_tensor_error);
    }

    let mut bad_tensor = DagMlDataTensorF64::default();
    let mut bad_tensor_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
            &vtable,
            view_handle,
            DagMlDataBytesView {
                ptr: bad_selector.as_ptr(),
                len: bad_selector.len(),
            },
            &mut bad_tensor,
            &mut bad_tensor_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(bad_tensor.values.ptr.is_null());
    unsafe {
        dagmldata_string_free(bad_tensor_error);
    }

    unsafe {
        vtable.release.unwrap()(vtable.user_data, view_handle);
    }
    let mut released_array = std::ptr::null_mut();
    let mut released_schema = std::ptr::null_mut();
    let status = unsafe {
        view_identity(
            vtable.user_data,
            view_handle,
            &mut released_array,
            &mut released_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(released_array.is_null());
    assert!(released_schema.is_null());

    let mut child_view_handle = 0;
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut child_view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::Ok);
    assert_ne!(child_view_handle, 0);
    unsafe {
        vtable.release.unwrap()(vtable.user_data, data_handle);
    }
    let mut stale_manifest_json = DagMlDataString::default();
    let mut stale_manifest_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
            &vtable,
            data_handle,
            &mut stale_manifest_json,
            &mut stale_manifest_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(stale_manifest_json.ptr.is_null());
    unsafe {
        dagmldata_string_free(stale_manifest_error);
    }
    let mut child_array = std::ptr::null_mut();
    let mut child_schema = std::ptr::null_mut();
    let status = unsafe {
        view_identity(
            vtable.user_data,
            child_view_handle,
            &mut child_array,
            &mut child_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(child_array.is_null());
    assert!(child_schema.is_null());

    let mut stale_feature_array = std::ptr::null_mut();
    let mut stale_feature_schema = std::ptr::null_mut();
    let status = unsafe {
        feature_arrow(
            vtable.user_data,
            child_view_handle,
            DagMlDataBytesView {
                ptr: feature_set_name.as_ptr(),
                len: feature_set_name.len(),
            },
            &mut stale_feature_array,
            &mut stale_feature_schema,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(stale_feature_array.is_null());
    assert!(stale_feature_schema.is_null());

    let selector = serde_json::to_vec(&serde_json::json!({
        "feature_set_id": "x",
        "policy": {
            "emit_mask": true
        }
    }))
    .unwrap();
    let mut stale_tensor_json = DagMlDataString::default();
    let mut stale_tensor_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_json(
            &vtable,
            child_view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut stale_tensor_json,
            &mut stale_tensor_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(stale_tensor_json.ptr.is_null());
    unsafe {
        dagmldata_string_free(stale_tensor_error);
    }

    let mut stale_tensor = DagMlDataTensorF64::default();
    let mut stale_tensor_error = DagMlDataString::default();
    let status = unsafe {
        dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
            &vtable,
            child_view_handle,
            DagMlDataBytesView {
                ptr: selector.as_ptr(),
                len: selector.len(),
            },
            &mut stale_tensor,
            &mut stale_tensor_error,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(stale_tensor.values.ptr.is_null());
    unsafe {
        dagmldata_string_free(stale_tensor_error);
    }

    let mut orphan_view_handle = 0;
    let status = unsafe {
        make_view(
            vtable.user_data,
            data_handle,
            DagMlDataBytesView {
                ptr: view_json.as_ptr(),
                len: view_json.len(),
            },
            &mut orphan_view_handle,
        )
    };
    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert_eq!(orphan_view_handle, 0);

    unsafe {
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
    assert!(vtable.user_data.is_null());
}

#[test]
fn inmemory_provider_rejects_non_numeric_feature_buffers_on_creation() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let feature_tables = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0"],
            "rows": [
                {"observation_id": "obs.S001.base", "values": ["bad"]}
            ]
        }
    ]))
    .unwrap();
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_inmemory_provider_new_with_features_json(
            envelope.as_ptr(),
            envelope.len(),
            std::ptr::null(),
            0,
            feature_tables.as_ptr(),
            feature_tables.len(),
            &mut vtable,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(vtable.user_data.is_null());
    assert!(!error.ptr.is_null());
    unsafe {
        dagmldata_string_free(error);
    }
}

unsafe fn take_error_descriptor(error: DagMlDataString) -> serde_json::Value {
    assert!(!error.ptr.is_null());
    let descriptor = serde_json::from_str(CStr::from_ptr(error.ptr.cast()).to_str().unwrap())
        .expect("error descriptor json");
    dagmldata_string_free(error);
    descriptor
}

#[test]
fn inmemory_provider_refuses_missing_target_values_on_creation() {
    let envelope = include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    );
    let feature_matrices = serde_json::to_vec(&serde_json::json!([
        {
            "feature_set_id": "x",
            "representation_id": "tabular_numeric",
            "feature_names": ["f0"],
            "observation_ids": ["obs.S001.base", "obs.S002.base"],
            "values": [1.0, 2.0]
        }
    ]))
    .unwrap();
    // `null` is what `JSON.stringify(NaN)` produces; "NaN" is the string
    // spelling. Neither may be accepted as a target value.
    for missing in [serde_json::json!(null), serde_json::json!("NaN")] {
        let target_tables = serde_json::to_vec(&serde_json::json!([
            {
                "target_id": "y",
                "values": [
                    {"sample_id": "S001", "value": 42.0},
                    {"sample_id": "S002", "value": missing}
                ]
            }
        ]))
        .unwrap();
        let mut plain = empty_vtable();
        let mut plain_error = DagMlDataString::default();
        let plain_status = unsafe {
            dagmldata_inmemory_provider_new_json(
                envelope.as_ptr(),
                envelope.len(),
                target_tables.as_ptr(),
                target_tables.len(),
                &mut plain,
                &mut plain_error,
            )
        };
        let mut typed = empty_vtable();
        let mut typed_error = DagMlDataString::default();
        let typed_status = unsafe {
            dagmldata_inmemory_provider_new_with_f64_features_json(
                envelope.as_ptr(),
                envelope.len(),
                target_tables.as_ptr(),
                target_tables.len(),
                feature_matrices.as_ptr(),
                feature_matrices.len(),
                &mut typed,
                &mut typed_error,
            )
        };

        for (status, vtable, error) in [
            (plain_status, &plain, plain_error),
            (typed_status, &typed, typed_error),
        ] {
            assert_eq!(status, DagMlDataStatusCode::ValidationError);
            assert!(vtable.user_data.is_null());
            let descriptor = unsafe { take_error_descriptor(error) };
            assert_eq!(descriptor["code"], "data_contract_validation");
            assert!(descriptor["context"]["detail"]
                .as_str()
                .unwrap()
                .contains("sample `S002`"));
        }
    }
}

#[test]
fn coordinator_target_arrow_refuses_missing_target_value() {
    let envelope: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
    ))
    .unwrap();
    let materialization_request: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../examples/fixtures/oof_campaign/materialization_request_model_base_x.json"
    ))
    .unwrap();
    let request = serde_json::to_vec(&serde_json::json!({
        "envelope": envelope,
        "materialization_request": materialization_request,
        "view": {"sample_ids": ["S001"], "include_augmented": false},
        "target_table": {
            "target_id": "y",
            "values": [
                {"sample_id": "S001", "value": null},
                {"sample_id": "S002", "value": 7.0}
            ]
        }
    }))
    .unwrap();
    let mut array = std::ptr::null_mut();
    let mut schema = std::ptr::null_mut();
    let mut error = DagMlDataString::default();

    let status = unsafe {
        dagmldata_coordinator_target_arrow_json(
            request.as_ptr(),
            request.len(),
            &mut array,
            &mut schema,
            &mut error,
        )
    };

    assert_eq!(status, DagMlDataStatusCode::ValidationError);
    assert!(array.is_null() && schema.is_null());
    let descriptor = unsafe { take_error_descriptor(error) };
    assert_eq!(descriptor["code"], "data_contract_validation");
    let detail = descriptor["context"]["detail"].as_str().unwrap();
    assert!(detail.contains("a missing (null) value"), "{detail}");
    assert!(detail.contains("sample `S001`"), "{detail}");
}

unsafe fn utf8_values(array: *const ArrowArray) -> Vec<Option<String>> {
    assert!(!array.is_null());
    let buffers = slice::from_raw_parts((*array).buffers, (*array).n_buffers as usize);
    assert_eq!(buffers.len(), 3);
    let offsets = slice::from_raw_parts(
        buffers[1].cast::<i32>(),
        usize::try_from((*array).length).unwrap() + 1,
    );
    let values = slice::from_raw_parts(
        buffers[2].cast::<u8>(),
        usize::try_from(*offsets.last().unwrap()).unwrap(),
    );
    (0..usize::try_from((*array).length).unwrap())
        .map(|idx| {
            if !is_valid(buffers[0], idx) {
                return None;
            }
            let start = usize::try_from(offsets[idx]).unwrap();
            let end = usize::try_from(offsets[idx + 1]).unwrap();
            Some(String::from_utf8(values[start..end].to_vec()).unwrap())
        })
        .collect()
}

unsafe fn f64_values(array: *const ArrowArray) -> Vec<Option<f64>> {
    assert!(!array.is_null());
    let buffers = slice::from_raw_parts((*array).buffers, (*array).n_buffers as usize);
    assert_eq!(buffers.len(), 2);
    let values = slice::from_raw_parts(buffers[1].cast::<f64>(), (*array).length as usize);
    (0..usize::try_from((*array).length).unwrap())
        .map(|idx| is_valid(buffers[0], idx).then_some(values[idx]))
        .collect()
}

unsafe fn bool_values(array: *const ArrowArray) -> Vec<bool> {
    assert!(!array.is_null());
    let buffers = slice::from_raw_parts((*array).buffers, (*array).n_buffers as usize);
    assert_eq!(buffers.len(), 2);
    (0..usize::try_from((*array).length).unwrap())
        .map(|idx| is_valid(buffers[1], idx))
        .collect()
}

unsafe fn is_valid(bitmap: *const c_void, idx: usize) -> bool {
    if bitmap.is_null() {
        return true;
    }
    let byte = *bitmap.cast::<u8>().add(idx / 8);
    byte & (1 << (idx % 8)) != 0
}

fn bytes_view(bytes: &[u8]) -> DagMlDataBytesView {
    DagMlDataBytesView {
        ptr: bytes.as_ptr(),
        len: bytes.len(),
    }
}

unsafe fn string_value(value: DagMlDataString) -> String {
    let bytes = slice::from_raw_parts(value.ptr.cast::<u8>(), value.len);
    let out = String::from_utf8(bytes.to_vec()).unwrap();
    dagmldata_string_free(value);
    out
}

unsafe fn borrowed_string(value: &DagMlDataString) -> String {
    assert!(!value.ptr.is_null());
    let bytes = slice::from_raw_parts(value.ptr.cast::<u8>(), value.len);
    String::from_utf8(bytes.to_vec()).unwrap()
}

unsafe fn string_array_values(array: DagMlDataStringArray) -> Vec<String> {
    if array.ptr.is_null() {
        return Vec::new();
    }
    slice::from_raw_parts(array.ptr, array.len)
        .iter()
        .map(|value| borrowed_string(value))
        .collect()
}

unsafe fn usize_array_values(array: DagMlDataUSizeArray) -> Vec<usize> {
    if array.ptr.is_null() {
        return Vec::new();
    }
    slice::from_raw_parts(array.ptr, array.len).to_vec()
}

unsafe fn f64_array_values(array: DagMlDataF64Array) -> Vec<f64> {
    if array.ptr.is_null() {
        return Vec::new();
    }
    slice::from_raw_parts(array.ptr, array.len).to_vec()
}

unsafe fn f32_array_values(array: DagMlDataF32Array) -> Vec<f32> {
    if array.ptr.is_null() {
        return Vec::new();
    }
    slice::from_raw_parts(array.ptr, array.len).to_vec()
}

unsafe fn u8_array_values(array: DagMlDataU8Array) -> Vec<u8> {
    if array.ptr.is_null() {
        return Vec::new();
    }
    slice::from_raw_parts(array.ptr, array.len).to_vec()
}

/// Builds a single-source `DatasetSchema` (samples `s1..s3` on source
/// `src`) wrapping `native_representation` under the free `modality` string
/// and `type_id`. Used by the Phase A modality tests to express each
/// modality with nothing but generic contract vocabulary.
fn single_source_dataset_schema(
    modality: &str,
    type_id: &str,
    native_representation: dag_ml_data_core::RepresentationSpec,
) -> DatasetSchema {
    use std::collections::BTreeMap;

    use dag_ml_data_core::{SourceDescriptor, SourceGranularity, TypeId};

    DatasetSchema {
        dataset_id: format!("{modality}-dataset"),
        sample_ids: vec![
            SampleId::new("s1").unwrap(),
            SampleId::new("s2").unwrap(),
            SampleId::new("s3").unwrap(),
        ],
        sources: vec![SourceDescriptor {
            id: SourceId::new("src").unwrap(),
            name: format!("{modality} source"),
            type_id: TypeId::new(type_id).unwrap(),
            modality: modality.to_string(),
            native_representation,
            sample_key: "sample_id".to_string(),
            granularity: SourceGranularity::PerSample,
            schema: BTreeMap::new(),
            tags: BTreeMap::new(),
            shape_contract: None,
        }],
        targets: BTreeMap::new(),
        metadata: BTreeMap::new(),
        metadata_schema: None,
        groups: Vec::new(),
        folds: Vec::new(),
    }
}

/// Builds an envelope + materialization request from a real modality
/// `DatasetSchema`, with three unrepeated observations (`obs.s1..obs.s3`)
/// mapped to samples `s1..s3` on source `src`.
///
/// The envelope is built with `CoordinatorDataPlanEnvelope::from_parts`, so
/// the `schema_fingerprint` is the genuine digest of `schema` (which carries
/// the modality's `SourceDescriptor` + `AxisKind`), the `plan_fingerprint`
/// is computed from the plan, and the `relation_fingerprint` /
/// `coordinator_relations` are derived from the relation table — nothing is
/// guessed. The request's fingerprints are taken straight from the envelope,
/// so a different modality (hence a different schema digest) threads all the
/// way through the provider's materialize-time validation. The plan shape is
/// identical across modalities; only `schema`/`representation_id` differ.
fn single_modality_provider_fixture(
    schema: &DatasetSchema,
    representation_id: &RepresentationId,
) -> (Vec<u8>, Vec<u8>) {
    use std::collections::BTreeMap;

    use dag_ml_data_core::{
        CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope, DataPlan, DataPlanStep,
        DataPlanStepKind, FitScope, SampleRelation, SampleRelationTable,
    };

    let source = SourceId::new("src").unwrap();
    let plan = DataPlan {
        id: format!("modality-{representation_id}"),
        steps: vec![DataPlanStep {
            kind: DataPlanStepKind::Materialize,
            source_id: Some(source.clone()),
            adapter_id: None,
            input_representation: None,
            output_representation: Some(representation_id.clone()),
            fit_scope: FitScope::Stateless,
            requires_user_choice: false,
            metadata: BTreeMap::new(),
        }],
        output_representation: representation_id.clone(),
        issues: Vec::new(),
    };
    let relation = |observation: &str, sample: &str| SampleRelation {
        observation_id: ObservationId::new(observation).unwrap(),
        sample_id: SampleId::new(sample).unwrap(),
        source_id: Some(source.clone()),
        target_id: None,
        group_id: None,
        origin_id: None,
        repetition_id: None,
        augmented: false,
        excluded: false,
        metadata: BTreeMap::new(),
        tags: Vec::new(),
        augmentation: None,
    };
    let relations = SampleRelationTable {
        rows: vec![
            relation("obs.s1", "s1"),
            relation("obs.s2", "s2"),
            relation("obs.s3", "s3"),
        ],
    };
    let envelope = CoordinatorDataPlanEnvelope::from_parts(schema, plan, Some(&relations)).unwrap();
    let request = CoordinatorDataMaterializationRequest {
        predict_cohort: None,
        run_id: "run:test".to_string(),
        node_id: "node:model".to_string(),
        input_name: "X".to_string(),
        phase: "fit".to_string(),
        variant_id: None,
        fold_id: None,
        request_id: "req:test".to_string(),
        schema_fingerprint: envelope.schema_fingerprint.clone(),
        plan_fingerprint: envelope.plan_fingerprint.clone(),
        relation_fingerprint: envelope.relation_fingerprint.clone(),
        output_representation: envelope.plan.output_representation.clone(),
        source_ids: Vec::new(),
        require_relations: false,
    };
    request.validate().unwrap();
    (
        serde_json::to_vec(&envelope).unwrap(),
        serde_json::to_vec(&request).unwrap(),
    )
}

fn multisource_provider_fixture() -> (Vec<u8>, Vec<u8>) {
    use std::collections::BTreeMap;

    use dag_ml_data_core::{
        data_plan_fingerprint, CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope,
        CoordinatorRelation, CoordinatorRelationSet, DataPlan, DataPlanStep, DataPlanStepKind,
        FitScope,
    };

    let tabular = RepresentationId::new("tabular_numeric").unwrap();
    let plan = DataPlan {
        id: "nir-chem-tabular".to_string(),
        steps: vec![
            DataPlanStep {
                kind: DataPlanStepKind::Materialize,
                source_id: Some(SourceId::new("nir").unwrap()),
                adapter_id: None,
                input_representation: None,
                output_representation: Some(tabular.clone()),
                fit_scope: FitScope::Stateless,
                requires_user_choice: false,
                metadata: BTreeMap::new(),
            },
            DataPlanStep {
                kind: DataPlanStepKind::Materialize,
                source_id: Some(SourceId::new("chem").unwrap()),
                adapter_id: None,
                input_representation: None,
                output_representation: Some(tabular.clone()),
                fit_scope: FitScope::Stateless,
                requires_user_choice: false,
                metadata: BTreeMap::new(),
            },
            DataPlanStep {
                kind: DataPlanStepKind::Align,
                source_id: None,
                adapter_id: None,
                input_representation: Some(tabular.clone()),
                output_representation: Some(tabular.clone()),
                fit_scope: FitScope::Stateless,
                requires_user_choice: false,
                metadata: BTreeMap::new(),
            },
            DataPlanStep {
                kind: DataPlanStepKind::Join,
                source_id: None,
                adapter_id: None,
                input_representation: Some(tabular.clone()),
                output_representation: Some(tabular.clone()),
                fit_scope: FitScope::Stateless,
                requires_user_choice: false,
                metadata: BTreeMap::new(),
            },
        ],
        output_representation: tabular.clone(),
        issues: Vec::new(),
    };
    let plan_fingerprint = data_plan_fingerprint(&plan).unwrap();
    let schema_fingerprint = "a".repeat(64);
    let envelope = CoordinatorDataPlanEnvelope {
        predict_cohort: None,
        schema_version: dag_ml_data_core::COORDINATOR_DATA_PLAN_ENVELOPE_SCHEMA_VERSION,
        schema_fingerprint: schema_fingerprint.clone(),
        plan_fingerprint: plan_fingerprint.clone(),
        relation_fingerprint: None,
        data_content_fingerprint: None,
        target_content_fingerprint: None,
        plan,
        coordinator_relations: Some(
            CoordinatorRelationSet {
                records: vec![
                    CoordinatorRelation {
                        unit_level: dag_ml_data_core::CoordinatorEntityUnitLevel::Observation,
                        unit_id: None,
                        rep_id: None,
                        derived_unit_id: None,
                        component_observation_ids: Vec::new(),
                        sample_influence_weight: None,
                        quality_flag: None,
                        observation_id: ObservationId::new("obs.S001.r1").unwrap(),
                        sample_id: SampleId::new("S001").unwrap(),
                        target_id: None,
                        group_id: None,
                        origin_sample_id: None,
                        source_id: Some(SourceId::new("nir").unwrap()),
                        is_augmented: false,
                        excluded: false,
                        metadata: BTreeMap::new(),
                        tags: Vec::new(),
                    },
                    CoordinatorRelation {
                        unit_level: dag_ml_data_core::CoordinatorEntityUnitLevel::Observation,
                        unit_id: None,
                        rep_id: None,
                        derived_unit_id: None,
                        component_observation_ids: Vec::new(),
                        sample_influence_weight: None,
                        quality_flag: None,
                        observation_id: ObservationId::new("obs.S001.r2").unwrap(),
                        sample_id: SampleId::new("S001").unwrap(),
                        target_id: None,
                        group_id: None,
                        origin_sample_id: None,
                        source_id: Some(SourceId::new("nir").unwrap()),
                        is_augmented: false,
                        excluded: false,
                        metadata: BTreeMap::new(),
                        tags: Vec::new(),
                    },
                    CoordinatorRelation {
                        unit_level: dag_ml_data_core::CoordinatorEntityUnitLevel::Observation,
                        unit_id: None,
                        rep_id: None,
                        derived_unit_id: None,
                        component_observation_ids: Vec::new(),
                        sample_influence_weight: None,
                        quality_flag: None,
                        observation_id: ObservationId::new("obs.S002.r1").unwrap(),
                        sample_id: SampleId::new("S002").unwrap(),
                        target_id: None,
                        group_id: None,
                        origin_sample_id: None,
                        source_id: Some(SourceId::new("nir").unwrap()),
                        is_augmented: false,
                        excluded: false,
                        metadata: BTreeMap::new(),
                        tags: Vec::new(),
                    },
                    CoordinatorRelation {
                        unit_level: dag_ml_data_core::CoordinatorEntityUnitLevel::Observation,
                        unit_id: None,
                        rep_id: None,
                        derived_unit_id: None,
                        component_observation_ids: Vec::new(),
                        sample_influence_weight: None,
                        quality_flag: None,
                        observation_id: ObservationId::new("chem.S001").unwrap(),
                        sample_id: SampleId::new("S001").unwrap(),
                        target_id: None,
                        group_id: None,
                        origin_sample_id: None,
                        source_id: Some(SourceId::new("chem").unwrap()),
                        is_augmented: false,
                        excluded: false,
                        metadata: BTreeMap::new(),
                        tags: Vec::new(),
                    },
                    CoordinatorRelation {
                        unit_level: dag_ml_data_core::CoordinatorEntityUnitLevel::Observation,
                        unit_id: None,
                        rep_id: None,
                        derived_unit_id: None,
                        component_observation_ids: Vec::new(),
                        sample_influence_weight: None,
                        quality_flag: None,
                        observation_id: ObservationId::new("chem.S002").unwrap(),
                        sample_id: SampleId::new("S002").unwrap(),
                        target_id: None,
                        group_id: None,
                        origin_sample_id: None,
                        source_id: Some(SourceId::new("chem").unwrap()),
                        is_augmented: false,
                        excluded: false,
                        metadata: BTreeMap::new(),
                        tags: Vec::new(),
                    },
                ],
            }
            .into(),
        ),
        metadata: BTreeMap::new(),
    };
    envelope.validate().unwrap();
    let request = CoordinatorDataMaterializationRequest {
        predict_cohort: None,
        run_id: "run:test".to_string(),
        node_id: "node:model".to_string(),
        input_name: "X".to_string(),
        phase: "fit".to_string(),
        variant_id: None,
        fold_id: None,
        request_id: "req:test".to_string(),
        schema_fingerprint,
        plan_fingerprint,
        relation_fingerprint: None,
        output_representation: tabular,
        source_ids: Vec::new(),
        require_relations: false,
    };
    request.validate().unwrap();
    (
        serde_json::to_vec(&envelope).unwrap(),
        serde_json::to_vec(&request).unwrap(),
    )
}
