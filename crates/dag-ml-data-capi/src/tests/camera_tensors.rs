use dag_ml_data_core::BuiltinDataModel;

use super::*;

#[test]
fn camera_integer_tensors_preserve_little_endian_values_and_view_lifecycle() {
    type CameraCase = (
        DagMlDataTensorDType,
        &'static str,
        &'static str,
        &'static [u8],
        &'static [u8],
    );
    let cases: [CameraCase; 3] = [
        (
            DagMlDataTensorDType::U16,
            "uint16",
            "u16",
            &0x1234_u16.to_le_bytes(),
            &u16::MAX.to_le_bytes(),
        ),
        (
            DagMlDataTensorDType::I16,
            "int16",
            "i16",
            &i16::MIN.to_le_bytes(),
            &i16::MAX.to_le_bytes(),
        ),
        (
            DagMlDataTensorDType::U32,
            "uint32",
            "u32",
            &0x89ab_cdef_u32.to_le_bytes(),
            &u32::MAX.to_le_bytes(),
        ),
    ];
    let model = BuiltinDataModel::HyperspectralCube;
    let shape = [3usize, 1, 1, 1];
    let ids = [
        bytes_view(b"obs.s1"),
        bytes_view(b"obs.s2"),
        bytes_view(b"obs.s3"),
    ];
    let row_presence = [0, 1, 1];
    for (dtype, schema_dtype, manifest_dtype, first, third) in cases {
        let mut representation = model.representation();
        representation.dtype = Some(schema_dtype.to_string());
        for (axis, extent) in representation.axes.iter_mut().zip(shape) {
            axis.size = Some(extent);
        }
        let representation_id = representation.id.clone();
        let type_id = representation.type_id.clone();
        let container = representation.container.clone();
        let schema =
            single_source_dataset_schema(model.modality(), type_id.as_str(), representation);
        let (envelope, request) = single_modality_provider_fixture(&schema, &representation_id);

        let width = first.len();
        let row_stride = width + 1;
        let strides = [
            row_stride as isize,
            width as isize,
            width as isize,
            width as isize,
        ];
        let mut payload = vec![0x42; 2 * row_stride + width];
        payload[..width].copy_from_slice(first);
        payload[row_stride..row_stride + width].fill(0);
        payload[2 * row_stride..].copy_from_slice(third);
        let mut input = DagMlDataBorrowedTensorView {
            abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
            tensor_id: bytes_view(b"camera"),
            representation_id: bytes_view(representation_id.as_str().as_bytes()),
            container: bytes_view(container.as_bytes()),
            dtype: dtype as u32,
            data: payload.as_ptr(),
            data_len: payload.len() - 1,
            shape: shape.as_ptr(),
            strides_bytes: strides.as_ptr(),
            rank: shape.len(),
            observation_ids: ids.as_ptr(),
            sample_ids: std::ptr::null(),
            ids_len: ids.len(),
            row_presence_mask: row_presence.as_ptr(),
            row_presence_len: row_presence.len(),
        };
        let mut table = empty_vtable();
        let mut error = DagMlDataString::default();
        let construct = |input: &DagMlDataBorrowedTensorView,
                         table: &mut DagMlDataVTable,
                         error: &mut DagMlDataString| unsafe {
            dagmldata_inmemory_provider_new_with_tensor_views(
                envelope.as_ptr(),
                envelope.len(),
                b"[]".as_ptr(),
                2,
                input,
                1,
                table,
                error,
            )
        };
        assert_eq!(
            construct(&input, &mut table, &mut error),
            DagMlDataStatusCode::ValidationError
        );
        assert!(table.user_data.is_null());
        unsafe { dagmldata_string_free(error) };
        input.data_len = payload.len();
        assert_eq!(
            construct(&input, &mut table, &mut error),
            DagMlDataStatusCode::Ok
        );
        drop(payload);

        let mut manifest = DagMlDataString::default();
        let mut data = 0;
        let mut view = 0;
        let mut tensor = DagMlDataOwnedTensor::default();
        let selector = bytes_view(br#"{"tensor_id":"camera"}"#);
        unsafe {
            assert_eq!(
                dagmldata_inmemory_provider_nd_tensor_manifest_json(
                    &table,
                    &mut manifest,
                    &mut error
                ),
                DagMlDataStatusCode::Ok
            );
            let manifest_value: serde_json::Value =
                serde_json::from_slice(slice::from_raw_parts(manifest.ptr.cast(), manifest.len))
                    .unwrap();
            dagmldata_string_free(manifest);
            assert_eq!(manifest_value[0]["dtype"], manifest_dtype);
            assert_eq!(manifest_value[0]["element_bytes"], width);
            assert_eq!(manifest_value[0]["data_bytes"], 3 * width);

            assert_eq!(
                table.materialize.unwrap()(table.user_data, 0, bytes_view(&request), &mut data),
                DagMlDataStatusCode::Ok
            );
            let samples = bytes_view(br#"{"sample_ids":["s3","s1"]}"#);
            assert_eq!(
                table.make_view.unwrap()(table.user_data, data, samples, &mut view),
                DagMlDataStatusCode::Ok
            );
            assert_eq!(
                dagmldata_inmemory_provider_nd_tensor_export_json(
                    &table,
                    view,
                    selector,
                    &mut tensor,
                    &mut error
                ),
                DagMlDataStatusCode::Ok
            );
            assert_eq!(tensor.abi_version, DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION);
            assert_eq!(tensor.dtype, dtype);
            assert_eq!(usize_array_values(tensor.shape), [2, 1, 1, 1]);
            assert_eq!(string_array_values(tensor.sample_ids), ["s3", "s1"]);
            assert_eq!(
                string_array_values(tensor.observation_ids),
                ["obs.s3", "obs.s1"]
            );
            assert_eq!(u8_array_values(tensor.row_presence_mask), [1, 0]);

            table.release.unwrap()(table.user_data, data);
            assert_eq!(u8_array_values(tensor.data), [third, first].concat());
            dagmldata_nd_tensor_free(tensor);

            let mut failed_export = DagMlDataOwnedTensor::default();
            assert_eq!(
                dagmldata_inmemory_provider_nd_tensor_export_json(
                    &table,
                    view,
                    selector,
                    &mut failed_export,
                    &mut error
                ),
                DagMlDataStatusCode::ValidationError
            );
            assert_eq!(dagmldata_last_error_code(), 0x0001_0001);
            assert!(failed_export.data.ptr.is_null());
            dagmldata_string_free(error);
            dagmldata_inmemory_provider_destroy(&mut table);
        }
    }
}
