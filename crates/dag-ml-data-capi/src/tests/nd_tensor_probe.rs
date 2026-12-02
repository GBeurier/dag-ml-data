use std::time::{Duration, Instant};

use dag_ml_data_core::BuiltinDataModel;

use super::*;

#[test]
#[ignore = "release performance probe"]
fn provider_nd_tensor_rgb_lifecycle() {
    measure_provider_tensor(
        BuiltinDataModel::RgbImage,
        [3, 1080, 1920, 3],
        DagMlDataTensorDType::U8,
        &[1, 2, 3],
        None,
    );
}

#[test]
#[ignore = "release performance probe"]
fn provider_nd_tensor_row_masked_cube_lifecycle() {
    measure_provider_tensor(
        BuiltinDataModel::HyperspectralCube,
        [3, 192, 320, 128],
        DagMlDataTensorDType::F32,
        &3.0f32.to_le_bytes(),
        Some(&[1, 0, 1]),
    );
}

fn measure_provider_tensor(
    model: BuiltinDataModel,
    shape: [usize; 4],
    dtype: DagMlDataTensorDType,
    third_row_sentinel: &[u8],
    row_mask: Option<&[u8]>,
) {
    let mut repr = model.representation();
    for (axis, size) in repr.axes.iter_mut().zip(shape) {
        axis.size = Some(size);
    }
    let repr_id = repr.id.clone();
    let container = repr.container.clone();
    let type_id = repr.type_id.clone();
    let schema = single_source_dataset_schema(model.modality(), type_id.as_str(), repr);
    let (envelope, request) = single_modality_provider_fixture(&schema, &repr_id);
    let ids = [
        bytes_view(b"obs.s1"),
        bytes_view(b"obs.s2"),
        bytes_view(b"obs.s3"),
    ];
    let element_bytes = match dtype {
        DagMlDataTensorDType::F32 => 4,
        DagMlDataTensorDType::U8 => 1,
        _ => unreachable!("the probe uses contiguous f32 cubes and uint8 images"),
    };
    let row_bytes = shape[1..].iter().product::<usize>() * element_bytes;
    let borrowed_bytes = shape[0] * row_bytes;
    let mut payload = vec![7; borrowed_bytes];
    payload[..element_bytes].fill(0);
    payload[2 * row_bytes..2 * row_bytes + third_row_sentinel.len()]
        .copy_from_slice(third_row_sentinel);
    let input = DagMlDataBorrowedTensorView {
        abi_version: DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
        tensor_id: bytes_view(b"measurement"),
        representation_id: bytes_view(repr_id.as_str().as_bytes()),
        container: bytes_view(container.as_bytes()),
        dtype: dtype as u32,
        data: payload.as_ptr(),
        data_len: payload.len(),
        shape: shape.as_ptr(),
        strides_bytes: std::ptr::null(),
        rank: shape.len(),
        observation_ids: ids.as_ptr(),
        sample_ids: std::ptr::null(),
        ids_len: ids.len(),
        row_presence_mask: row_mask.map_or(std::ptr::null(), |mask| mask.as_ptr()),
        row_presence_len: row_mask.map_or(0, <[u8]>::len),
    };
    let mut vtable = empty_vtable();
    let mut error = DagMlDataString::default();
    let started = Instant::now();
    unsafe {
        assert_eq!(
            dagmldata_inmemory_provider_new_with_tensor_views(
                envelope.as_ptr(),
                envelope.len(),
                b"[]".as_ptr(),
                b"[]".len(),
                &input,
                1,
                &mut vtable,
                &mut error,
            ),
            DagMlDataStatusCode::Ok
        );
    }
    let construct_elapsed = started.elapsed();
    assert!(error.ptr.is_null());
    // Export has to read the provider's copy, after the caller has freed input.
    drop(payload);

    let selector = bytes_view(br#"{"tensor_id":"measurement"}"#);
    let view = bytes_view(br#"{"sample_ids":["s3","s2","s1"]}"#);
    const MATERIALIZATIONS: u32 = 3;
    const VIEWS_PER_HANDLE: u32 = 4;
    let mut bind_elapsed = Duration::ZERO;
    let mut read_elapsed = Duration::ZERO;
    let mut bytes_exported = 0;
    unsafe {
        for _ in 0..MATERIALIZATIONS {
            let mut handle = 0;
            let started = Instant::now();
            assert_eq!(
                vtable.materialize.unwrap()(vtable.user_data, 0, bytes_view(&request), &mut handle),
                DagMlDataStatusCode::Ok
            );
            bind_elapsed += started.elapsed();
            for _ in 0..VIEWS_PER_HANDLE {
                let mut view_handle = 0;
                let mut tensor = DagMlDataOwnedTensor::default();
                let started = Instant::now();
                assert_eq!(
                    vtable.make_view.unwrap()(vtable.user_data, handle, view, &mut view_handle),
                    DagMlDataStatusCode::Ok
                );
                assert_eq!(
                    dagmldata_inmemory_provider_nd_tensor_export_json(
                        &vtable,
                        view_handle,
                        selector,
                        &mut tensor,
                        &mut error,
                    ),
                    DagMlDataStatusCode::Ok
                );
                read_elapsed += started.elapsed();
                assert!(error.ptr.is_null());
                assert_eq!(tensor.dtype, dtype);
                assert_eq!(
                    slice::from_raw_parts(tensor.shape.ptr, tensor.shape.len),
                    shape
                );
                assert_eq!(string_array_values(tensor.sample_ids), ["s3", "s2", "s1"]);
                let data = slice::from_raw_parts(tensor.data.ptr, tensor.data.len);
                assert_eq!(data.len(), borrowed_bytes);
                assert_eq!(&data[..third_row_sentinel.len()], third_row_sentinel);
                assert_eq!(
                    &data[2 * row_bytes..2 * row_bytes + element_bytes],
                    &[0; 4][..element_bytes]
                );
                if row_mask.is_some() {
                    assert_eq!(u8_array_values(tensor.row_presence_mask), [1, 0, 1]);
                } else {
                    assert!(tensor.row_presence_mask.ptr.is_null());
                }
                bytes_exported += data.len();
                dagmldata_nd_tensor_free(tensor);
                vtable.release.unwrap()(vtable.user_data, view_handle);
            }
            vtable.release.unwrap()(vtable.user_data, handle);
        }
        dagmldata_inmemory_provider_destroy(&mut vtable);
    }
    println!(
        "{repr_id} {shape:?} borrowed payload copied={borrowed_bytes} bytes in {construct_elapsed:?}, +         {MATERIALIZATIONS} materialize/bind calls in {bind_elapsed:?}, +         {bytes_exported} payload bytes exported across {} views in {read_elapsed:?}",
        MATERIALIZATIONS * VIEWS_PER_HANDLE
    );
}
