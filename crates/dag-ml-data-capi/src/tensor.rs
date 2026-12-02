//! Borrowed and owned tensor transport, layout, conversion, and allocation.

use std::slice;

use dag_ml_data_core::{
    collate_feature_block, CollationPolicy, CoordinatorFeatureBlock, NdTensorBlock, NdTensorDType,
    NdTensorInput, NdTensorStore, NumericTensorBlock, ObservationId, RepresentationId,
};
use serde::Deserialize;

use super::{
    bytes_view_array_to_strings, bytes_view_to_string, clear_string, dagmldata_string_free,
    owned_string, set_display_error, set_error_message, set_string, DagMlDataBytesView,
    DagMlDataStatusCode, DagMlDataString,
};

/// Owned array of `DagMlDataString` values returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataStringArray {
    pub ptr: *mut DagMlDataString,
    pub len: usize,
}

impl Default for DagMlDataStringArray {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Owned array of `usize` values returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataUSizeArray {
    pub ptr: *mut usize,
    pub len: usize,
}

impl Default for DagMlDataUSizeArray {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Owned array of `f64` values returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataF64Array {
    pub ptr: *mut f64,
    pub len: usize,
}

impl Default for DagMlDataF64Array {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Owned array of `f32` values returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataF32Array {
    pub ptr: *mut f32,
    pub len: usize,
}

impl Default for DagMlDataF32Array {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Owned array of `u8` values (for example presence or validity masks).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataU8Array {
    pub ptr: *mut u8,
    pub len: usize,
}

impl Default for DagMlDataU8Array {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// ABI version of the `DagMlDataTensorF64` transport struct.
pub const DAG_ML_DATA_TENSOR_F64_ABI_VERSION: u32 = 1;

/// Owned f64 N-dimensional tensor transport returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataTensorF64 {
    pub abi_version: u32,
    pub block_id: DagMlDataString,
    pub representation_id: DagMlDataString,
    pub batch_container: DagMlDataString,
    pub observation_ids: DagMlDataStringArray,
    pub sample_ids: DagMlDataStringArray,
    pub shape: DagMlDataUSizeArray,
    pub values: DagMlDataF64Array,
    pub presence_mask: DagMlDataU8Array,
    pub validity_mask: DagMlDataU8Array,
    pub feature_names: DagMlDataStringArray,
}

impl Default for DagMlDataTensorF64 {
    fn default() -> Self {
        Self {
            abi_version: DAG_ML_DATA_TENSOR_F64_ABI_VERSION,
            block_id: DagMlDataString::default(),
            representation_id: DagMlDataString::default(),
            batch_container: DagMlDataString::default(),
            observation_ids: DagMlDataStringArray::default(),
            sample_ids: DagMlDataStringArray::default(),
            shape: DagMlDataUSizeArray::default(),
            values: DagMlDataF64Array::default(),
            presence_mask: DagMlDataU8Array::default(),
            validity_mask: DagMlDataU8Array::default(),
            feature_names: DagMlDataStringArray::default(),
        }
    }
}

/// ABI version of the `DagMlDataTensorF32` transport struct.
pub const DAG_ML_DATA_TENSOR_F32_ABI_VERSION: u32 = 1;

/// Owned f32 N-dimensional tensor transport returned across the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataTensorF32 {
    pub abi_version: u32,
    pub block_id: DagMlDataString,
    pub representation_id: DagMlDataString,
    pub batch_container: DagMlDataString,
    pub observation_ids: DagMlDataStringArray,
    pub sample_ids: DagMlDataStringArray,
    pub shape: DagMlDataUSizeArray,
    pub values: DagMlDataF32Array,
    pub presence_mask: DagMlDataU8Array,
    pub validity_mask: DagMlDataU8Array,
    pub feature_names: DagMlDataStringArray,
}

impl Default for DagMlDataTensorF32 {
    fn default() -> Self {
        Self {
            abi_version: DAG_ML_DATA_TENSOR_F32_ABI_VERSION,
            block_id: DagMlDataString::default(),
            representation_id: DagMlDataString::default(),
            batch_container: DagMlDataString::default(),
            observation_ids: DagMlDataStringArray::default(),
            sample_ids: DagMlDataStringArray::default(),
            shape: DagMlDataUSizeArray::default(),
            values: DagMlDataF32Array::default(),
            presence_mask: DagMlDataU8Array::default(),
            validity_mask: DagMlDataU8Array::default(),
            feature_names: DagMlDataStringArray::default(),
        }
    }
}

pub const DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION: u32 = 1;
pub const DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION: u32 = 1;

/// Element dtype of an N-D tensor; discriminants are stable ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DagMlDataTensorDType {
    F64 = 0,
    F32 = 1,
    U8 = 2,
    I32 = 3,
    Bool = 4,
    U16 = 5,
    I16 = 6,
    U32 = 7,
}

impl DagMlDataTensorDType {
    /// Maps a raw inbound dtype code (carried as `u32` on the borrowed view so an
    /// invalid value is a clean error, never an out-of-range enum discriminant /
    /// UB).
    fn from_code(value: u32) -> dag_ml_data_core::Result<NdTensorDType> {
        Ok(match value {
            0 => NdTensorDType::F64,
            1 => NdTensorDType::F32,
            2 => NdTensorDType::U8,
            3 => NdTensorDType::I32,
            4 => NdTensorDType::Bool,
            5 => NdTensorDType::U16,
            6 => NdTensorDType::I16,
            7 => NdTensorDType::U32,
            other => {
                return Err(dag_ml_data_core::DataError::Validation(format!(
                    "unknown tensor dtype code {other}"
                )))
            }
        })
    }

    fn from_core(dtype: NdTensorDType) -> Self {
        match dtype {
            NdTensorDType::F64 => Self::F64,
            NdTensorDType::F32 => Self::F32,
            NdTensorDType::U8 => Self::U8,
            NdTensorDType::I32 => Self::I32,
            NdTensorDType::Bool => Self::Bool,
            NdTensorDType::U16 => Self::U16,
            NdTensorDType::I16 => Self::I16,
            NdTensorDType::U32 => Self::U32,
        }
    }
}

/// Borrowed (host-owned) N-D tensor view. Axis 0 is the sample/observation axis;
/// `shape[0] == ids_len`. `dtype` is a raw `DagMlDataTensorDType` code (u32) so
/// an invalid value is rejected rather than producing UB. `strides_bytes` may be
/// null (contiguous row-major) or positive byte strides; the constructor copies
/// into canonical row-major bytes and discards strides. All pointers are
/// borrowed for the duration of the constructor call only.
#[repr(C)]
pub struct DagMlDataBorrowedTensorView {
    pub abi_version: u32,
    pub tensor_id: DagMlDataBytesView,
    pub representation_id: DagMlDataBytesView,
    pub container: DagMlDataBytesView,
    pub dtype: u32,
    pub data: *const u8,
    pub data_len: usize,
    pub shape: *const usize,
    pub strides_bytes: *const isize,
    pub rank: usize,
    pub observation_ids: *const DagMlDataBytesView,
    pub sample_ids: *const DagMlDataBytesView,
    pub ids_len: usize,
    pub row_presence_mask: *const u8,
    pub row_presence_len: usize,
}

/// Rust-owned, contiguous row-major N-D tensor returned by the ND export. Free
/// with `dagmldata_nd_tensor_free`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataOwnedTensor {
    pub abi_version: u32,
    pub tensor_id: DagMlDataString,
    pub representation_id: DagMlDataString,
    pub container: DagMlDataString,
    pub dtype: DagMlDataTensorDType,
    pub observation_ids: DagMlDataStringArray,
    pub sample_ids: DagMlDataStringArray,
    pub shape: DagMlDataUSizeArray,
    pub data: DagMlDataU8Array,
    pub row_presence_mask: DagMlDataU8Array,
}

impl Default for DagMlDataOwnedTensor {
    fn default() -> Self {
        Self {
            abi_version: DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION,
            tensor_id: DagMlDataString::default(),
            representation_id: DagMlDataString::default(),
            container: DagMlDataString::default(),
            dtype: DagMlDataTensorDType::F64,
            observation_ids: DagMlDataStringArray::default(),
            sample_ids: DagMlDataStringArray::default(),
            shape: DagMlDataUSizeArray::default(),
            data: DagMlDataU8Array::default(),
            row_presence_mask: DagMlDataU8Array::default(),
        }
    }
}

/// Releases a tensor allocated by DAG-ML-DATA.
///
/// # Safety
///
/// Every pointer inside `tensor` must either be null or come from a
/// DAG-ML-DATA C ABI function returning `DagMlDataTensorF64`. Passing nested
/// pointers from any other allocator, or freeing the same tensor twice, is
/// undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_tensor_f64_free(tensor: DagMlDataTensorF64) {
    dagmldata_string_free(tensor.block_id);
    dagmldata_string_free(tensor.representation_id);
    dagmldata_string_free(tensor.batch_container);
    free_string_array(tensor.observation_ids);
    free_string_array(tensor.sample_ids);
    free_usize_array(tensor.shape);
    free_f64_array(tensor.values);
    free_u8_array(tensor.presence_mask);
    free_u8_array(tensor.validity_mask);
    free_string_array(tensor.feature_names);
}

/// Releases an f32 tensor allocated by DAG-ML-DATA.
///
/// # Safety
///
/// Every pointer inside `tensor` must either be null or come from a
/// DAG-ML-DATA C ABI function returning `DagMlDataTensorF32`. Passing nested
/// pointers from any other allocator, or freeing the same tensor twice, is
/// undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_tensor_f32_free(tensor: DagMlDataTensorF32) {
    dagmldata_string_free(tensor.block_id);
    dagmldata_string_free(tensor.representation_id);
    dagmldata_string_free(tensor.batch_container);
    free_string_array(tensor.observation_ids);
    free_string_array(tensor.sample_ids);
    free_usize_array(tensor.shape);
    free_f32_array(tensor.values);
    free_u8_array(tensor.presence_mask);
    free_u8_array(tensor.validity_mask);
    free_string_array(tensor.feature_names);
}

/// Builds a JSON row-major tensor from a coordinator feature block.
///
/// The request JSON shape is `{ feature_block, policy? }`. The output JSON is a
/// `NumericTensorBlock`: it preserves observation/sample identity and emits
/// deterministic shape, values, optional presence mask and optional validity
/// mask.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_json` and `error_out` may be null. Any
/// returned string must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_feature_collation_json(
    json_ptr: *const u8,
    json_len: usize,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorFeatureCollationJsonRequest>(json) {
        Ok(request) => {
            match collate_feature_block(&request.feature_block, &request.policy)
                .and_then(|tensor| serde_json::to_string(&tensor).map_err(Into::into))
            {
                Ok(tensor_json) => {
                    set_string(out_json, tensor_json);
                    DagMlDataStatusCode::Ok
                }
                Err(error) => {
                    set_display_error(error_out, error);
                    DagMlDataStatusCode::ValidationError
                }
            }
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Builds an owned row-major f64 tensor from a coordinator feature block.
///
/// The request JSON shape is `{ feature_block, policy? }`. The returned tensor
/// owns contiguous f64 values, shape, identity arrays and optional masks. It
/// must be released with `dagmldata_tensor_f64_free`.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_tensor` must point to writable memory for one
/// `DagMlDataTensorF64`. `error_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_feature_collation_tensor_f64_json(
    json_ptr: *const u8,
    json_len: usize,
    out_tensor: *mut DagMlDataTensorF64,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_tensor(out_tensor);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_tensor.is_null() {
        set_error_message(error_out, "tensor output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorFeatureCollationJsonRequest>(json) {
        Ok(request) => match collate_feature_block(&request.feature_block, &request.policy) {
            Ok(tensor) => {
                *out_tensor = tensor_to_c(tensor);
                DagMlDataStatusCode::Ok
            }
            Err(error) => {
                set_display_error(error_out, error);
                DagMlDataStatusCode::ValidationError
            }
        },
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Builds an owned row-major f32 tensor from a coordinator feature block.
///
/// The request JSON shape is `{ feature_block, policy? }`, identical to the
/// f64 entry point. The collation kernel still operates on f64 to preserve the
/// canonical numeric semantics; each value is cast to f32 at the ABI boundary
/// and the call is rejected with `ValidationError` if any padded value, finite
/// input or padding fallback does not round-trip into a finite f32 (overflow
/// to infinity, or non-finite input). The returned tensor must be released
/// with `dagmldata_tensor_f32_free`.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_tensor` must point to writable memory for one
/// `DagMlDataTensorF32`. `error_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_feature_collation_tensor_f32_json(
    json_ptr: *const u8,
    json_len: usize,
    out_tensor: *mut DagMlDataTensorF32,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_tensor_f32(out_tensor);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_tensor.is_null() {
        set_error_message(error_out, "tensor output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorFeatureCollationJsonRequest>(json) {
        Ok(request) => match collate_feature_block(&request.feature_block, &request.policy)
            .and_then(tensor_to_c_f32)
        {
            Ok(tensor) => {
                *out_tensor = tensor;
                DagMlDataStatusCode::Ok
            }
            Err(error) => {
                set_display_error(error_out, error);
                DagMlDataStatusCode::ValidationError
            }
        },
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Frees a [`DagMlDataOwnedTensor`] returned by the ND export.
///
/// # Safety
///
/// `tensor` must have been returned by
/// `dagmldata_inmemory_provider_nd_tensor_export_json` and not already freed.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_nd_tensor_free(tensor: DagMlDataOwnedTensor) {
    dagmldata_string_free(tensor.tensor_id);
    dagmldata_string_free(tensor.representation_id);
    dagmldata_string_free(tensor.container);
    free_string_array(tensor.observation_ids);
    free_string_array(tensor.sample_ids);
    free_usize_array(tensor.shape);
    free_u8_array(tensor.data);
    free_u8_array(tensor.row_presence_mask);
}

pub(super) unsafe fn clear_tensor(out: *mut DagMlDataTensorF64) {
    if !out.is_null() {
        *out = DagMlDataTensorF64::default();
    }
}

pub(super) unsafe fn clear_tensor_f32(out: *mut DagMlDataTensorF32) {
    if !out.is_null() {
        *out = DagMlDataTensorF32::default();
    }
}

pub(super) fn tensor_to_c(tensor: NumericTensorBlock) -> DagMlDataTensorF64 {
    DagMlDataTensorF64 {
        abi_version: DAG_ML_DATA_TENSOR_F64_ABI_VERSION,
        block_id: owned_string(tensor.block_id),
        representation_id: owned_string(tensor.representation_id.as_str()),
        batch_container: owned_string(tensor.batch_container),
        observation_ids: owned_string_array(
            tensor
                .observation_ids
                .iter()
                .map(|observation_id| observation_id.as_str()),
        ),
        sample_ids: owned_string_array(
            tensor.sample_ids.iter().map(|sample_id| sample_id.as_str()),
        ),
        shape: owned_usize_array(tensor.shape),
        values: owned_f64_array(tensor.values),
        presence_mask: owned_bool_array(tensor.presence_mask),
        validity_mask: owned_bool_array(tensor.validity_mask),
        feature_names: tensor
            .feature_names
            .map(owned_string_array)
            .unwrap_or_default(),
    }
}

pub(super) fn tensor_to_c_f32(
    tensor: NumericTensorBlock,
) -> dag_ml_data_core::Result<DagMlDataTensorF32> {
    // f64 → f32 cast: reject only when the result is non-finite (overflow to
    // ±inf, or upstream NaN that survived collation). Subnormal f32 values
    // are intentionally passed through; consumers running on hardware with
    // flush-to-zero (GPU default, SSE `DAZ`) should be aware that values
    // below ~1.2e-38 may flush at use time.
    let values = tensor
        .values
        .iter()
        .enumerate()
        .map(|(idx, value)| {
            let cast = *value as f32;
            if cast.is_finite() {
                Ok(cast)
            } else {
                Err(dag_ml_data_core::DataError::Validation(format!(
                    "f32 tensor `{}` value at index {idx} ({value}) does not round-trip into a finite f32",
                    tensor.block_id
                )))
            }
        })
        .collect::<dag_ml_data_core::Result<Vec<f32>>>()?;
    Ok(DagMlDataTensorF32 {
        abi_version: DAG_ML_DATA_TENSOR_F32_ABI_VERSION,
        block_id: owned_string(tensor.block_id),
        representation_id: owned_string(tensor.representation_id.as_str()),
        batch_container: owned_string(tensor.batch_container),
        observation_ids: owned_string_array(
            tensor
                .observation_ids
                .iter()
                .map(|observation_id| observation_id.as_str()),
        ),
        sample_ids: owned_string_array(
            tensor.sample_ids.iter().map(|sample_id| sample_id.as_str()),
        ),
        shape: owned_usize_array(tensor.shape),
        values: owned_f32_array(values),
        presence_mask: owned_bool_array(tensor.presence_mask),
        validity_mask: owned_bool_array(tensor.validity_mask),
        feature_names: tensor
            .feature_names
            .map(owned_string_array)
            .unwrap_or_default(),
    })
}

fn owned_string_array<I, S>(values: I) -> DagMlDataStringArray
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let values = values.into_iter().map(owned_string).collect::<Vec<_>>();
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataStringArray { ptr, len }
}

fn owned_usize_array(values: Vec<usize>) -> DagMlDataUSizeArray {
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataUSizeArray { ptr, len }
}

fn owned_f64_array(values: Vec<f64>) -> DagMlDataF64Array {
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataF64Array { ptr, len }
}

fn owned_f32_array(values: Vec<f32>) -> DagMlDataF32Array {
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataF32Array { ptr, len }
}

fn owned_bool_array(values: Option<Vec<bool>>) -> DagMlDataU8Array {
    let Some(values) = values else {
        return DagMlDataU8Array::default();
    };
    let values = values.into_iter().map(u8::from).collect::<Vec<_>>();
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataU8Array { ptr, len }
}

fn owned_u8_array(values: Vec<u8>) -> DagMlDataU8Array {
    let (ptr, len) = boxed_slice_parts(values);
    DagMlDataU8Array { ptr, len }
}

pub(super) fn owned_tensor_from_block(block: NdTensorBlock) -> DagMlDataOwnedTensor {
    DagMlDataOwnedTensor {
        abi_version: DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION,
        tensor_id: owned_string(block.tensor_id),
        representation_id: owned_string(block.representation_id.as_str()),
        container: owned_string(block.container),
        dtype: DagMlDataTensorDType::from_core(block.dtype),
        observation_ids: owned_string_array(
            block
                .observation_ids
                .iter()
                .map(|id| id.as_str().to_string()),
        ),
        sample_ids: owned_string_array(block.sample_ids.iter().map(|id| id.as_str().to_string())),
        shape: owned_usize_array(block.shape),
        data: owned_u8_array(block.data),
        row_presence_mask: owned_bool_array(block.row_presence),
    }
}

fn boxed_slice_parts<T>(values: Vec<T>) -> (*mut T, usize) {
    if values.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let mut boxed = values.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let len = boxed.len();
    std::mem::forget(boxed);
    (ptr, len)
}

unsafe fn free_string_array(array: DagMlDataStringArray) {
    if array.ptr.is_null() {
        return;
    }
    for idx in 0..array.len {
        let value = std::ptr::read(array.ptr.add(idx));
        dagmldata_string_free(value);
    }
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
        array.ptr, array.len,
    )));
}

unsafe fn free_usize_array(array: DagMlDataUSizeArray) {
    free_boxed_slice(array.ptr, array.len);
}

unsafe fn free_f64_array(array: DagMlDataF64Array) {
    free_boxed_slice(array.ptr, array.len);
}

unsafe fn free_f32_array(array: DagMlDataF32Array) {
    free_boxed_slice(array.ptr, array.len);
}

unsafe fn free_u8_array(array: DagMlDataU8Array) {
    free_boxed_slice(array.ptr, array.len);
}

unsafe fn free_boxed_slice<T>(ptr: *mut T, len: usize) {
    if ptr.is_null() {
        return;
    }
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
}

#[derive(Debug, Deserialize)]
struct CoordinatorFeatureCollationJsonRequest {
    feature_block: CoordinatorFeatureBlock,
    #[serde(default)]
    policy: CollationPolicy,
}

pub(super) unsafe fn parse_borrowed_tensor_views(
    views_ptr: *const DagMlDataBorrowedTensorView,
    views_len: usize,
) -> dag_ml_data_core::Result<NdTensorStore> {
    if views_ptr.is_null() {
        if views_len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(
                "borrowed tensor views pointer is null".to_string(),
            ));
        }
        return Ok(NdTensorStore::default());
    }
    if views_len == 0 {
        return Ok(NdTensorStore::default());
    }
    let inputs = slice::from_raw_parts(views_ptr, views_len)
        .iter()
        .enumerate()
        .map(|(idx, view)| borrowed_tensor_view_to_input(view, idx))
        .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    NdTensorStore::from_inputs(inputs)
}

/// Converts a borrowed (possibly strided) N-D tensor view into a canonical
/// row-major [`NdTensorInput`], copying the payload. Strides must be null
/// (contiguous) or strictly positive; the gather is bounds-checked against
/// `data_len`.
unsafe fn borrowed_tensor_view_to_input(
    view: &DagMlDataBorrowedTensorView,
    index: usize,
) -> dag_ml_data_core::Result<NdTensorInput> {
    let label = format!("borrowed tensor view {index}");
    if view.abi_version != DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} abi_version {} is not {DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION}",
            view.abi_version
        )));
    }
    let tensor_id = bytes_view_to_string(view.tensor_id, &format!("{label} tensor_id"))?;
    let representation_id = RepresentationId::new(bytes_view_to_string(
        view.representation_id,
        &format!("{label} representation_id"),
    )?)?;
    let container = bytes_view_to_string(view.container, &format!("{label} container"))?;
    let dtype = DagMlDataTensorDType::from_code(view.dtype)?;
    let element_size = dtype.element_size();

    if view.rank == 0 || view.rank > dag_ml_data_core::ND_TENSOR_MAX_RANK {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} rank {} is not in 1..={}",
            view.rank,
            dag_ml_data_core::ND_TENSOR_MAX_RANK
        )));
    }
    if view.shape.is_null() {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} shape pointer is null"
        )));
    }
    let shape = slice::from_raw_parts(view.shape, view.rank).to_vec();
    if shape.contains(&0) {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} has a zero dimension in shape {shape:?}"
        )));
    }
    if shape[0] != view.ids_len {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} axis-0 size {} does not match ids_len {}",
            shape[0], view.ids_len
        )));
    }

    let observation_ids = bytes_view_array_to_strings(
        view.observation_ids,
        view.ids_len,
        &format!("{label} observation_ids"),
    )?
    .into_iter()
    .map(ObservationId::new)
    .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    let sample_ids = if view.sample_ids.is_null() {
        None
    } else {
        Some(
            bytes_view_array_to_strings(
                view.sample_ids,
                view.ids_len,
                &format!("{label} sample_ids"),
            )?
            .into_iter()
            .map(dag_ml_data_core::SampleId::new)
            .collect::<dag_ml_data_core::Result<Vec<_>>>()?,
        )
    };

    let total_elements = checked_product(&label, &shape)?;
    let canonical_bytes = total_elements.checked_mul(element_size).ok_or_else(|| {
        dag_ml_data_core::DataError::Validation(format!("{label} byte size overflows usize"))
    })?;
    let data = if view.data.is_null() {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} data pointer is null"
        )));
    } else if view.strides_bytes.is_null() {
        // Contiguous row-major: the payload is already canonical. Element bytes
        // are copied verbatim and never byte-swapped, so multibyte dtypes must
        // already be little-endian per the borrowed-view contract (this is what
        // keeps the tensor fingerprint platform-independent).
        if view.data_len != canonical_bytes {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} contiguous data has {} bytes for shape {shape:?} dtype {dtype:?} ({canonical_bytes} expected)",
                view.data_len
            )));
        }
        ensure_addressable(&label, canonical_bytes)?;
        slice::from_raw_parts(view.data, canonical_bytes).to_vec()
    } else {
        gather_strided_tensor(
            view,
            &label,
            &shape,
            element_size,
            total_elements,
            canonical_bytes,
        )?
    };

    let row_presence = if view.row_presence_mask.is_null() {
        if view.row_presence_len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} row presence mask pointer is null but length is {}",
                view.row_presence_len
            )));
        }
        None
    } else {
        // Validate the length against axis-0 BEFORE reading, so a too-large
        // length can never cause an out-of-bounds read.
        if view.row_presence_len != shape[0] {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} row presence mask has {} flags for axis-0 size {}",
                view.row_presence_len, shape[0]
            )));
        }
        let bytes = slice::from_raw_parts(view.row_presence_mask, view.row_presence_len);
        let mut presence = Vec::with_capacity(bytes.len());
        for byte in bytes {
            if *byte > 1 {
                return Err(dag_ml_data_core::DataError::Validation(format!(
                    "{label} row presence mask contains a byte that is not 0 or 1"
                )));
            }
            presence.push(*byte == 1);
        }
        Some(presence)
    };

    Ok(NdTensorInput {
        tensor_id,
        representation_id,
        container,
        dtype,
        shape,
        observation_ids,
        sample_ids,
        data,
        row_presence,
    })
}

/// Gathers a strided borrowed tensor into canonical row-major bytes, bounds
/// checking every addressed element against `data_len`. Strides must be > 0.
unsafe fn gather_strided_tensor(
    view: &DagMlDataBorrowedTensorView,
    label: &str,
    shape: &[usize],
    element_size: usize,
    total_elements: usize,
    canonical_bytes: usize,
) -> dag_ml_data_core::Result<Vec<u8>> {
    let strides = slice::from_raw_parts(view.strides_bytes, view.rank);
    let mut strides_usize = Vec::with_capacity(view.rank);
    for stride in strides {
        if *stride <= 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} has a non-positive byte stride {stride} (v1 supports null or positive strides)"
            )));
        }
        strides_usize.push(*stride as usize);
    }
    // Highest addressed byte = sum (dim-1)*stride + element_size; must fit in data_len.
    let mut max_offset: usize = 0;
    for (dim, stride) in shape.iter().zip(strides_usize.iter()) {
        let span = (dim - 1).checked_mul(*stride).ok_or_else(|| {
            dag_ml_data_core::DataError::Validation(format!("{label} stride span overflows usize"))
        })?;
        max_offset = max_offset.checked_add(span).ok_or_else(|| {
            dag_ml_data_core::DataError::Validation(format!(
                "{label} stride offset overflows usize"
            ))
        })?;
    }
    let max_byte = max_offset.checked_add(element_size).ok_or_else(|| {
        dag_ml_data_core::DataError::Validation(format!("{label} addressed byte overflows usize"))
    })?;
    if view.data_len < max_byte {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} strided data has {} bytes but addresses up to {max_byte}",
            view.data_len
        )));
    }
    // Slice only the proven-addressable range (never the caller-controlled
    // `data_len`, which may be exaggerated).
    ensure_addressable(label, max_byte)?;
    let data = slice::from_raw_parts(view.data, max_byte);
    let mut canonical = Vec::with_capacity(canonical_bytes);
    for flat in 0..total_elements {
        // Decompose `flat` row-major (last axis fastest) and compute the strided
        // byte offset.
        let mut remainder = flat;
        let mut offset = 0usize;
        for (dim, stride) in shape.iter().zip(strides_usize.iter()).rev() {
            let coord = remainder % dim;
            remainder /= dim;
            offset += coord * stride;
        }
        canonical.extend_from_slice(&data[offset..offset + element_size]);
    }
    Ok(canonical)
}

fn checked_product(label: &str, shape: &[usize]) -> dag_ml_data_core::Result<usize> {
    let mut product: usize = 1;
    for dim in shape {
        product = product.checked_mul(*dim).ok_or_else(|| {
            dag_ml_data_core::DataError::Validation(format!(
                "{label} shape product overflows usize"
            ))
        })?;
    }
    Ok(product)
}

/// Guards `slice::from_raw_parts` of `u8`: the length (in bytes) must not exceed
/// `isize::MAX`, which is a soundness precondition of the call.
fn ensure_addressable(label: &str, len: usize) -> dag_ml_data_core::Result<()> {
    if len > isize::MAX as usize {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} byte length {len} exceeds isize::MAX"
        )));
    }
    Ok(())
}
