use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::slice;

use dag_ml_data_core::{
    collate_feature_block, fold_set_fingerprint, fuse_feature_blocks, schema_fingerprint,
    AggregationPolicy, CollationPolicy, CoordinatorDataMaterializationRequest,
    CoordinatorDataPlanEnvelope, CoordinatorFeatureBlock, CoordinatorFeatureTable,
    CoordinatorHandleArena, CoordinatorMultiTargetBlock, CoordinatorTargetBlock,
    CoordinatorTargetTable, DataError, DataView, DatasetSchema, FeatureFusionPolicy,
    FeatureFusionSourceLayout, FittedAdapterManifest, FittedAdapterMaterializationRequest,
    FittedAdapterRef, FoldSet, InMemoryFittedAdapterStore, NdTensorBlock, NdTensorInput,
    NdTensorStore, NumericFeatureBufferStore, NumericFeatureMatrixF64,
    NumericFeatureMatrixF64Columnar, NumericTensorBlock, ObservationId, RepresentationId,
    RuntimeFittedAdapterStore, SampleAlignmentPlan, SampleRelationTable, SourceFeatureBlock,
    TargetId,
};
#[cfg(test)]
use dag_ml_data_core::{SampleId, SourceId};
use dag_ml_data_provider::{
    default_owner_controller, DagMlDataProvider, InMemoryProvider, ProviderFeatureCollationRequest,
    ProviderFeatureFusionSelector,
};
use serde::Deserialize;

/// Opaque handle to a host-owned object passed across the C ABI.
pub type DagMlDataHandle = u64;
/// ABI version of the host data-provider vtable; must match the C header.
pub const DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION: u32 = 2;

/// Status code returned by C ABI entry points.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DagMlDataStatusCode {
    Ok = 0,
    InvalidArgument = 1,
    ValidationError = 2,
    Panic = 255,
}

/// Semantic version (major/minor/patch) of the C ABI library.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DagMlDataVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

/// Owned UTF-8 string returned across the ABI; release with the matching free function.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataString {
    pub ptr: *mut c_char,
    pub len: usize,
}

impl Default for DagMlDataString {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

/// Borrowed view over a caller-owned byte buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataBytesView {
    pub ptr: *const u8,
    pub len: usize,
}

/// Borrowed row-major f64 feature matrix supplied by the host.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataFeatureMatrixF64View {
    pub feature_set_id: DagMlDataBytesView,
    pub representation_id: DagMlDataBytesView,
    pub feature_names: *const DagMlDataBytesView,
    pub feature_names_len: usize,
    pub observation_ids: *const DagMlDataBytesView,
    pub observation_ids_len: usize,
    pub values: *const f64,
    pub values_len: usize,
    pub validity_mask: *const u8,
    pub validity_mask_len: usize,
}

/// Borrowed single f64 feature column with an optional validity mask.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataF64ColumnView {
    pub values: *const f64,
    pub values_len: usize,
    pub validity_mask: *const u8,
    pub validity_mask_len: usize,
}

/// Borrowed columnar f64 feature matrix supplied by the host.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataFeatureMatrixF64ColumnarView {
    pub feature_set_id: DagMlDataBytesView,
    pub representation_id: DagMlDataBytesView,
    pub feature_names: *const DagMlDataBytesView,
    pub feature_names_len: usize,
    pub observation_ids: *const DagMlDataBytesView,
    pub observation_ids_len: usize,
    pub columns: *const DagMlDataF64ColumnView,
    pub columns_len: usize,
}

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
}

impl DagMlDataTensorDType {
    /// Maps a raw inbound dtype code (carried as `u32` on the borrowed view so an
    /// invalid value is a clean error, never an out-of-range enum discriminant /
    /// UB).
    fn from_code(value: u32) -> dag_ml_data_core::Result<dag_ml_data_core::NdTensorDType> {
        Ok(match value {
            0 => dag_ml_data_core::NdTensorDType::F64,
            1 => dag_ml_data_core::NdTensorDType::F32,
            2 => dag_ml_data_core::NdTensorDType::U8,
            3 => dag_ml_data_core::NdTensorDType::I32,
            4 => dag_ml_data_core::NdTensorDType::Bool,
            other => {
                return Err(dag_ml_data_core::DataError::Validation(format!(
                    "unknown tensor dtype code {other}"
                )))
            }
        })
    }

    fn from_core(dtype: dag_ml_data_core::NdTensorDType) -> Self {
        match dtype {
            dag_ml_data_core::NdTensorDType::F64 => DagMlDataTensorDType::F64,
            dag_ml_data_core::NdTensorDType::F32 => DagMlDataTensorDType::F32,
            dag_ml_data_core::NdTensorDType::U8 => DagMlDataTensorDType::U8,
            dag_ml_data_core::NdTensorDType::I32 => DagMlDataTensorDType::I32,
            dag_ml_data_core::NdTensorDType::Bool => DagMlDataTensorDType::Bool,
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

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(array: *mut ArrowArray)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(schema: *mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlDataVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub materialize: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            dataset: DagMlDataHandle,
            request_json: DagMlDataBytesView,
            out_handle: *mut DagMlDataHandle,
        ) -> DagMlDataStatusCode,
    >,
    pub make_view: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            dataset: DagMlDataHandle,
            selector_json: DagMlDataBytesView,
            out_view: *mut DagMlDataHandle,
        ) -> DagMlDataStatusCode,
    >,
    pub view_identity: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlDataHandle,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlDataStatusCode,
    >,
    pub target_arrow: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlDataHandle,
            target_name: DagMlDataBytesView,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlDataStatusCode,
    >,
    pub feature_arrow: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlDataHandle,
            feature_set_name: DagMlDataBytesView,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlDataStatusCode,
    >,
    pub release: Option<unsafe extern "C" fn(user_data: *mut c_void, handle: DagMlDataHandle)>,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

#[no_mangle]
pub extern "C" fn dagmldata_version() -> DagMlDataVersion {
    DagMlDataVersion {
        major: 0,
        minor: 1,
        patch: 0,
    }
}

thread_local! {
    /// ADR-11 thread-local last-error buffer: the structured descriptor JSON and
    /// numeric error code of the most recent failing C ABI call on this thread.
    static LAST_ERROR: RefCell<Option<(String, u32)>> = const { RefCell::new(None) };
}

/// Record the descriptor JSON and numeric code of the most recent error in the
/// calling thread's last-error buffer.
fn store_last_error(payload: &str, code: u32) {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = Some((payload.to_string(), code)));
}

/// Writes the structured ADR-11 descriptor JSON of the most recent failing C ABI
/// call on the calling thread into `out`.
///
/// The buffer is thread-local and persists until the next failing call on the
/// same thread. When no error has been recorded, `out` is set to an empty string
/// (`ptr` is null). Returns [`DagMlDataStatusCode::Ok`].
///
/// # Safety
///
/// `out` may be null; when non-null it must point to writable memory for one
/// `DagMlDataString`. Any returned string must be released with
/// `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_last_error_json(
    out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    // Clone the payload out of the borrow before writing so the writer can never
    // re-borrow LAST_ERROR. `set_string` is the pure writer (it does not touch the
    // thread-local), so reading the buffer must not overwrite it.
    let payload = LAST_ERROR.with(|cell| cell.borrow().as_ref().map(|(p, _)| p.clone()));
    clear_string(out);
    if let Some(payload) = payload {
        set_string(out, payload);
    }
    DagMlDataStatusCode::Ok
}

/// Returns the stable ADR-11 numeric error code (`(category << 16) | code`) of the
/// most recent failing C ABI call on the calling thread, or `0` when no error has
/// been recorded. The buffer is thread-local and persists until the next failing
/// call on the same thread.
#[no_mangle]
pub extern "C" fn dagmldata_last_error_code() -> u32 {
    LAST_ERROR.with(|cell| cell.borrow().as_ref().map(|(_, code)| *code).unwrap_or(0))
}

/// Releases a string allocated by DAG-ML-DATA.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML-DATA C ABI function in a `DagMlDataString`. Passing any other pointer,
/// or freeing the same string twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_string_free(value: DagMlDataString) {
    if !value.ptr.is_null() {
        drop(CString::from_raw(value.ptr));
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

/// Releases an `ArrowArray` allocated by DAG-ML-DATA.
///
/// # Safety
///
/// `array` must either be null or a pointer returned by a DAG-ML-DATA C ABI
/// function. Passing any other pointer, or freeing the same pointer twice, is
/// undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_arrow_array_free(array: *mut ArrowArray) {
    if array.is_null() {
        return;
    }
    if let Some(release) = (*array).release {
        release(array);
    }
    drop(Box::from_raw(array));
}

/// Releases an `ArrowSchema` allocated by DAG-ML-DATA.
///
/// # Safety
///
/// `schema` must either be null or a pointer returned by a DAG-ML-DATA C ABI
/// function. Passing any other pointer, or freeing the same pointer twice, is
/// undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_arrow_schema_free(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    if let Some(release) = (*schema).release {
        release(schema);
    }
    drop(Box::from_raw(schema));
}

/// Computes the deterministic fingerprint of a canonical JSON `DatasetSchema`.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `fingerprint_out` and `error_out` may be null; when
/// non-null each must point to writable memory for one `DagMlDataString`. Any
/// returned string must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_schema_fingerprint_json(
    json_ptr: *const u8,
    json_len: usize,
    fingerprint_out: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(fingerprint_out);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<DatasetSchema>(json) {
        Ok(schema) => match schema_fingerprint(&schema) {
            Ok(fingerprint) => {
                set_string(fingerprint_out, fingerprint);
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

/// Validates a JSON fold-set payload.
///
/// The payload mirrors dag-ml's `FoldSet` JSON shape but keeps `fold_id` as an
/// opaque string so runtime labels such as `fold:0` remain ABI-compatible.
/// This standalone check validates the fold shape (exhaustive in the default
/// `partition` mode), the declared target-missing samples and any
/// leakage across the fold-set's own embedded `sample_groups`; use
/// `dagmldata_fold_set_validate_against_relations_json` to additionally audit
/// leakage against an external relation table's groups and augmentation origins.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `error_out` may be null; when non-null it must
/// point to writable memory for one `DagMlDataString`. Returned strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_fold_set_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<FoldSet>(json) {
        Ok(fold_set) => match fold_set.validate() {
            Ok(()) => DagMlDataStatusCode::Ok,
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

/// Validates a JSON aggregation-policy payload (ADR-07).
///
/// The payload is the flat `AggregationPolicy` shape — a reducer name plus the
/// single parameter that reducer accepts, e.g.
/// `{"reducer":"robust_mean","trim_fraction":0.1}`. Unknown keys are rejected,
/// the reducer's own parameter is range-checked, and parameters belonging to a
/// different reducer are refused. This is the parameter-shape check only; the
/// task-sensitivity rule (`vote` on regression) is enforced by the host with the
/// task context it owns.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `error_out` may be null; when non-null it must
/// point to writable memory for one `DagMlDataString`. Returned strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_aggregation_policy_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<AggregationPolicy>(json) {
        Ok(policy) => match policy.validate() {
            Ok(()) => DagMlDataStatusCode::Ok,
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

/// Computes the deterministic fingerprint of a JSON fold-set payload.
///
/// The fingerprint canonicalizes irrelevant ordering of sample ids, fold ids
/// and train/validation sample lists after validating the fold set.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `fingerprint_out` and `error_out` may be null; when
/// non-null each must point to writable memory for one `DagMlDataString`. Any
/// returned string must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_fold_set_fingerprint_json(
    json_ptr: *const u8,
    json_len: usize,
    fingerprint_out: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(fingerprint_out);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<FoldSet>(json) {
        Ok(fold_set) => match fold_set_fingerprint(&fold_set) {
            Ok(fingerprint) => {
                set_string(fingerprint_out, fingerprint);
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

/// Validates a JSON fold-set payload against a JSON `SampleRelationTable`.
///
/// This is the C ABI entry point for ADR-05: all samples covered by relations
/// must be covered exactly once by validation folds, and relation group/origin
/// boundaries must not cross train/validation inside a fold.
///
/// # Safety
///
/// When non-null, `fold_set_ptr` and `relations_ptr` must point to
/// `fold_set_len` and `relations_len` readable bytes respectively for the
/// duration of the call. `error_out` may be null; when non-null it must point to
/// writable memory for one `DagMlDataString`. Returned strings must be released
/// with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_fold_set_validate_against_relations_json(
    fold_set_ptr: *const u8,
    fold_set_len: usize,
    relations_ptr: *const u8,
    relations_len: usize,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if fold_set_ptr.is_null() {
        set_error_message(error_out, "fold set json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if relations_ptr.is_null() {
        set_error_message(error_out, "sample relations json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let fold_set_json = slice::from_raw_parts(fold_set_ptr, fold_set_len);
    let relations_json = slice::from_raw_parts(relations_ptr, relations_len);
    let fold_set = match serde_json::from_slice::<FoldSet>(fold_set_json) {
        Ok(fold_set) => fold_set,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let relations = match serde_json::from_slice::<SampleRelationTable>(relations_json) {
        Ok(relations) => relations,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match relations.validate_fold_set(&fold_set) {
        Ok(()) => DagMlDataStatusCode::Ok,
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Opaque handle to a Rust-owned in-memory fitted-adapter store. Callers
/// receive this from `dagmldata_inmemory_fitted_adapter_store_new` and must
/// eventually release it with `dagmldata_inmemory_fitted_adapter_store_destroy`.
///
/// The underlying Rust store is internally synchronized with a
/// `std::sync::Mutex`, so the same handle value can be shared across host
/// threads and concurrent `register`/`materialize`/`release` calls serialize
/// safely instead of racing. `destroy` is the only operation that must be
/// externally synchronized: no other call on the handle may overlap with
/// `destroy`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataFittedAdapterStoreHandle {
    pub ptr: *mut c_void,
}

impl Default for DagMlDataFittedAdapterStoreHandle {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
        }
    }
}

/// Creates a Rust-owned in-memory fitted-adapter store. The returned handle
/// must be released with `dagmldata_inmemory_fitted_adapter_store_destroy`.
///
/// # Safety
///
/// `out_store` must point to writable memory for one
/// `DagMlDataFittedAdapterStoreHandle`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_fitted_adapter_store_new(
    out_store: *mut DagMlDataFittedAdapterStoreHandle,
) -> DagMlDataStatusCode {
    if out_store.is_null() {
        record_arg_error("fitted-adapter store out pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let store = Box::new(InMemoryFittedAdapterStore::new());
    *out_store = DagMlDataFittedAdapterStoreHandle {
        ptr: Box::into_raw(store).cast::<c_void>(),
    };
    DagMlDataStatusCode::Ok
}

/// Destroys a fitted-adapter store handle previously returned by
/// `dagmldata_inmemory_fitted_adapter_store_new`.
///
/// # Safety
///
/// `store.ptr` must either be null or point to a store handle returned by
/// `dagmldata_inmemory_fitted_adapter_store_new` and not already destroyed.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_fitted_adapter_store_destroy(
    store: DagMlDataFittedAdapterStoreHandle,
) {
    if !store.ptr.is_null() {
        drop(Box::from_raw(
            store.ptr.cast::<InMemoryFittedAdapterStore>(),
        ));
    }
}

/// Registers a JSON `FittedAdapterRef` in the store. On success writes the
/// allocated u64 handle to `out_handle`. Returns `ValidationError` if the ref
/// fails validation or if an adapter with the same `adapter_id` is already
/// registered.
///
/// # Safety
///
/// `store.ptr` must point to a live store handle. `json_ptr` must point to
/// `json_len` readable bytes. `out_handle` and `error_out` may be null; any
/// returned error string must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_fitted_adapter_store_register_json(
    store: DagMlDataFittedAdapterStoreHandle,
    json_ptr: *const u8,
    json_len: usize,
    out_handle: *mut u64,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if store.ptr.is_null() || json_ptr.is_null() {
        set_error_message(error_out, "store or json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let store_ref = &*store.ptr.cast::<InMemoryFittedAdapterStore>();
    let json = slice::from_raw_parts(json_ptr, json_len);
    let value: FittedAdapterRef = match serde_json::from_slice(json) {
        Ok(value) => value,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match store_ref.register(value) {
        Ok(record) => {
            if !out_handle.is_null() {
                *out_handle = record.handle;
            }
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Materializes an opaque handle for a previously registered fitted adapter
/// from a JSON `FittedAdapterMaterializationRequest`. Writes the handle id to
/// `out_handle` on success. Returns `ValidationError` if the request fails
/// validation, the adapter is missing, or the request's `params_fingerprint`
/// does not match the registered ref's fingerprint.
///
/// # Safety
///
/// Same pointer ownership rules as
/// `dagmldata_inmemory_fitted_adapter_store_register_json`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_fitted_adapter_store_materialize_json(
    store: DagMlDataFittedAdapterStoreHandle,
    json_ptr: *const u8,
    json_len: usize,
    out_handle: *mut u64,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if store.ptr.is_null() || json_ptr.is_null() {
        set_error_message(error_out, "store or json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let store_ref = &*store.ptr.cast::<InMemoryFittedAdapterStore>();
    let json = slice::from_raw_parts(json_ptr, json_len);
    let request: FittedAdapterMaterializationRequest = match serde_json::from_slice(json) {
        Ok(request) => request,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match store_ref.materialize(&request) {
        Ok(handle) => {
            if !out_handle.is_null() {
                *out_handle = handle;
            }
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Releases a registered fitted-adapter handle by `adapter_id`. Returns
/// `Ok` whether the adapter existed or not; callers can inspect
/// `out_released` (non-zero if a record was removed) when non-null.
///
/// # Safety
///
/// `store.ptr` must point to a live store handle. `adapter_id` must point to
/// `adapter_id_len` UTF-8 bytes for the duration of the call. `out_released`
/// may be null.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_fitted_adapter_store_release(
    store: DagMlDataFittedAdapterStoreHandle,
    adapter_id: *const u8,
    adapter_id_len: usize,
    out_released: *mut u8,
) -> DagMlDataStatusCode {
    if store.ptr.is_null() || adapter_id.is_null() {
        record_arg_error("fitted-adapter store or adapter_id pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let store_ref = &*store.ptr.cast::<InMemoryFittedAdapterStore>();
    let adapter_id_bytes = slice::from_raw_parts(adapter_id, adapter_id_len);
    let adapter_id_str = match std::str::from_utf8(adapter_id_bytes) {
        Ok(value) => value,
        Err(_) => {
            record_arg_error("adapter_id is not valid UTF-8");
            return DagMlDataStatusCode::InvalidArgument;
        }
    };
    let released = store_ref.release(adapter_id_str);
    if !out_released.is_null() {
        *out_released = u8::from(released);
    }
    DagMlDataStatusCode::Ok
}

/// Attaches a fitted-adapter store handle to a Rust-owned in-memory provider
/// vtable so the provider's controllers can materialize fitted-adapter
/// handles through the same lifecycle as the data/view handles. The provider
/// holds a borrowed pointer to the store; the host must keep the store alive
/// while it stays attached and must clear the attachment (by attaching a
/// null handle) before calling `dagmldata_inmemory_fitted_adapter_store_destroy`
/// on the store. Passing `store.ptr == null` detaches any previously
/// attached store without freeing it.
///
/// # Safety
///
/// `vtable` must point to a live `DagMlDataVTable` returned by one of the
/// `dagmldata_inmemory_provider_new*` constructors. `store.ptr` must either
/// be null or a live store handle returned by
/// `dagmldata_inmemory_fitted_adapter_store_new`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_attach_fitted_adapter_store(
    vtable: *const DagMlDataVTable,
    store: DagMlDataFittedAdapterStoreHandle,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() {
        set_error_message(error_out, "provider vtable or user_data is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    let store_ptr = if store.ptr.is_null() {
        std::ptr::null()
    } else {
        store.ptr.cast::<InMemoryFittedAdapterStore>() as *const _
    };
    match state.fitted_adapter_store.lock() {
        Ok(mut slot) => {
            *slot = store_ptr;
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_error_message(
                error_out,
                format!("provider fitted-adapter mutex poisoned: {error}"),
            );
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Materializes a fitted-adapter handle through the provider's attached
/// store. Returns `InvalidArgument` if no fitted-adapter store is attached,
/// `ValidationError` if the request fails, otherwise writes the opaque u64
/// handle to `out_handle` and returns `Ok`.
///
/// # Safety
///
/// `vtable` must point to a live provider vtable. `json_ptr` must point to
/// `json_len` readable bytes encoding a `FittedAdapterMaterializationRequest`.
/// `out_handle` and `error_out` may be null; returned error strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_materialize_fitted_adapter_json(
    vtable: *const DagMlDataVTable,
    json_ptr: *const u8,
    json_len: usize,
    out_handle: *mut u64,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() || json_ptr.is_null() {
        set_error_message(
            error_out,
            "provider vtable, user_data or json pointer is null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    // Hold the store guard across the dereference and `materialize` so a
    // concurrent attach(null)/detach cannot pull the borrowed store pointer out
    // from under us (which, combined with the host destroying the store, would
    // be a use-after-free). Detach blocks until any in-flight materialize ends.
    let store_guard = match state.fitted_adapter_store.lock() {
        Ok(guard) => guard,
        Err(error) => {
            set_error_message(
                error_out,
                format!("provider fitted-adapter mutex poisoned: {error}"),
            );
            return DagMlDataStatusCode::ValidationError;
        }
    };
    if store_guard.is_null() {
        set_error_message(
            error_out,
            "provider has no fitted-adapter store attached; \
             call dagmldata_inmemory_provider_attach_fitted_adapter_store first",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }
    let store = &**store_guard;
    let json = slice::from_raw_parts(json_ptr, json_len);
    let request: FittedAdapterMaterializationRequest = match serde_json::from_slice(json) {
        Ok(request) => request,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match store.materialize(&request) {
        Ok(handle) => {
            if !out_handle.is_null() {
                *out_handle = handle;
            }
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Validates a JSON `FittedAdapterRef` payload against the published v1
/// contract (`fitted_adapter_ref.v1`). Returns `Ok` if the payload parses,
/// passes shape validation and either inline or portable validation as
/// requested; otherwise returns `ValidationError` and writes an error string.
///
/// When `require_portable` is non-zero, the ref must also carry backend, safe
/// relative URI and content fingerprint (matching `validate_portable`).
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `error_out` may be null; when non-null it must
/// point to writable memory for one `DagMlDataString`. Returned strings must
/// be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_fitted_adapter_ref_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    require_portable: u8,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let json = slice::from_raw_parts(json_ptr, json_len);
    let value: FittedAdapterRef = match serde_json::from_slice(json) {
        Ok(value) => value,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let result = if require_portable != 0 {
        value.validate_portable()
    } else {
        value.validate()
    };
    match result {
        Ok(()) => DagMlDataStatusCode::Ok,
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Validates a JSON `FittedAdapterManifest` payload against the published v1
/// contract. Same `require_portable` semantics as
/// `dagmldata_fitted_adapter_ref_validate_json`, applied to every manifest
/// entry; the manifest enforces unique adapter ids and key-vs-ref consistency.
///
/// # Safety
///
/// Same pointer ownership rules as `dagmldata_fitted_adapter_ref_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_fitted_adapter_manifest_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    require_portable: u8,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let json = slice::from_raw_parts(json_ptr, json_len);
    let manifest: FittedAdapterManifest = match serde_json::from_slice(json) {
        Ok(manifest) => manifest,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let result = if require_portable != 0 {
        manifest.validate_portable()
    } else {
        manifest.validate()
    };
    match result {
        Ok(()) => DagMlDataStatusCode::Ok,
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Builds an Arrow C Data identity table from a coordinator data-plan envelope.
///
/// The returned table has one row per coordinator relation and these columns:
/// `observation_id`, `sample_id`, `target_id`, `group_id`,
/// `origin_sample_id`, `source_id`, `is_augmented`.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_arrow_array`, `out_arrow_schema` and
/// `error_out` may be null. Returned Arrow pointers must be released with
/// `dagmldata_arrow_array_free` and `dagmldata_arrow_schema_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_identity_arrow_json(
    json_ptr: *const u8,
    json_len: usize,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_arrow_array.is_null() || out_arrow_schema.is_null() {
        set_error_message(error_out, "arrow output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(json) {
        Ok(envelope) => match build_identity_arrow(&envelope) {
            Ok((array, schema)) => {
                *out_arrow_array = Box::into_raw(Box::new(array));
                *out_arrow_schema = Box::into_raw(Box::new(schema));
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

/// Builds an Arrow C Data target table from a coordinator envelope, data view
/// and sample-level target table.
///
/// The request JSON shape is `{ envelope, materialization_request, view,
/// target_table, owner_controller? }`. The returned table has `sample_id`,
/// `target_id` and numeric `value` columns. Repeated observations in the view
/// are de-duplicated to one target row per sample.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_arrow_array`, `out_arrow_schema` and
/// `error_out` may be null. Returned Arrow pointers must be released with
/// `dagmldata_arrow_array_free` and `dagmldata_arrow_schema_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_target_arrow_json(
    json_ptr: *const u8,
    json_len: usize,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_arrow_array.is_null() || out_arrow_schema.is_null() {
        set_error_message(error_out, "arrow output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorTargetArrowRequest>(json) {
        Ok(request) => {
            match build_target_block(&request).and_then(|block| build_target_arrow(&block)) {
                Ok((array, schema)) => {
                    *out_arrow_array = Box::into_raw(Box::new(array));
                    *out_arrow_schema = Box::into_raw(Box::new(schema));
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

/// Builds an Arrow C Data multi-target table from a coordinator envelope, data
/// view and target tables.
///
/// The request JSON shape is `{ envelope, materialization_request, view,
/// target_tables, owner_controller? }`. The returned table has `sample_id`
/// plus one nullable f64 column per `target_id`, preserving the view's
/// requested sample order and encoding missing/null target values in each
/// target column's validity bitmap.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_arrow_array`, `out_arrow_schema` and
/// `error_out` may be null. Returned Arrow pointers must be released with
/// `dagmldata_arrow_array_free` and `dagmldata_arrow_schema_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_multi_target_arrow_json(
    json_ptr: *const u8,
    json_len: usize,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_arrow_array.is_null() || out_arrow_schema.is_null() {
        set_error_message(error_out, "arrow output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorMultiTargetArrowRequest>(json) {
        Ok(request) => match build_multi_target_block(&request)
            .and_then(|block| build_multi_target_arrow(&block))
        {
            Ok((array, schema)) => {
                *out_arrow_array = Box::into_raw(Box::new(array));
                *out_arrow_schema = Box::into_raw(Box::new(schema));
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

/// Builds an Arrow C Data feature table from a coordinator envelope, data view
/// and observation-level feature table.
///
/// The request JSON shape is `{ envelope, materialization_request, view,
/// feature_table, owner_controller? }`. The returned table has
/// `observation_id`, `sample_id` and one numeric column per selected feature.
/// Repeated observations are preserved; `DataView.columns` filters feature
/// columns without changing row identity.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_arrow_array`, `out_arrow_schema` and
/// `error_out` may be null. Returned Arrow pointers must be released with
/// `dagmldata_arrow_array_free` and `dagmldata_arrow_schema_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_feature_arrow_json(
    json_ptr: *const u8,
    json_len: usize,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_arrow_array.is_null() || out_arrow_schema.is_null() {
        set_error_message(error_out, "arrow output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorFeatureArrowRequest>(json) {
        Ok(request) => {
            match build_feature_block(&request).and_then(|block| build_feature_arrow(&block)) {
                Ok((array, schema)) => {
                    *out_arrow_array = Box::into_raw(Box::new(array));
                    *out_arrow_schema = Box::into_raw(Box::new(schema));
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

/// Builds an Arrow C Data fused feature table from already materialized
/// coordinator feature blocks.
///
/// The request JSON shape is `{ feature_set_id, sources, alignment, policy? }`,
/// where `sources` is a list of `{ source_id, block }`. The returned table has
/// `observation_id`, `sample_id` and one numeric column per fused feature.
/// Reference-source repetitions are preserved; singleton non-reference rows are
/// broadcast; ambiguous repeated non-reference rows are rejected.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `out_arrow_array`, `out_arrow_schema` and
/// `error_out` may be null. Returned Arrow pointers must be released with
/// `dagmldata_arrow_array_free` and `dagmldata_arrow_schema_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_coordinator_feature_fusion_arrow_json(
    json_ptr: *const u8,
    json_len: usize,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    clear_string(error_out);
    if json_ptr.is_null() {
        set_error_message(error_out, "json pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_arrow_array.is_null() || out_arrow_schema.is_null() {
        set_error_message(error_out, "arrow output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let json = slice::from_raw_parts(json_ptr, json_len);
    match serde_json::from_slice::<CoordinatorFeatureFusionArrowRequest>(json) {
        Ok(request) => {
            let result = request
                .source_layout
                .as_ref()
                .map(|layout| {
                    layout.validate_for_source_blocks(&request.feature_set_id, &request.sources)
                })
                .transpose()
                .and_then(|_| {
                    fuse_feature_blocks(
                        request.feature_set_id,
                        &request.sources,
                        &request.alignment,
                        &request.policy,
                    )
                })
                .and_then(|block| build_feature_arrow(&block));

            match result {
                Ok((array, schema)) => {
                    *out_arrow_array = Box::into_raw(Box::new(array));
                    *out_arrow_schema = Box::into_raw(Box::new(schema));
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

/// Creates a Rust-owned in-memory provider and returns its C ABI vtable.
///
/// `envelope_ptr/envelope_len` must encode a `CoordinatorDataPlanEnvelope`.
/// `target_tables_ptr/target_tables_len` may be null/zero, or a JSON array of
/// `CoordinatorTargetTable` values. The caller owns the returned vtable value
/// but must eventually call either `vtable.destroy(vtable.user_data)` or
/// `dagmldata_inmemory_provider_destroy(&vtable)`.
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration of the
/// call. `out_vtable` may be null only if the caller is probing error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_json(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    match InMemoryProviderState::new(
        envelope,
        target_tables,
        NumericFeatureBufferStore::default(),
    ) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider with target and feature tables.
///
/// `feature_tables_ptr/feature_tables_len` may be null/zero, or a JSON array of
/// `CoordinatorFeatureTable` values. This is the current conformance helper for
/// binding tests that need real observation-level feature data.
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration of the
/// call. `out_vtable` may be null only if the caller is probing error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_features_json(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    feature_tables_ptr: *const u8,
    feature_tables_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let feature_tables =
        match parse_feature_tables(feature_tables_ptr, feature_tables_len, error_out) {
            Ok(feature_tables) => feature_tables,
            Err(status) => return status,
        };
    match InMemoryProviderState::new(envelope, target_tables, feature_tables) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider with typed row-major f64 feature matrices.
///
/// `feature_matrices_ptr/feature_matrices_len` may be null/zero, or a JSON
/// array of `NumericFeatureMatrixF64` values. Unlike
/// `dagmldata_inmemory_provider_new_with_features_json`, this path avoids
/// per-cell `serde_json::Value` parsing for numeric feature values.
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration of the
/// call. `out_vtable` may be null only if the caller is probing error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_f64_features_json(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    feature_matrices_ptr: *const u8,
    feature_matrices_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let feature_store =
        match parse_f64_feature_matrices(feature_matrices_ptr, feature_matrices_len, error_out) {
            Ok(feature_store) => feature_store,
            Err(status) => return status,
        };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider that serves borrowed N-D tensors
/// (RGB images, hyperspectral cubes, ...). The borrowed views are copied into
/// canonical row-major storage during this call; callers keep ownership of all
/// input pointers and may release them after the function returns.
///
/// # Safety
///
/// Non-null byte/tensor pointers must point to readable memory for the duration
/// of the call. `out_vtable` may be null only if the caller is probing error
/// handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_tensor_views(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    tensor_views_ptr: *const DagMlDataBorrowedTensorView,
    tensor_views_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let nd_tensor_store = match parse_borrowed_tensor_views(tensor_views_ptr, tensor_views_len) {
        Ok(store) => store,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match InMemoryProviderState::new_with_tensors(
        envelope,
        target_tables,
        NumericFeatureBufferStore::default(),
        nd_tensor_store,
    ) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider with borrowed C f64 feature matrices.
///
/// The borrowed `DagMlDataFeatureMatrixF64View` descriptors are copied into
/// Rust-owned buffers during this call. Callers keep ownership of all input
/// pointers and may release them after the function returns.
///
/// # Safety
///
/// Non-null byte pointers and matrix pointers must point to readable memory for
/// the duration of the call. `out_vtable` may be null only if the caller is
/// probing error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_f64_feature_views(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    feature_matrices_ptr: *const DagMlDataFeatureMatrixF64View,
    feature_matrices_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let feature_store =
        match parse_f64_feature_matrix_views(feature_matrices_ptr, feature_matrices_len) {
            Ok(feature_store) => feature_store,
            Err(error) => {
                set_display_error(error_out, error);
                return DagMlDataStatusCode::ValidationError;
            }
        };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider with borrowed C column-major f64 feature matrices.
///
/// `DagMlDataFeatureMatrixF64ColumnarView` mirrors the production columnar
/// layout of Arrow/Parquet/NumPy column ndarrays: one f64 slice per feature
/// column, with optional per-column validity bitmaps. The column slices and
/// optional validity masks are copied into Rust-owned buffers during this
/// call, so callers may release them after the function returns and pay no
/// row-major transpose on the hot ingestion path.
///
/// # Safety
///
/// Non-null byte pointers and matrix/column pointers must point to readable
/// memory for the duration of the call. `out_vtable` may be null only if the
/// caller is probing error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_f64_feature_columns(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    feature_matrices_ptr: *const DagMlDataFeatureMatrixF64ColumnarView,
    feature_matrices_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let feature_store =
        match parse_f64_feature_matrix_columnar_views(feature_matrices_ptr, feature_matrices_len) {
            Ok(feature_store) => feature_store,
            Err(error) => {
                set_display_error(error_out, error);
                return DagMlDataStatusCode::ValidationError;
            }
        };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider whose feature buffers are loaded
/// from a deterministic `.n4d` binary file produced by the dag-ml-data file
/// store serializer. Lets a host persist a provider's feature buffers across
/// processes without re-ingesting the source data.
///
/// `path_ptr/path_len` must encode a UTF-8 filesystem path. Loading errors
/// (truncation, bad magic, unsupported version, SHA-256 mismatch) bubble up
/// as `ValidationError` with the error string filled in.
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration of
/// the call. `out_vtable` may be null only if the caller is probing error
/// handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_from_file(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    path_ptr: *const u8,
    path_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if path_ptr.is_null() {
        set_error_message(error_out, "buffer-store path pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let path_bytes = slice::from_raw_parts(path_ptr, path_len);
    let path_str = match std::str::from_utf8(path_bytes) {
        Ok(value) => value,
        Err(error) => {
            set_error_message(
                error_out,
                format!("buffer-store path is not valid utf-8: {error}"),
            );
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let path = std::path::Path::new(path_str);
    let feature_store = match dag_ml_data_core::buffer_file_store::read_store_from_path(path) {
        Ok(store) => store,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Creates a Rust-owned in-memory provider whose feature buffers are loaded
/// from an Apache Arrow IPC file on disk. Only available when the
/// `arrow-ipc` feature is enabled — host bindings opt into the `arrow`
/// dependency by depending on `dag-ml-data-capi` with that feature on.
///
/// `path_ptr/path_len` must encode a UTF-8 filesystem path to an Arrow IPC
/// file. Each top-level `RecordBatch` becomes one feature buffer; its
/// schema must declare `dag_ml_data.feature_set_id` and
/// `dag_ml_data.representation_id` metadata, and expose an
/// `observation_id` Utf8 column. See `dag-ml-data-arrow` for the full
/// mapping contract.
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration of
/// the call. `out_vtable` may be null only if the caller is probing error
/// handling.
#[cfg(feature = "arrow-ipc")]
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_from_arrow_ipc(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    path_ptr: *const u8,
    path_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    if path_ptr.is_null() {
        set_error_message(error_out, "arrow IPC path pointer is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => return status,
    };
    let path_bytes = slice::from_raw_parts(path_ptr, path_len);
    let path_str = match std::str::from_utf8(path_bytes) {
        Ok(value) => value,
        Err(error) => {
            set_error_message(
                error_out,
                format!("arrow IPC path is not valid utf-8: {error}"),
            );
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let path = std::path::Path::new(path_str);
    let feature_store = match dag_ml_data_arrow::read_buffers_from_ipc_path(path) {
        Ok(store) => store,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

pub const DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION: u32 = 1;

/// Vtable a host implements so the provider can pull feature buffers on
/// demand, rather than requiring all bytes up-front in JSON or borrowed C
/// views.
///
/// Lifecycle contract:
///
/// - The host owns the bytes pointed to by `out_view` for the duration of
///   the `fetch_columnar` call only. The provider copies them into
///   Rust-owned buffers before the call returns; the host may free its
///   memory immediately after.
/// - `destroy` is called exactly once per constructor invocation, before
///   the constructor returns (success or failure). The provider's
///   internal guard suppresses any accidental second invocation that a
///   future edit might introduce.
/// - The `user_data` pointer must not be shared across concurrent
///   `dagmldata_inmemory_provider_new_with_buffer_fetcher` calls. Each
///   constructor calls `destroy(user_data)` once; concurrent constructors
///   would therefore call destroy twice with the same pointer, causing
///   host-side double-free / UB.
/// - The host must not populate `error_out` when returning `Ok` — but the
///   provider defensively frees any error string it observes after the
///   callback regardless, to avoid silent leaks if a host violates this.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlDataBufferFetcherVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub fetch_columnar: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            feature_set_id: DagMlDataBytesView,
            content_fingerprint: DagMlDataBytesView,
            out_view: *mut DagMlDataFeatureMatrixF64ColumnarView,
            error_out: *mut DagMlDataString,
        ) -> DagMlDataStatusCode,
    >,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

/// One (feature_set_id, content_fingerprint) pair the fetcher is asked
/// to materialize. The pair lets the host distinguish the same logical
/// feature set across different versions.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlDataBufferFetchRequest {
    pub feature_set_id: DagMlDataBytesView,
    pub content_fingerprint: DagMlDataBytesView,
}

/// Creates a Rust-owned in-memory provider whose feature buffers are
/// produced by a host-supplied fetcher vtable. Each entry in
/// `requests` is passed to the fetcher in order; the returned columnar
/// view is copied into Rust-owned buffers and registered in the
/// provider. The fetcher's `destroy` callback is invoked exactly once
/// before the function returns (whether the constructor succeeds or
/// fails after the first fetch).
///
/// # Safety
///
/// Non-null byte pointers must point to readable memory for the duration
/// of the call. `out_vtable` may be null only if the caller is probing
/// error handling.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_new_with_buffer_fetcher(
    envelope_ptr: *const u8,
    envelope_len: usize,
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    fetcher: DagMlDataBufferFetcherVTable,
    requests_ptr: *const DagMlDataBufferFetchRequest,
    requests_len: usize,
    out_vtable: *mut DagMlDataVTable,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_vtable(out_vtable);
    clear_string(error_out);
    // RAII-style at-most-once guard: turning `Some` into `None` after the
    // first invocation makes a future `destroy_fetcher()` call a silent
    // no-op even if a maintainer accidentally double-fires it on a new
    // error branch. Without this, a host's `destroy` callback could be
    // invoked twice on the same `user_data`, which is host-side UB
    // (typically a double-free).
    let mut destroy_slot = Some(fetcher.destroy);
    let mut destroy_fetcher = || {
        if let Some(destroy) = destroy_slot.take().flatten() {
            destroy(fetcher.user_data);
        }
    };
    if out_vtable.is_null() {
        set_error_message(error_out, "vtable output pointer is null");
        destroy_fetcher();
        return DagMlDataStatusCode::InvalidArgument;
    }
    if envelope_ptr.is_null() {
        set_error_message(error_out, "envelope pointer is null");
        destroy_fetcher();
        return DagMlDataStatusCode::InvalidArgument;
    }
    if fetcher.abi_version != DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION {
        set_error_message(error_out,
            format!(
                "fetcher vtable abi_version {} does not match {DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION}",
                fetcher.abi_version
            ),
        );
        destroy_fetcher();
        return DagMlDataStatusCode::InvalidArgument;
    }
    let Some(fetch_callback) = fetcher.fetch_columnar else {
        set_error_message(error_out, "fetcher vtable fetch_columnar callback is null");
        destroy_fetcher();
        return DagMlDataStatusCode::InvalidArgument;
    };
    if requests_ptr.is_null() && requests_len != 0 {
        set_error_message(
            error_out,
            "fetch requests pointer is null but length is non-zero",
        );
        destroy_fetcher();
        return DagMlDataStatusCode::InvalidArgument;
    }

    let envelope_json = slice::from_raw_parts(envelope_ptr, envelope_len);
    let envelope = match serde_json::from_slice::<CoordinatorDataPlanEnvelope>(envelope_json) {
        Ok(envelope) => envelope,
        Err(error) => {
            set_display_error(error_out, error);
            destroy_fetcher();
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let target_tables = match parse_target_tables(target_tables_ptr, target_tables_len, error_out) {
        Ok(target_tables) => target_tables,
        Err(status) => {
            destroy_fetcher();
            return status;
        }
    };

    let requests: &[DagMlDataBufferFetchRequest] = if requests_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(requests_ptr, requests_len)
    };
    let mut matrices = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let mut view = DagMlDataFeatureMatrixF64ColumnarView {
            feature_set_id: DagMlDataBytesView {
                ptr: std::ptr::null(),
                len: 0,
            },
            representation_id: DagMlDataBytesView {
                ptr: std::ptr::null(),
                len: 0,
            },
            feature_names: std::ptr::null(),
            feature_names_len: 0,
            observation_ids: std::ptr::null(),
            observation_ids_len: 0,
            columns: std::ptr::null(),
            columns_len: 0,
        };
        let mut fetch_error = DagMlDataString::default();
        let status = fetch_callback(
            fetcher.user_data,
            request.feature_set_id,
            request.content_fingerprint,
            &mut view,
            &mut fetch_error,
        );
        // Always consume `fetch_error` regardless of status: a host that
        // populates the error string on a success-status return would
        // otherwise leak that allocation forever. `consume_string_message`
        // safely no-ops on a null/empty string.
        let fetch_message = consume_string_message(fetch_error);
        if status != DagMlDataStatusCode::Ok {
            set_error_message(
                error_out,
                format!(
                    "fetcher rejected request {index}: status {status:?} message {fetch_message}"
                ),
            );
            destroy_fetcher();
            return DagMlDataStatusCode::ValidationError;
        }
        let matrix = match f64_feature_matrix_columnar_view_to_core(view, index) {
            Ok(matrix) => matrix,
            Err(error) => {
                set_error_message(
                    error_out,
                    format!("fetcher returned invalid matrix for request {index}: {error}"),
                );
                destroy_fetcher();
                return DagMlDataStatusCode::ValidationError;
            }
        };
        matrices.push(matrix);
    }
    destroy_fetcher();
    let feature_store = match NumericFeatureBufferStore::from_f64_column_matrices(matrices) {
        Ok(store) => store,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match InMemoryProviderState::new(envelope, target_tables, feature_store) {
        Ok(provider) => {
            *out_vtable = provider_vtable(Box::into_raw(Box::new(provider)).cast::<c_void>());
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Destroys a provider vtable returned by `dagmldata_inmemory_provider_new_json`.
///
/// # Safety
///
/// `vtable` must be null or point to a vtable previously initialized by
/// `dagmldata_inmemory_provider_new_json` and not already destroyed.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_destroy(vtable: *mut DagMlDataVTable) {
    if vtable.is_null() {
        return;
    }
    if let Some(destroy) = (*vtable).destroy {
        destroy((*vtable).user_data);
    }
    *vtable = empty_vtable();
}

/// Returns the provider-owned numeric feature-buffer manifests as JSON.
///
/// The JSON is an array of `NumericFeatureBufferManifest` values. It is a
/// conformance/debug export for bindings that need to verify which typed
/// buffers are loaded before creating views, feature Arrow arrays or tensors.
///
/// # Safety
///
/// `vtable` must point to a live vtable returned by
/// any `dagmldata_inmemory_provider_new*` constructor (JSON, typed f64,
/// borrowed views, columnar borrowed views, or file-backed). Returned
/// strings must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_feature_buffer_manifest_json(
    vtable: *const DagMlDataVTable,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() {
        set_error_message(error_out, "provider vtable or user_data is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    match state
        .provider
        .feature_buffer_manifests()
        .and_then(|manifests| serde_json::to_string(&manifests).map_err(Into::into))
    {
        Ok(json) => {
            set_string(out_json, json);
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Returns feature-buffer bindings for one live materialized data handle.
///
/// Unlike the provider-wide manifest export, this reports only buffers whose
/// representation and observation coverage are compatible with the scoped
/// coordinator relations owned by `data_handle`.
///
/// # Safety
///
/// `vtable` must point to a live vtable returned by
/// any `dagmldata_inmemory_provider_new*` constructor (JSON, typed f64,
/// borrowed views, columnar borrowed views, or file-backed). Returned
/// strings must be released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_data_feature_buffer_manifest_json(
    vtable: *const DagMlDataVTable,
    data_handle: DagMlDataHandle,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() {
        set_error_message(error_out, "provider vtable or user_data is null");
        return DagMlDataStatusCode::InvalidArgument;
    }

    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    match state
        .provider
        .data_feature_buffer_bindings(data_handle)
        .and_then(|bindings| serde_json::to_string(&bindings).map_err(Into::into))
    {
        Ok(json) => {
            set_string(out_json, json);
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

#[derive(Debug, Deserialize)]
struct NdTensorExportSelector {
    tensor_id: String,
    #[serde(default)]
    source_id: Option<String>,
}

/// Returns the provider-wide N-D tensor manifests as JSON (no payload bytes).
///
/// # Safety
///
/// `vtable` must point to a live provider vtable; returned strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_nd_tensor_manifest_json(
    vtable: *const DagMlDataVTable,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() {
        set_error_message(error_out, "provider vtable or user_data is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    match state
        .provider
        .nd_tensor_manifests()
        .and_then(|manifests| serde_json::to_string(&manifests).map_err(Into::into))
    {
        Ok(json) => {
            set_string(out_json, json);
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Returns the N-D tensor bindings for one live materialized data handle as JSON.
///
/// # Safety
///
/// `vtable` must point to a live provider vtable; returned strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_data_nd_tensor_manifest_json(
    vtable: *const DagMlDataVTable,
    data_handle: DagMlDataHandle,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() {
        set_error_message(error_out, "provider vtable or user_data is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    match state
        .provider
        .data_nd_tensor_bindings(data_handle)
        .and_then(|bindings| serde_json::to_string(&bindings).map_err(Into::into))
    {
        Ok(json) => {
            set_string(out_json, json);
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Exports a view-filtered, contiguous row-major N-D tensor as an owned
/// [`DagMlDataOwnedTensor`]. The selector JSON is `{ tensor_id, source_id? }`;
/// axis 0 is gathered in the view's relation order.
///
/// # Safety
///
/// `vtable` must point to a live provider vtable; `selector_json.ptr` must point
/// to `selector_json.len` readable bytes; `out_tensor` must be non-null. The
/// returned tensor must be released with `dagmldata_nd_tensor_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_nd_tensor_export_json(
    vtable: *const DagMlDataVTable,
    view: DagMlDataHandle,
    selector_json: DagMlDataBytesView,
    out_tensor: *mut DagMlDataOwnedTensor,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(error_out);
    if !out_tensor.is_null() {
        *out_tensor = DagMlDataOwnedTensor::default();
    }
    if vtable.is_null()
        || (*vtable).user_data.is_null()
        || selector_json.ptr.is_null()
        || out_tensor.is_null()
    {
        set_error_message(
            error_out,
            "provider vtable, user_data, selector or out_tensor pointer is null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    let selector_bytes = slice::from_raw_parts(selector_json.ptr, selector_json.len);
    let selector = match serde_json::from_slice::<NdTensorExportSelector>(selector_bytes) {
        Ok(selector) => selector,
        Err(error) => {
            set_display_error(error_out, error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let source_id = match selector.source_id.as_deref() {
        Some(value) => match dag_ml_data_core::SourceId::new(value) {
            Ok(id) => Some(id),
            Err(error) => {
                set_display_error(error_out, error);
                return DagMlDataStatusCode::ValidationError;
            }
        },
        None => None,
    };
    match state
        .provider
        .nd_tensor_block(view, &selector.tensor_id, source_id.as_ref())
    {
        Ok(block) => {
            *out_tensor = owned_tensor_from_block(block);
            DagMlDataStatusCode::Ok
        }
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

/// Builds a JSON row-major tensor from feature buffers owned by the Rust
/// in-memory provider.
///
/// The selector JSON shape is `{ feature_set_id, policy? }` for a single
/// provider feature table, or `{ fusion, policy? }` where `fusion` is a feature
/// fusion selector accepted by the provider. The output JSON is a
/// `NumericTensorBlock`.
///
/// # Safety
///
/// `vtable` must point to a live vtable returned by
/// any `dagmldata_inmemory_provider_new*` constructor; `selector_json.ptr`
/// must point to `selector_json.len` readable bytes. Returned strings must be
/// released with `dagmldata_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_feature_collation_json(
    vtable: *const DagMlDataVTable,
    view: DagMlDataHandle,
    selector_json: DagMlDataBytesView,
    out_json: *mut DagMlDataString,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_string(out_json);
    clear_string(error_out);
    if vtable.is_null() || (*vtable).user_data.is_null() || selector_json.ptr.is_null() {
        set_error_message(
            error_out,
            "provider vtable, user_data or selector pointer is null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }

    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    let selector = slice::from_raw_parts(selector_json.ptr, selector_json.len);
    match serde_json::from_slice::<ProviderFeatureCollationRequest>(selector) {
        Ok(request) => match state
            .provider
            .feature_collation_block(view, &request)
            .and_then(|block| collate_feature_block(&block, &request.policy))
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
        },
        Err(error) => {
            set_display_error(error_out, error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

/// Builds an owned row-major f64 tensor from feature buffers owned by the Rust
/// in-memory provider.
///
/// The selector JSON shape is `{ feature_set_id, policy? }` for a single
/// provider feature table, or `{ fusion, policy? }` where `fusion` is a feature
/// fusion selector accepted by the provider. The returned tensor must be
/// released with `dagmldata_tensor_f64_free`.
///
/// # Safety
///
/// `vtable` must point to a live vtable returned by
/// any `dagmldata_inmemory_provider_new*` constructor; `selector_json.ptr`
/// must point to `selector_json.len` readable bytes. `out_tensor` must point to
/// writable memory for one `DagMlDataTensorF64`. `error_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_feature_collation_tensor_f64_json(
    vtable: *const DagMlDataVTable,
    view: DagMlDataHandle,
    selector_json: DagMlDataBytesView,
    out_tensor: *mut DagMlDataTensorF64,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_tensor(out_tensor);
    clear_string(error_out);
    if vtable.is_null()
        || (*vtable).user_data.is_null()
        || selector_json.ptr.is_null()
        || out_tensor.is_null()
    {
        set_error_message(
            error_out,
            "provider vtable, user_data, selector pointer or tensor output is null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }

    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    let selector = slice::from_raw_parts(selector_json.ptr, selector_json.len);
    match serde_json::from_slice::<ProviderFeatureCollationRequest>(selector) {
        Ok(request) => match state
            .provider
            .feature_collation_block(view, &request)
            .and_then(|block| collate_feature_block(&block, &request.policy))
        {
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

/// Builds an owned row-major f32 tensor from feature buffers owned by the Rust
/// in-memory provider.
///
/// The selector JSON shape matches the f64 entry point. The collation kernel
/// runs in f64 and each value is cast to f32 at the ABI boundary; the call is
/// rejected with `ValidationError` if any padded value, finite input or padding
/// fallback does not round-trip into a finite f32. The returned tensor must be
/// released with `dagmldata_tensor_f32_free`.
///
/// # Safety
///
/// `vtable` must point to a live vtable returned by
/// any `dagmldata_inmemory_provider_new*` constructor; `selector_json.ptr`
/// must point to `selector_json.len` readable bytes. `out_tensor` must point to
/// writable memory for one `DagMlDataTensorF32`. `error_out` may be null.
#[no_mangle]
pub unsafe extern "C" fn dagmldata_inmemory_provider_feature_collation_tensor_f32_json(
    vtable: *const DagMlDataVTable,
    view: DagMlDataHandle,
    selector_json: DagMlDataBytesView,
    out_tensor: *mut DagMlDataTensorF32,
    error_out: *mut DagMlDataString,
) -> DagMlDataStatusCode {
    clear_tensor_f32(out_tensor);
    clear_string(error_out);
    if vtable.is_null()
        || (*vtable).user_data.is_null()
        || selector_json.ptr.is_null()
        || out_tensor.is_null()
    {
        set_error_message(
            error_out,
            "provider vtable, user_data, selector pointer or tensor output is null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }

    let state = &*((*vtable).user_data.cast::<InMemoryProviderState>());
    let selector = slice::from_raw_parts(selector_json.ptr, selector_json.len);
    match serde_json::from_slice::<ProviderFeatureCollationRequest>(selector) {
        Ok(request) => match state
            .provider
            .feature_collation_block(view, &request)
            .and_then(|block| collate_feature_block(&block, &request.policy))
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

unsafe fn clear_string(out: *mut DagMlDataString) {
    if !out.is_null() {
        *out = DagMlDataString::default();
    }
}

unsafe fn clear_tensor(out: *mut DagMlDataTensorF64) {
    if !out.is_null() {
        *out = DagMlDataTensorF64::default();
    }
}

unsafe fn clear_tensor_f32(out: *mut DagMlDataTensorF32) {
    if !out.is_null() {
        *out = DagMlDataTensorF32::default();
    }
}

unsafe fn clear_arrow_array(out: *mut *mut ArrowArray) {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
}

unsafe fn clear_arrow_schema(out: *mut *mut ArrowSchema) {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
}

unsafe fn clear_vtable(out: *mut DagMlDataVTable) {
    if !out.is_null() {
        *out = empty_vtable();
    }
}

unsafe fn set_string(out: *mut DagMlDataString, value: impl Into<String>) {
    if out.is_null() {
        return;
    }
    *out = owned_string(value);
}

/// Numeric ADR-11 code for generic C ABI boundary/argument errors that do not
/// originate from a `DataError` (null pointers, malformed UTF-8): validation
/// category (0), reserved C-ABI code id `0xFFFF`.
const C_ABI_ARGUMENT_ERROR_CODE: u32 = 0x0000_FFFF;

/// Build a structured descriptor for a plain boundary `message`, so the
/// thread-local last-error stays valid JSON and carries a stable taxonomy.
fn c_abi_argument_descriptor(message: &str) -> String {
    serde_json::json!({
        "category": "validation",
        "code": "c_abi_argument",
        "severity": "error",
        "message": message,
        "remediation_hint": "Pass valid, non-null arguments that satisfy the C ABI contract.",
        "context": {"detail": message},
    })
    .to_string()
}

/// Record a plain boundary error: update the thread-local last-error with a
/// generic descriptor and write the message to `out`. The thread-local is
/// updated even when `out` is null so `dagmldata_last_error_*` stay accurate.
unsafe fn set_error_message(out: *mut DagMlDataString, message: impl Into<String>) {
    let message = message.into();
    store_last_error(
        &c_abi_argument_descriptor(&message),
        C_ABI_ARGUMENT_ERROR_CODE,
    );
    set_string(out, message);
}

/// Record a boundary error in the thread-local last-error for handle-based entry
/// points that have no `error_out` and signal failure only via the status code,
/// so `dagmldata_last_error_*` stay consistent with the returned status.
fn record_arg_error(message: &str) {
    store_last_error(
        &c_abi_argument_descriptor(message),
        C_ABI_ARGUMENT_ERROR_CODE,
    );
}

/// Record the true per-variant descriptor of a `DataError` in the thread-local
/// last-error, for status-code-only paths (e.g. provider vtable callbacks) that
/// would otherwise discard the error.
fn record_data_error(error: &DataError) {
    let payload = error
        .descriptor_json()
        .unwrap_or_else(|_| error.to_string());
    store_last_error(&payload, error.error_code());
}

/// Emit a `DataError` to `error_out` (and the thread-local) with its true
/// per-variant taxonomy, returning the `ValidationError` status. Used by parse
/// helpers that own their own error reporting.
unsafe fn data_error_status(
    error_out: *mut DagMlDataString,
    error: DataError,
) -> DagMlDataStatusCode {
    set_display_error(error_out, error);
    DagMlDataStatusCode::ValidationError
}

/// Errors that can be lowered into a stable ADR-11 `DataError` descriptor at the
/// C ABI boundary. Both the core `DataError` and the raw `serde_json::Error`
/// produced by top-level payload parsing implement this, so every C ABI callsite
/// emits the true per-variant taxonomy instead of a hardcoded category/code.
trait IntoDataError {
    fn into_data_error(self) -> DataError;
}

impl IntoDataError for DataError {
    fn into_data_error(self) -> DataError {
        self
    }
}

impl IntoDataError for serde_json::Error {
    fn into_data_error(self) -> DataError {
        DataError::Serialization(self)
    }
}

/// Write a structured ADR-11 descriptor for `error` into `out`. The descriptor
/// carries the real category/code/severity/remediation_hint/context of the
/// underlying `DataError` variant.
unsafe fn set_display_error(out: *mut DagMlDataString, error: impl IntoDataError) {
    let error = error.into_data_error();
    let payload = error
        .descriptor_json()
        .unwrap_or_else(|_| error.to_string());
    store_last_error(&payload, error.error_code());
    set_string(out, payload);
}

/// Read a `DagMlDataString` produced by some other function (typically a
/// host callback), copy it into an owned Rust `String` and free the
/// original. Returns `"<empty>"` for a null pointer so error formatters
/// always have something to print.
unsafe fn consume_string_message(value: DagMlDataString) -> String {
    if value.ptr.is_null() || value.len == 0 {
        return "<empty>".to_string();
    }
    let bytes = slice::from_raw_parts(value.ptr.cast::<u8>(), value.len);
    let message = String::from_utf8_lossy(bytes).into_owned();
    dagmldata_string_free(value);
    message
}

fn owned_string(value: impl Into<String>) -> DagMlDataString {
    let sanitized = value.into().replace('\0', "\\0");
    let c_string = CString::new(sanitized).expect("nul bytes were sanitized");
    let len = c_string.as_bytes().len();
    DagMlDataString {
        ptr: c_string.into_raw(),
        len,
    }
}

fn tensor_to_c(tensor: NumericTensorBlock) -> DagMlDataTensorF64 {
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

fn tensor_to_c_f32(tensor: NumericTensorBlock) -> dag_ml_data_core::Result<DagMlDataTensorF32> {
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

fn owned_tensor_from_block(block: NdTensorBlock) -> DagMlDataOwnedTensor {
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
struct CoordinatorTargetArrowRequest {
    envelope: CoordinatorDataPlanEnvelope,
    materialization_request: CoordinatorDataMaterializationRequest,
    view: DataView,
    target_table: CoordinatorTargetTable,
    #[serde(default = "default_owner_controller")]
    owner_controller: String,
}

#[derive(Debug, Deserialize)]
struct CoordinatorMultiTargetArrowRequest {
    envelope: CoordinatorDataPlanEnvelope,
    materialization_request: CoordinatorDataMaterializationRequest,
    view: DataView,
    target_tables: Vec<CoordinatorTargetTable>,
    #[serde(default = "default_owner_controller")]
    owner_controller: String,
}

#[derive(Debug, Deserialize)]
struct CoordinatorFeatureArrowRequest {
    envelope: CoordinatorDataPlanEnvelope,
    materialization_request: CoordinatorDataMaterializationRequest,
    view: DataView,
    feature_table: CoordinatorFeatureTable,
    #[serde(default = "default_owner_controller")]
    owner_controller: String,
}

#[derive(Debug, Deserialize)]
struct CoordinatorFeatureFusionArrowRequest {
    feature_set_id: String,
    sources: Vec<SourceFeatureBlock>,
    alignment: SampleAlignmentPlan,
    #[serde(default)]
    source_layout: Option<FeatureFusionSourceLayout>,
    #[serde(default)]
    policy: FeatureFusionPolicy,
}

/// C-ABI-side provider state: the modality-neutral [`InMemoryProvider`] plus a
/// borrowed pointer to a host-owned `InMemoryFittedAdapterStore`.
///
/// The provider itself is `Send + Sync`; the borrowed store pointer is read only
/// under the `Mutex` guard, so concurrent attach/detach from multiple host
/// threads never races the materialize path. The host must keep the store alive
/// while attached and clear the attachment (attach a null handle) before
/// destroying it.
struct InMemoryProviderState {
    provider: InMemoryProvider,
    fitted_adapter_store: std::sync::Mutex<*const InMemoryFittedAdapterStore>,
}

// SAFETY: the only field that is not already `Send + Sync` is the raw
// fitted-adapter store pointer, which is dereferenced only under the `Mutex`
// guard; `InMemoryFittedAdapterStore` is itself `Send + Sync`. The host
// serializes vtable calls per the C ABI contract.
unsafe impl Send for InMemoryProviderState {}
unsafe impl Sync for InMemoryProviderState {}

impl InMemoryProviderState {
    fn new(
        envelope: CoordinatorDataPlanEnvelope,
        target_tables: BTreeMap<TargetId, CoordinatorTargetTable>,
        feature_store: NumericFeatureBufferStore,
    ) -> dag_ml_data_core::Result<Self> {
        Ok(Self {
            provider: InMemoryProvider::new(envelope, target_tables, feature_store)?,
            fitted_adapter_store: std::sync::Mutex::new(std::ptr::null()),
        })
    }

    fn new_with_tensors(
        envelope: CoordinatorDataPlanEnvelope,
        target_tables: BTreeMap<TargetId, CoordinatorTargetTable>,
        feature_store: NumericFeatureBufferStore,
        nd_tensor_store: NdTensorStore,
    ) -> dag_ml_data_core::Result<Self> {
        Ok(Self {
            provider: InMemoryProvider::new_with_tensors(
                envelope,
                target_tables,
                feature_store,
                nd_tensor_store,
            )?,
            fitted_adapter_store: std::sync::Mutex::new(std::ptr::null()),
        })
    }
}

#[derive(Debug, Deserialize)]
struct CoordinatorFeatureCollationJsonRequest {
    feature_block: CoordinatorFeatureBlock,
    #[serde(default)]
    policy: CollationPolicy,
}

unsafe fn parse_target_tables(
    target_tables_ptr: *const u8,
    target_tables_len: usize,
    error_out: *mut DagMlDataString,
) -> Result<BTreeMap<TargetId, CoordinatorTargetTable>, DagMlDataStatusCode> {
    if target_tables_ptr.is_null() {
        if target_tables_len != 0 {
            // Inconsistent (null pointer, non-zero length) is a caller/ABI
            // contract violation, not a data-contract failure.
            set_error_message(
                error_out,
                "target tables pointer is null but length is non-zero",
            );
            return Err(DagMlDataStatusCode::InvalidArgument);
        }
        return Ok(BTreeMap::new());
    }
    if target_tables_len == 0 {
        return Ok(BTreeMap::new());
    }
    let json = slice::from_raw_parts(target_tables_ptr, target_tables_len);
    // Malformed JSON is an ADR-11 compatibility/serialization_error, not a data
    // contract validation error.
    let tables = serde_json::from_slice::<Vec<CoordinatorTargetTable>>(json)
        .map_err(|error| data_error_status(error_out, DataError::Serialization(error)))?;
    let mut by_target = BTreeMap::new();
    for table in tables {
        table
            .validate()
            .map_err(|error| data_error_status(error_out, error))?;
        let target_id = table.target_id.clone();
        if by_target.insert(target_id.clone(), table).is_some() {
            return Err(data_error_status(
                error_out,
                DataError::Validation(format!("duplicate target table `{target_id}`")),
            ));
        }
    }
    Ok(by_target)
}

unsafe fn parse_feature_tables(
    feature_tables_ptr: *const u8,
    feature_tables_len: usize,
    error_out: *mut DagMlDataString,
) -> Result<NumericFeatureBufferStore, DagMlDataStatusCode> {
    if feature_tables_ptr.is_null() {
        if feature_tables_len != 0 {
            set_error_message(
                error_out,
                "feature tables pointer is null but length is non-zero",
            );
            return Err(DagMlDataStatusCode::InvalidArgument);
        }
        return Ok(NumericFeatureBufferStore::default());
    }
    if feature_tables_len == 0 {
        return Ok(NumericFeatureBufferStore::default());
    }
    let json = slice::from_raw_parts(feature_tables_ptr, feature_tables_len);
    let tables = serde_json::from_slice::<Vec<CoordinatorFeatureTable>>(json)
        .map_err(|error| data_error_status(error_out, DataError::Serialization(error)))?;
    NumericFeatureBufferStore::from_feature_tables(tables)
        .map_err(|error| data_error_status(error_out, error))
}

unsafe fn parse_f64_feature_matrices(
    feature_matrices_ptr: *const u8,
    feature_matrices_len: usize,
    error_out: *mut DagMlDataString,
) -> Result<NumericFeatureBufferStore, DagMlDataStatusCode> {
    if feature_matrices_ptr.is_null() {
        if feature_matrices_len != 0 {
            set_error_message(
                error_out,
                "f64 feature matrices pointer is null but length is non-zero",
            );
            return Err(DagMlDataStatusCode::InvalidArgument);
        }
        return Ok(NumericFeatureBufferStore::default());
    }
    if feature_matrices_len == 0 {
        return Ok(NumericFeatureBufferStore::default());
    }
    let json = slice::from_raw_parts(feature_matrices_ptr, feature_matrices_len);
    let matrices = serde_json::from_slice::<Vec<NumericFeatureMatrixF64>>(json)
        .map_err(|error| data_error_status(error_out, DataError::Serialization(error)))?;
    NumericFeatureBufferStore::from_f64_matrices(matrices)
        .map_err(|error| data_error_status(error_out, error))
}

unsafe fn parse_f64_feature_matrix_views(
    feature_matrices_ptr: *const DagMlDataFeatureMatrixF64View,
    feature_matrices_len: usize,
) -> dag_ml_data_core::Result<NumericFeatureBufferStore> {
    if feature_matrices_ptr.is_null() {
        if feature_matrices_len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(
                "f64 feature matrix views pointer is null".to_string(),
            ));
        }
        return Ok(NumericFeatureBufferStore::default());
    }
    if feature_matrices_len == 0 {
        return Ok(NumericFeatureBufferStore::default());
    }
    let views = slice::from_raw_parts(feature_matrices_ptr, feature_matrices_len);
    let matrices = views
        .iter()
        .enumerate()
        .map(|(idx, view)| f64_feature_matrix_view_to_core(*view, idx))
        .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    NumericFeatureBufferStore::from_f64_matrices(matrices)
}

unsafe fn parse_borrowed_tensor_views(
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

unsafe fn f64_feature_matrix_view_to_core(
    view: DagMlDataFeatureMatrixF64View,
    index: usize,
) -> dag_ml_data_core::Result<NumericFeatureMatrixF64> {
    let feature_set_id = bytes_view_to_string(
        view.feature_set_id,
        &format!("f64 feature matrix view {index} feature_set_id"),
    )?;
    let representation = bytes_view_to_string(
        view.representation_id,
        &format!("f64 feature matrix view {index} representation_id"),
    )?;
    let representation_id = RepresentationId::new(&representation)?;
    let feature_names = bytes_view_array_to_strings(
        view.feature_names,
        view.feature_names_len,
        &format!("f64 feature matrix view {index} feature_names"),
    )?;
    let observation_ids = bytes_view_array_to_strings(
        view.observation_ids,
        view.observation_ids_len,
        &format!("f64 feature matrix view {index} observation_ids"),
    )?
    .into_iter()
    .map(|observation_id| ObservationId::new(&observation_id))
    .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    let values = f64_view_to_vec(
        view.values,
        view.values_len,
        &format!("f64 feature matrix view {index} values"),
    )?;
    let validity_mask = u8_validity_mask_to_vec(
        view.validity_mask,
        view.validity_mask_len,
        &format!("f64 feature matrix view {index} validity_mask"),
    )?;
    Ok(NumericFeatureMatrixF64 {
        feature_set_id,
        representation_id,
        feature_names,
        observation_ids,
        values,
        validity_mask,
    })
}

unsafe fn parse_f64_feature_matrix_columnar_views(
    feature_matrices_ptr: *const DagMlDataFeatureMatrixF64ColumnarView,
    feature_matrices_len: usize,
) -> dag_ml_data_core::Result<NumericFeatureBufferStore> {
    if feature_matrices_ptr.is_null() {
        if feature_matrices_len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(
                "f64 columnar feature matrix views pointer is null".to_string(),
            ));
        }
        return Ok(NumericFeatureBufferStore::default());
    }
    if feature_matrices_len == 0 {
        return Ok(NumericFeatureBufferStore::default());
    }
    let views = slice::from_raw_parts(feature_matrices_ptr, feature_matrices_len);
    let matrices = views
        .iter()
        .enumerate()
        .map(|(idx, view)| f64_feature_matrix_columnar_view_to_core(*view, idx))
        .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    NumericFeatureBufferStore::from_f64_column_matrices(matrices)
}

unsafe fn f64_feature_matrix_columnar_view_to_core(
    view: DagMlDataFeatureMatrixF64ColumnarView,
    index: usize,
) -> dag_ml_data_core::Result<NumericFeatureMatrixF64Columnar> {
    let feature_set_id = bytes_view_to_string(
        view.feature_set_id,
        &format!("f64 columnar feature matrix view {index} feature_set_id"),
    )?;
    let representation = bytes_view_to_string(
        view.representation_id,
        &format!("f64 columnar feature matrix view {index} representation_id"),
    )?;
    let representation_id = RepresentationId::new(&representation)?;
    let feature_names = bytes_view_array_to_strings(
        view.feature_names,
        view.feature_names_len,
        &format!("f64 columnar feature matrix view {index} feature_names"),
    )?;
    let observation_ids = bytes_view_array_to_strings(
        view.observation_ids,
        view.observation_ids_len,
        &format!("f64 columnar feature matrix view {index} observation_ids"),
    )?
    .into_iter()
    .map(|observation_id| ObservationId::new(&observation_id))
    .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    let (columns, validity_masks) = f64_column_views_to_vecs(
        view.columns,
        view.columns_len,
        &format!("f64 columnar feature matrix view {index}"),
    )?;
    Ok(NumericFeatureMatrixF64Columnar {
        feature_set_id,
        representation_id,
        feature_names,
        observation_ids,
        columns,
        validity_masks,
    })
}

type ColumnarParseOutput = (Vec<Vec<f64>>, Option<Vec<Vec<bool>>>);

unsafe fn f64_column_views_to_vecs(
    columns_ptr: *const DagMlDataF64ColumnView,
    columns_len: usize,
    label: &str,
) -> dag_ml_data_core::Result<ColumnarParseOutput> {
    if columns_ptr.is_null() {
        if columns_len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} columns pointer is null"
            )));
        }
        return Ok((Vec::new(), None));
    }
    let column_views = slice::from_raw_parts(columns_ptr, columns_len);
    let mut columns = Vec::with_capacity(columns_len);
    let mut masks = Vec::with_capacity(columns_len);
    let mut any_mask = false;
    for (idx, column) in column_views.iter().enumerate() {
        let values = f64_view_to_vec(
            column.values,
            column.values_len,
            &format!("{label} column {idx} values"),
        )?;
        columns.push(values);
        let mask = u8_validity_mask_to_vec(
            column.validity_mask,
            column.validity_mask_len,
            &format!("{label} column {idx} validity_mask"),
        )?;
        if let Some(mask) = mask {
            any_mask = true;
            masks.push(mask);
        } else {
            masks.push(Vec::new());
        }
    }
    if any_mask {
        for (idx, (mask, column)) in masks.iter().zip(columns.iter()).enumerate() {
            if mask.is_empty() {
                return Err(dag_ml_data_core::DataError::Validation(format!(
                    "{label} column {idx} validity_mask is missing but other columns supply one; \
                     either all columns must supply a validity_mask or none"
                )));
            }
            if mask.len() != column.len() {
                return Err(dag_ml_data_core::DataError::Validation(format!(
                    "{label} column {idx} validity_mask has {} values for {} rows",
                    mask.len(),
                    column.len()
                )));
            }
        }
        Ok((columns, Some(masks)))
    } else {
        Ok((columns, None))
    }
}

unsafe fn bytes_view_to_string(
    view: DagMlDataBytesView,
    label: &str,
) -> dag_ml_data_core::Result<String> {
    if view.ptr.is_null() {
        return Err(dag_ml_data_core::DataError::Validation(format!(
            "{label} pointer is null"
        )));
    }
    let bytes = slice::from_raw_parts(view.ptr, view.len);
    std::str::from_utf8(bytes)
        .map(str::to_string)
        .map_err(|error| {
            dag_ml_data_core::DataError::Validation(format!("{label} is not valid UTF-8: {error}"))
        })
}

unsafe fn bytes_view_array_to_strings(
    ptr: *const DagMlDataBytesView,
    len: usize,
    label: &str,
) -> dag_ml_data_core::Result<Vec<String>> {
    if ptr.is_null() {
        if len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} pointer is null"
            )));
        }
        return Ok(Vec::new());
    }
    slice::from_raw_parts(ptr, len)
        .iter()
        .enumerate()
        .map(|(idx, view)| bytes_view_to_string(*view, &format!("{label}[{idx}]")))
        .collect()
}

unsafe fn f64_view_to_vec(
    ptr: *const f64,
    len: usize,
    label: &str,
) -> dag_ml_data_core::Result<Vec<f64>> {
    if ptr.is_null() {
        if len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} pointer is null"
            )));
        }
        return Ok(Vec::new());
    }
    Ok(slice::from_raw_parts(ptr, len).to_vec())
}

unsafe fn u8_validity_mask_to_vec(
    ptr: *const u8,
    len: usize,
    label: &str,
) -> dag_ml_data_core::Result<Option<Vec<bool>>> {
    if ptr.is_null() {
        if len != 0 {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "{label} pointer is null"
            )));
        }
        return Ok(None);
    }
    if len == 0 {
        return Ok(None);
    }
    slice::from_raw_parts(ptr, len)
        .iter()
        .enumerate()
        .map(|(idx, value)| match *value {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(dag_ml_data_core::DataError::Validation(format!(
                "{label}[{idx}] must be 0 or 1"
            ))),
        })
        .collect::<dag_ml_data_core::Result<Vec<_>>>()
        .map(Some)
}

fn provider_vtable(user_data: *mut c_void) -> DagMlDataVTable {
    DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data,
        materialize: Some(provider_materialize),
        make_view: Some(provider_make_view),
        view_identity: Some(provider_view_identity),
        target_arrow: Some(provider_target_arrow),
        feature_arrow: Some(provider_feature_arrow),
        release: Some(provider_release),
        destroy: Some(provider_destroy),
    }
}

fn empty_vtable() -> DagMlDataVTable {
    DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data: std::ptr::null_mut(),
        materialize: None,
        make_view: None,
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: None,
        destroy: None,
    }
}

unsafe extern "C" fn provider_materialize(
    user_data: *mut c_void,
    _dataset: DagMlDataHandle,
    request_json: DagMlDataBytesView,
    out_handle: *mut DagMlDataHandle,
) -> DagMlDataStatusCode {
    if user_data.is_null() || out_handle.is_null() || request_json.ptr.is_null() {
        record_arg_error("provider materialize: user_data, out_handle or request json is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    *out_handle = 0;
    let state = &*(user_data.cast::<InMemoryProviderState>());
    let request = match serde_json::from_slice::<CoordinatorDataMaterializationRequest>(
        slice::from_raw_parts(request_json.ptr, request_json.len),
    ) {
        Ok(request) => request,
        Err(error) => {
            record_data_error(&DataError::Serialization(error));
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match state.provider.materialize(&request) {
        Ok(record) => {
            *out_handle = record.handle.handle;
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            record_data_error(&error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

unsafe extern "C" fn provider_make_view(
    user_data: *mut c_void,
    data: DagMlDataHandle,
    selector_json: DagMlDataBytesView,
    out_view: *mut DagMlDataHandle,
) -> DagMlDataStatusCode {
    if user_data.is_null() || out_view.is_null() || selector_json.ptr.is_null() {
        record_arg_error("provider make_view: user_data, out_view or selector json is null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    *out_view = 0;
    let state = &*(user_data.cast::<InMemoryProviderState>());
    let view = match serde_json::from_slice::<DataView>(slice::from_raw_parts(
        selector_json.ptr,
        selector_json.len,
    )) {
        Ok(view) => view,
        Err(error) => {
            record_data_error(&DataError::Serialization(error));
            return DagMlDataStatusCode::ValidationError;
        }
    };
    match state.provider.make_view(data, &view) {
        Ok(record) => {
            *out_view = record.handle.handle;
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            record_data_error(&error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

unsafe extern "C" fn provider_view_identity(
    user_data: *mut c_void,
    view: DagMlDataHandle,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    if user_data.is_null() || out_arrow_array.is_null() || out_arrow_schema.is_null() {
        record_arg_error("provider view_identity: user_data or arrow out pointers are null");
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*(user_data.cast::<InMemoryProviderState>());
    match state
        .provider
        .view_identity(view)
        .and_then(|relations| build_identity_relations_arrow(&relations))
    {
        Ok((array, schema)) => {
            *out_arrow_array = Box::into_raw(Box::new(array));
            *out_arrow_schema = Box::into_raw(Box::new(schema));
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            record_data_error(&error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

unsafe extern "C" fn provider_target_arrow(
    user_data: *mut c_void,
    view: DagMlDataHandle,
    target_name: DagMlDataBytesView,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    if user_data.is_null()
        || target_name.ptr.is_null()
        || out_arrow_array.is_null()
        || out_arrow_schema.is_null()
    {
        record_arg_error(
            "provider target_arrow: user_data, target_name or arrow out pointers are null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*(user_data.cast::<InMemoryProviderState>());
    let target_name =
        match std::str::from_utf8(slice::from_raw_parts(target_name.ptr, target_name.len)) {
            Ok(target_name) => target_name,
            Err(_) => {
                record_arg_error("provider target_arrow: target_name is not valid UTF-8");
                return DagMlDataStatusCode::ValidationError;
            }
        };
    let target_id = match TargetId::new(target_name) {
        Ok(target_id) => target_id,
        Err(error) => {
            record_data_error(&error);
            return DagMlDataStatusCode::ValidationError;
        }
    };
    // A valid-but-absent target id is reported by `target_block` as a semantic
    // data-validation failure, not a C ABI boundary/argument error.
    match state
        .provider
        .target_block(view, &target_id)
        .and_then(|target| build_target_arrow(&target))
    {
        Ok((array, schema)) => {
            *out_arrow_array = Box::into_raw(Box::new(array));
            *out_arrow_schema = Box::into_raw(Box::new(schema));
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            record_data_error(&error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

unsafe extern "C" fn provider_feature_arrow(
    user_data: *mut c_void,
    view: DagMlDataHandle,
    feature_set_name: DagMlDataBytesView,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
) -> DagMlDataStatusCode {
    clear_arrow_array(out_arrow_array);
    clear_arrow_schema(out_arrow_schema);
    if user_data.is_null()
        || feature_set_name.ptr.is_null()
        || out_arrow_array.is_null()
        || out_arrow_schema.is_null()
    {
        record_arg_error(
            "provider feature_arrow: user_data, feature_set_name or arrow out pointers are null",
        );
        return DagMlDataStatusCode::InvalidArgument;
    }
    let state = &*(user_data.cast::<InMemoryProviderState>());
    let feature_set_name = match std::str::from_utf8(slice::from_raw_parts(
        feature_set_name.ptr,
        feature_set_name.len,
    )) {
        Ok(feature_set_name) => feature_set_name,
        Err(_) => {
            record_arg_error("provider feature_arrow: feature_set_name is not valid UTF-8");
            return DagMlDataStatusCode::ValidationError;
        }
    };
    let result = if feature_set_name.trim_start().starts_with('{') {
        serde_json::from_str::<ProviderFeatureFusionSelector>(feature_set_name)
            .map_err(DataError::Serialization)
            .and_then(|selector| state.provider.feature_fusion_block(view, &selector))
            .and_then(|features| build_feature_arrow(&features))
    } else {
        if feature_set_name.trim().is_empty() {
            record_arg_error("provider feature_arrow: feature_set_name is empty");
            return DagMlDataStatusCode::ValidationError;
        }
        state
            .provider
            .feature_block(view, feature_set_name)
            .and_then(|features| build_feature_arrow(&features))
    };
    match result {
        Ok((array, schema)) => {
            *out_arrow_array = Box::into_raw(Box::new(array));
            *out_arrow_schema = Box::into_raw(Box::new(schema));
            DagMlDataStatusCode::Ok
        }
        Err(error) => {
            record_data_error(&error);
            DagMlDataStatusCode::ValidationError
        }
    }
}

unsafe extern "C" fn provider_release(user_data: *mut c_void, handle: DagMlDataHandle) {
    if user_data.is_null() {
        return;
    }
    let state = &*(user_data.cast::<InMemoryProviderState>());
    state.provider.release(handle);
}

unsafe extern "C" fn provider_destroy(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    drop(Box::from_raw(user_data.cast::<InMemoryProviderState>()));
}

#[allow(dead_code)]
struct StringArrayPrivate {
    validity: Option<Vec<u8>>,
    offsets: Vec<i32>,
    values: Vec<u8>,
    buffers: Box<[*const c_void]>,
}

#[allow(dead_code)]
struct BoolArrayPrivate {
    values: Vec<u8>,
    buffers: Box<[*const c_void]>,
}

#[allow(dead_code)]
struct F64ArrayPrivate {
    validity: Option<Vec<u8>>,
    values: Vec<f64>,
    buffers: Box<[*const c_void]>,
}

struct StructArrayPrivate {
    children: Box<[*mut ArrowArray]>,
    buffers: Box<[*const c_void]>,
}

#[allow(dead_code)]
struct SchemaPrivate {
    format: CString,
    name: CString,
    metadata: Option<CString>,
    children: Box<[*mut ArrowSchema]>,
}

fn build_identity_arrow(
    envelope: &CoordinatorDataPlanEnvelope,
) -> dag_ml_data_core::Result<(ArrowArray, ArrowSchema)> {
    envelope.validate()?;
    let relations = envelope.coordinator_relations.as_ref().ok_or_else(|| {
        dag_ml_data_core::DataError::Validation(
            "coordinator identity export requires coordinator_relations".to_string(),
        )
    })?;
    build_identity_relations_arrow(relations)
}

fn build_identity_relations_arrow(
    relations: &dag_ml_data_core::CoordinatorRelationSet,
) -> dag_ml_data_core::Result<(ArrowArray, ArrowSchema)> {
    relations.validate()?;
    let records = &relations.records;
    // Preserve the seven-column legacy prefix. Rich relation identities use
    // an additive JSON column so arbitrary metadata and component IDs survive
    // Arrow transport without flattening scientific identity into positions.
    let rich = records.iter().any(|row| {
        row.unit_level != dag_ml_data_core::CoordinatorEntityUnitLevel::Observation
            || row.unit_id.is_some()
            || row.rep_id.is_some()
            || row.derived_unit_id.is_some()
            || !row.component_observation_ids.is_empty()
            || row.sample_influence_weight.is_some()
            || row.quality_flag.is_some()
            || row.excluded
            || !row.metadata.is_empty()
            || !row.tags.is_empty()
    });
    let relation_json = if rich {
        records
            .iter()
            .map(serde_json::to_string)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let mut child_arrays = vec![
        Box::into_raw(Box::new(string_array(
            records
                .iter()
                .map(|record| Some(record.observation_id.as_str())),
        )?)),
        Box::into_raw(Box::new(string_array(
            records.iter().map(|record| Some(record.sample_id.as_str())),
        )?)),
        Box::into_raw(Box::new(string_array(records.iter().map(|record| {
            record.target_id.as_ref().map(|value| value.as_str())
        }))?)),
        Box::into_raw(Box::new(string_array(
            records
                .iter()
                .map(|record| record.group_id.as_ref().map(|value| value.as_str())),
        )?)),
        Box::into_raw(Box::new(string_array(records.iter().map(|record| {
            record.origin_sample_id.as_ref().map(|value| value.as_str())
        }))?)),
        Box::into_raw(Box::new(string_array(records.iter().map(|record| {
            record.source_id.as_ref().map(|value| value.as_str())
        }))?)),
        Box::into_raw(Box::new(bool_array(
            records.iter().map(|record| record.is_augmented),
        ))),
    ];
    let mut child_schemas = vec![
        Box::into_raw(Box::new(field_schema("observation_id", "u", false)?)),
        Box::into_raw(Box::new(field_schema("sample_id", "u", false)?)),
        Box::into_raw(Box::new(field_schema("target_id", "u", true)?)),
        Box::into_raw(Box::new(field_schema("group_id", "u", true)?)),
        Box::into_raw(Box::new(field_schema("origin_sample_id", "u", true)?)),
        Box::into_raw(Box::new(field_schema("source_id", "u", true)?)),
        Box::into_raw(Box::new(field_schema("is_augmented", "b", false)?)),
    ];
    if rich {
        child_arrays.push(Box::into_raw(Box::new(string_array(
            relation_json.iter().map(|row| Some(row.as_str())),
        )?)));
        child_schemas.push(Box::into_raw(Box::new(field_schema(
            "relation_json",
            "u",
            false,
        )?)));
    }
    Ok((
        struct_array(records.len(), child_arrays),
        struct_schema("coordinator_identity", child_schemas)?,
    ))
}

fn build_target_block(
    request: &CoordinatorTargetArrowRequest,
) -> dag_ml_data_core::Result<CoordinatorTargetBlock> {
    let arena = CoordinatorHandleArena::new(&request.owner_controller)?;
    let data = arena.materialize(&request.envelope, &request.materialization_request)?;
    let view = arena.make_view(data.handle.handle, &request.view)?;
    arena.target_values(view.handle.handle, &request.target_table)
}

fn build_multi_target_block(
    request: &CoordinatorMultiTargetArrowRequest,
) -> dag_ml_data_core::Result<CoordinatorMultiTargetBlock> {
    let arena = CoordinatorHandleArena::new(&request.owner_controller)?;
    let data = arena.materialize(&request.envelope, &request.materialization_request)?;
    let view = arena.make_view(data.handle.handle, &request.view)?;
    arena.multi_target_values(view.handle.handle, &request.target_tables)
}

fn build_feature_block(
    request: &CoordinatorFeatureArrowRequest,
) -> dag_ml_data_core::Result<CoordinatorFeatureBlock> {
    let arena = CoordinatorHandleArena::new(&request.owner_controller)?;
    let data = arena.materialize(&request.envelope, &request.materialization_request)?;
    let view = arena.make_view(data.handle.handle, &request.view)?;
    arena.feature_values(view.handle.handle, &request.feature_table)
}

fn build_target_arrow(
    target: &CoordinatorTargetBlock,
) -> dag_ml_data_core::Result<(ArrowArray, ArrowSchema)> {
    let target_ids = std::iter::repeat_n(Some(target.target_id.as_str()), target.sample_ids.len());
    let numeric_values = target
        .values
        .iter()
        .map(|value| match value {
            serde_json::Value::Number(number) => number.as_f64().map(Some).ok_or_else(|| {
                dag_ml_data_core::DataError::Validation(format!(
                    "target `{}` contains a non-f64 numeric value",
                    target.target_id
                ))
            }),
            _ => Err(dag_ml_data_core::DataError::Validation(format!(
                "target `{}` Arrow smoke only supports numeric values",
                target.target_id
            ))),
        })
        .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
    let child_arrays = vec![
        Box::into_raw(Box::new(string_array(
            target
                .sample_ids
                .iter()
                .map(|sample_id| Some(sample_id.as_str())),
        )?)),
        Box::into_raw(Box::new(string_array(target_ids)?)),
        Box::into_raw(Box::new(f64_array(numeric_values.into_iter()))),
    ];
    let child_schemas = vec![
        Box::into_raw(Box::new(field_schema("sample_id", "u", false)?)),
        Box::into_raw(Box::new(field_schema("target_id", "u", false)?)),
        Box::into_raw(Box::new(field_schema("value", "g", true)?)),
    ];
    Ok((
        struct_array(target.sample_ids.len(), child_arrays),
        struct_schema("coordinator_target", child_schemas)?,
    ))
}

fn build_multi_target_arrow(
    targets: &CoordinatorMultiTargetBlock,
) -> dag_ml_data_core::Result<(ArrowArray, ArrowSchema)> {
    if targets.values.len() != targets.target_ids.len()
        || targets.validity_masks.len() != targets.target_ids.len()
    {
        return Err(dag_ml_data_core::DataError::Validation(
            "multi-target block target/value/mask lengths differ".to_string(),
        ));
    }
    let mut child_arrays = vec![Box::into_raw(Box::new(string_array(
        targets
            .sample_ids
            .iter()
            .map(|sample_id| Some(sample_id.as_str())),
    )?))];
    let mut child_schemas = vec![Box::into_raw(Box::new(field_schema(
        "sample_id",
        "u",
        false,
    )?))];

    for (target_idx, target_id) in targets.target_ids.iter().enumerate() {
        let values = targets.values.get(target_idx).ok_or_else(|| {
            dag_ml_data_core::DataError::Validation(format!(
                "multi-target block missing values for target `{target_id}`"
            ))
        })?;
        let validity = targets.validity_masks.get(target_idx).ok_or_else(|| {
            dag_ml_data_core::DataError::Validation(format!(
                "multi-target block missing validity mask for target `{target_id}`"
            ))
        })?;
        if values.len() != targets.sample_ids.len() || validity.len() != targets.sample_ids.len() {
            return Err(dag_ml_data_core::DataError::Validation(format!(
                "multi-target block target `{target_id}` is not aligned to sample_ids"
            )));
        }
        let numeric_values = values
            .iter()
            .zip(validity.iter())
            .map(|(value, valid)| {
                if !*valid || value.is_null() {
                    return Ok(None);
                }
                match value {
                    serde_json::Value::Number(number) => {
                        number.as_f64().map(Some).ok_or_else(|| {
                            dag_ml_data_core::DataError::Validation(format!(
                                "target `{target_id}` contains a non-f64 numeric value"
                            ))
                        })
                    }
                    _ => Err(dag_ml_data_core::DataError::Validation(format!(
                        "target `{target_id}` Arrow smoke only supports numeric or null values"
                    ))),
                }
            })
            .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
        child_arrays.push(Box::into_raw(Box::new(f64_array(
            numeric_values.into_iter(),
        ))));
        child_schemas.push(Box::into_raw(Box::new(field_schema(
            target_id.as_str(),
            "g",
            true,
        )?)));
    }

    Ok((
        struct_array(targets.sample_ids.len(), child_arrays),
        struct_schema("coordinator_multi_target", child_schemas)?,
    ))
}

fn build_feature_arrow(
    features: &CoordinatorFeatureBlock,
) -> dag_ml_data_core::Result<(ArrowArray, ArrowSchema)> {
    let mut child_arrays = vec![
        Box::into_raw(Box::new(string_array(
            features
                .observation_ids
                .iter()
                .map(|observation_id| Some(observation_id.as_str())),
        )?)),
        Box::into_raw(Box::new(string_array(
            features
                .sample_ids
                .iter()
                .map(|sample_id| Some(sample_id.as_str())),
        )?)),
    ];
    let mut child_schemas = vec![
        Box::into_raw(Box::new(field_schema("observation_id", "u", false)?)),
        Box::into_raw(Box::new(field_schema("sample_id", "u", false)?)),
    ];
    for (feature_idx, feature_name) in features.feature_names.iter().enumerate() {
        let numeric_values = features
            .values
            .iter()
            .map(|row| match &row[feature_idx] {
                serde_json::Value::Null => Ok(None),
                serde_json::Value::Number(number) => number.as_f64().map(Some).ok_or_else(|| {
                    dag_ml_data_core::DataError::Validation(format!(
                        "feature `{feature_name}` contains a non-f64 numeric value"
                    ))
                }),
                _ => Err(dag_ml_data_core::DataError::Validation(format!(
                    "feature `{feature_name}` Arrow smoke only supports numeric or null values"
                ))),
            })
            .collect::<dag_ml_data_core::Result<Vec<_>>>()?;
        child_arrays.push(Box::into_raw(Box::new(f64_array(
            numeric_values.into_iter(),
        ))));
        child_schemas.push(Box::into_raw(Box::new(field_schema(
            feature_name,
            "g",
            true,
        )?)));
    }
    Ok((
        struct_array(features.observation_ids.len(), child_arrays),
        struct_schema("coordinator_features", child_schemas)?,
    ))
}

fn string_array<'a>(
    values: impl Iterator<Item = Option<&'a str>>,
) -> dag_ml_data_core::Result<ArrowArray> {
    let values = values.collect::<Vec<_>>();
    let mut validity = Vec::new();
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut data = Vec::new();
    offsets.push(0);
    let mut null_count = 0i64;
    for (idx, value) in values.iter().enumerate() {
        if let Some(value) = value {
            set_bitmap(&mut validity, idx, true);
            data.extend_from_slice(value.as_bytes());
        } else {
            set_bitmap(&mut validity, idx, false);
            null_count += 1;
        }
        let offset = i32::try_from(data.len()).map_err(|_| {
            dag_ml_data_core::DataError::Validation(
                "identity Arrow UTF-8 payload exceeds i32 offsets".to_string(),
            )
        })?;
        offsets.push(offset);
    }
    let validity = (null_count > 0).then_some(validity);
    let buffers = vec![
        validity
            .as_ref()
            .map(|buffer| buffer.as_ptr().cast::<c_void>())
            .unwrap_or(std::ptr::null()),
        offsets.as_ptr().cast::<c_void>(),
        data.as_ptr().cast::<c_void>(),
    ]
    .into_boxed_slice();
    let private = Box::new(StringArrayPrivate {
        validity,
        offsets,
        values: data,
        buffers,
    });
    let buffers = private.buffers.as_ptr() as *mut *const c_void;
    Ok(ArrowArray {
        length: values.len() as i64,
        null_count,
        offset: 0,
        n_buffers: 3,
        n_children: 0,
        buffers,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_string_array),
        private_data: Box::into_raw(private).cast::<c_void>(),
    })
}

fn f64_array(values: impl Iterator<Item = Option<f64>>) -> ArrowArray {
    let values = values.collect::<Vec<_>>();
    let mut validity = Vec::new();
    let mut data = Vec::with_capacity(values.len());
    let mut null_count = 0i64;
    for (idx, value) in values.iter().enumerate() {
        if let Some(value) = value {
            set_bitmap(&mut validity, idx, true);
            data.push(*value);
        } else {
            set_bitmap(&mut validity, idx, false);
            data.push(0.0);
            null_count += 1;
        }
    }
    let validity = (null_count > 0).then_some(validity);
    let buffers = vec![
        validity
            .as_ref()
            .map(|buffer| buffer.as_ptr().cast::<c_void>())
            .unwrap_or(std::ptr::null()),
        data.as_ptr().cast::<c_void>(),
    ]
    .into_boxed_slice();
    let private = Box::new(F64ArrayPrivate {
        validity,
        values: data,
        buffers,
    });
    let buffers = private.buffers.as_ptr() as *mut *const c_void;
    ArrowArray {
        length: values.len() as i64,
        null_count,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_f64_array),
        private_data: Box::into_raw(private).cast::<c_void>(),
    }
}

fn bool_array(values: impl Iterator<Item = bool>) -> ArrowArray {
    let values = values.collect::<Vec<_>>();
    let mut bitmap = Vec::new();
    for (idx, value) in values.iter().enumerate() {
        set_bitmap(&mut bitmap, idx, *value);
    }
    let buffers = vec![std::ptr::null(), bitmap.as_ptr().cast::<c_void>()].into_boxed_slice();
    let private = Box::new(BoolArrayPrivate {
        values: bitmap,
        buffers,
    });
    let buffers = private.buffers.as_ptr() as *mut *const c_void;
    ArrowArray {
        length: values.len() as i64,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_bool_array),
        private_data: Box::into_raw(private).cast::<c_void>(),
    }
}

fn struct_array(length: usize, children: Vec<*mut ArrowArray>) -> ArrowArray {
    let child_count = children.len() as i64;
    let children = children.into_boxed_slice();
    let buffers = vec![std::ptr::null()].into_boxed_slice();
    let private = Box::new(StructArrayPrivate { children, buffers });
    let children = private.children.as_ptr() as *mut *mut ArrowArray;
    let buffers = private.buffers.as_ptr() as *mut *const c_void;
    ArrowArray {
        length: length as i64,
        null_count: 0,
        offset: 0,
        n_buffers: 1,
        n_children: child_count,
        buffers,
        children,
        dictionary: std::ptr::null_mut(),
        release: Some(release_struct_array),
        private_data: Box::into_raw(private).cast::<c_void>(),
    }
}

fn field_schema(name: &str, format: &str, nullable: bool) -> dag_ml_data_core::Result<ArrowSchema> {
    schema(name, format, nullable, Vec::new())
}

fn struct_schema(
    name: &str,
    children: Vec<*mut ArrowSchema>,
) -> dag_ml_data_core::Result<ArrowSchema> {
    schema(name, "+s", false, children)
}

fn schema(
    name: &str,
    format: &str,
    nullable: bool,
    children: Vec<*mut ArrowSchema>,
) -> dag_ml_data_core::Result<ArrowSchema> {
    let format = CString::new(format).map_err(|_| {
        dag_ml_data_core::DataError::Validation("Arrow schema format contains nul".to_string())
    })?;
    let name = CString::new(name).map_err(|_| {
        dag_ml_data_core::DataError::Validation("Arrow schema name contains nul".to_string())
    })?;
    let child_count = children.len() as i64;
    let private = Box::new(SchemaPrivate {
        format,
        name,
        metadata: None,
        children: children.into_boxed_slice(),
    });
    let schema = ArrowSchema {
        format: private.format.as_ptr(),
        name: private.name.as_ptr(),
        metadata: std::ptr::null(),
        // Arrow C Data: bit 0 is dictionary ordering, bit 1 is nullable.
        flags: if nullable { 2 } else { 0 },
        n_children: child_count,
        children: private.children.as_ptr() as *mut *mut ArrowSchema,
        dictionary: std::ptr::null_mut(),
        release: Some(release_schema),
        private_data: Box::into_raw(private).cast::<c_void>(),
    };
    Ok(schema)
}

fn set_bitmap(bitmap: &mut Vec<u8>, idx: usize, value: bool) {
    let byte_idx = idx / 8;
    if bitmap.len() <= byte_idx {
        bitmap.resize(byte_idx + 1, 0);
    }
    if value {
        bitmap[byte_idx] |= 1 << (idx % 8);
    }
}

unsafe extern "C" fn release_string_array(array: *mut ArrowArray) {
    if array.is_null() || (*array).release.is_none() {
        return;
    }
    (*array).release = None;
    if !(*array).private_data.is_null() {
        let private = Box::from_raw((*array).private_data.cast::<StringArrayPrivate>());
        drop(private);
    }
    (*array).private_data = std::ptr::null_mut();
    (*array).buffers = std::ptr::null_mut();
}

unsafe extern "C" fn release_bool_array(array: *mut ArrowArray) {
    if array.is_null() || (*array).release.is_none() {
        return;
    }
    (*array).release = None;
    if !(*array).private_data.is_null() {
        let private = Box::from_raw((*array).private_data.cast::<BoolArrayPrivate>());
        drop(private);
    }
    (*array).private_data = std::ptr::null_mut();
    (*array).buffers = std::ptr::null_mut();
}

unsafe extern "C" fn release_f64_array(array: *mut ArrowArray) {
    if array.is_null() || (*array).release.is_none() {
        return;
    }
    (*array).release = None;
    if !(*array).private_data.is_null() {
        let private = Box::from_raw((*array).private_data.cast::<F64ArrayPrivate>());
        drop(private);
    }
    (*array).private_data = std::ptr::null_mut();
    (*array).buffers = std::ptr::null_mut();
}

unsafe extern "C" fn release_struct_array(array: *mut ArrowArray) {
    if array.is_null() || (*array).release.is_none() {
        return;
    }
    (*array).release = None;
    if !(*array).private_data.is_null() {
        let private = Box::from_raw((*array).private_data.cast::<StructArrayPrivate>());
        for child in private.children.iter().copied() {
            if !child.is_null() {
                if let Some(release) = (*child).release {
                    release(child);
                }
                drop(Box::from_raw(child));
            }
        }
        drop(private);
    }
    (*array).private_data = std::ptr::null_mut();
    (*array).buffers = std::ptr::null_mut();
    (*array).children = std::ptr::null_mut();
}

unsafe extern "C" fn release_schema(schema: *mut ArrowSchema) {
    if schema.is_null() || (*schema).release.is_none() {
        return;
    }
    (*schema).release = None;
    if !(*schema).private_data.is_null() {
        let private = Box::from_raw((*schema).private_data.cast::<SchemaPrivate>());
        for child in private.children.iter().copied() {
            if !child.is_null() {
                if let Some(release) = (*child).release {
                    release(child);
                }
                drop(Box::from_raw(child));
            }
        }
        drop(private);
    }
    (*schema).private_data = std::ptr::null_mut();
    (*schema).format = std::ptr::null();
    (*schema).name = std::ptr::null();
    (*schema).metadata = std::ptr::null();
    (*schema).children = std::ptr::null_mut();
}

#[cfg(test)]
mod tests;
