use std::cell::RefCell;
use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::slice;

use dag_ml_data_core::{
    fold_set_fingerprint, schema_fingerprint, AggregationPolicy, DataError, DatasetSchema,
    FittedAdapterManifest, FittedAdapterMaterializationRequest, FittedAdapterRef, FoldSet,
    InMemoryFittedAdapterStore, RuntimeFittedAdapterStore, SampleRelationTable,
};

mod arrow;
mod provider;
mod tensor;

pub use arrow::{
    dagmldata_arrow_array_free, dagmldata_arrow_schema_free,
    dagmldata_coordinator_feature_arrow_json, dagmldata_coordinator_feature_fusion_arrow_json,
    dagmldata_coordinator_identity_arrow_json, dagmldata_coordinator_multi_target_arrow_json,
    dagmldata_coordinator_target_arrow_json, ArrowArray, ArrowSchema,
};
#[cfg(feature = "arrow-ipc")]
pub use provider::dagmldata_inmemory_provider_new_from_arrow_ipc;
pub use provider::{
    dagmldata_inmemory_provider_attach_fitted_adapter_store,
    dagmldata_inmemory_provider_data_feature_buffer_manifest_json,
    dagmldata_inmemory_provider_data_nd_tensor_manifest_json, dagmldata_inmemory_provider_destroy,
    dagmldata_inmemory_provider_feature_buffer_manifest_json,
    dagmldata_inmemory_provider_feature_collation_json,
    dagmldata_inmemory_provider_feature_collation_tensor_f32_json,
    dagmldata_inmemory_provider_feature_collation_tensor_f64_json,
    dagmldata_inmemory_provider_materialize_fitted_adapter_json,
    dagmldata_inmemory_provider_nd_tensor_export_json,
    dagmldata_inmemory_provider_nd_tensor_manifest_json, dagmldata_inmemory_provider_new_from_file,
    dagmldata_inmemory_provider_new_json, dagmldata_inmemory_provider_new_with_buffer_fetcher,
    dagmldata_inmemory_provider_new_with_f64_feature_columns,
    dagmldata_inmemory_provider_new_with_f64_feature_views,
    dagmldata_inmemory_provider_new_with_f64_features_json,
    dagmldata_inmemory_provider_new_with_features_json,
    dagmldata_inmemory_provider_new_with_tensor_views, DagMlDataBufferFetchRequest,
    DagMlDataBufferFetcherVTable, DagMlDataF64ColumnView, DagMlDataFeatureMatrixF64ColumnarView,
    DagMlDataFeatureMatrixF64View, DagMlDataVTable, DAG_ML_DATA_BUFFER_FETCHER_ABI_VERSION,
};
pub use tensor::{
    dagmldata_coordinator_feature_collation_json,
    dagmldata_coordinator_feature_collation_tensor_f32_json,
    dagmldata_coordinator_feature_collation_tensor_f64_json, dagmldata_nd_tensor_free,
    dagmldata_tensor_f32_free, dagmldata_tensor_f64_free, DagMlDataBorrowedTensorView,
    DagMlDataF32Array, DagMlDataF64Array, DagMlDataOwnedTensor, DagMlDataStringArray,
    DagMlDataTensorDType, DagMlDataTensorF32, DagMlDataTensorF64, DagMlDataU8Array,
    DagMlDataUSizeArray, DAG_ML_DATA_BORROWED_TENSOR_VIEW_ABI_VERSION,
    DAG_ML_DATA_OWNED_TENSOR_ABI_VERSION, DAG_ML_DATA_TENSOR_F32_ABI_VERSION,
    DAG_ML_DATA_TENSOR_F64_ABI_VERSION,
};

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

/// Returns the version of the original C ABI entry-point set.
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

unsafe fn clear_string(out: *mut DagMlDataString) {
    if !out.is_null() {
        *out = DagMlDataString::default();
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

#[cfg(test)]
mod tests;
