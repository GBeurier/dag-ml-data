//! C ABI construction and callbacks over the Rust provider's handle lifecycle.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::slice;

use dag_ml_data_core::{
    collate_feature_block, CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope,
    CoordinatorFeatureTable, CoordinatorTargetTable, DataError, DataView,
    FittedAdapterMaterializationRequest, InMemoryFittedAdapterStore, NdTensorStore,
    NumericFeatureBufferStore, NumericFeatureMatrixF64, NumericFeatureMatrixF64Columnar,
    ObservationId, RepresentationId, RuntimeFittedAdapterStore, TargetId,
};
use dag_ml_data_provider::{
    DagMlDataProvider, InMemoryProvider, ProviderFeatureCollationRequest,
    ProviderFeatureFusionSelector,
};
use serde::Deserialize;

use super::arrow::{
    build_feature_arrow, build_identity_relations_arrow, build_target_arrow, clear_arrow_array,
    clear_arrow_schema, ArrowArray, ArrowSchema,
};
use super::tensor::{
    clear_tensor, clear_tensor_f32, owned_tensor_from_block, parse_borrowed_tensor_views,
    tensor_to_c, tensor_to_c_f32, DagMlDataBorrowedTensorView, DagMlDataOwnedTensor,
    DagMlDataTensorF32, DagMlDataTensorF64,
};
use super::{
    bytes_view_array_to_strings, bytes_view_to_string, clear_string, consume_string_message,
    data_error_status, record_arg_error, record_data_error, set_display_error, set_error_message,
    set_string, DagMlDataBytesView, DagMlDataFittedAdapterStoreHandle, DagMlDataHandle,
    DagMlDataStatusCode, DagMlDataString, DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
};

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

unsafe fn clear_vtable(out: *mut DagMlDataVTable) {
    if !out.is_null() {
        *out = empty_vtable();
    }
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

pub(super) fn empty_vtable() -> DagMlDataVTable {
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
