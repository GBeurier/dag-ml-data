//! Core contracts for `dag-ml-data`.
//!
//! This crate contains serializable descriptors and validation logic only. It
//! does not execute ML phases and does not own heavy host buffers.

pub mod adapter;
pub mod aggregation;
pub mod alignment;
pub mod buffer;
pub mod buffer_file_store;
pub mod builtin_models;
pub mod codes;
pub mod collation;
pub mod content_hash;
pub mod coordinator;
pub mod coordinator_relation;
pub mod error;
pub mod fingerprint;
pub mod fitted_adapter;
pub mod frame;
pub mod fusion;
pub mod handle;
pub mod ids;
pub mod model;
pub mod nd_tensor;
pub mod numbers;
pub mod plan;
pub mod planner;
pub mod predict_cohort;
pub mod relation;
pub mod representation_registry;
pub mod shared;
pub mod source_payload;
pub mod stable_json;

pub use adapter::*;
pub use aggregation::*;
pub use alignment::*;
pub use buffer::*;
pub use buffer_file_store::*;
pub use builtin_models::*;
pub use codes::{Codes, NONE};
pub use collation::*;
pub use content_hash::{digest, ContentHasher};
pub use coordinator::*;
pub use coordinator_relation::*;
pub use error::{DataError, DataErrorDescriptor, Result};
pub use fingerprint::*;
pub use fitted_adapter::*;
pub use fusion::*;
pub use handle::*;
pub use ids::*;
pub use model::*;
pub use nd_tensor::*;
pub use numbers::{Lender, Numbers};
pub use plan::*;
pub use planner::*;
pub use predict_cohort::*;
pub use relation::*;
pub use representation_registry::*;
pub use shared::{Check, Matrix, MatrixRows, Name, NameList, NameSet, NameTable, Names, Shared};
pub use source_payload::*;
