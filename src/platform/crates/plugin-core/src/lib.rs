//! Plugin composition core: the typed objects shared by planning, activation and scheduling.
//!
//! * [`composition::Input`] is the declared composition, supplied by a model release.
//! * [`composition::Plan`] is derived from an `Input` for a set of devices.
//! * [`activation::Activation`] names one launch of a worker.
//! * [`devices`] binds the device provider of each compute queue into the same plan.
//! * [`legacy`] reads the old per-mechanism declarations as typed exports.
//! * [`retire::Registry`] retires a failed or replaced provider together with what depends on it.
//! * [`contract::Contract`] is matched structurally through [`schema::is_subtype`].
//! * [`manifest::Manifest`] declares one plugin unit: its ID, ABI, exports and imports.
//! * [`operators::resolve`] resolves versioned operator contracts against provider capabilities into the artifact lock.
//! * [`load::Pending`] is what a launch must confirm before it is published as [`load::Active`].
pub mod activation;
pub mod composition;
pub mod contract;
pub mod declare;
pub mod devices;
pub mod legacy;
pub mod load;
pub mod manifest;
pub mod operators;
pub mod retire;
pub mod schema;
