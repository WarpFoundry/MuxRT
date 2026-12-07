//! Plugin composition core: the typed objects shared by planning, activation and scheduling.
//!
//! * [`composition::Input`] is the declared composition, supplied by a model release.
//! * [`composition::Plan`] is derived from an `Input` for a set of devices.
//! * [`activation::Activation`] names one launch of a worker.
//! * [`load::Pending`] is what a launch must confirm before it is published as [`load::Active`].
pub mod activation;
pub mod composition;
pub mod contract;
pub mod load;
