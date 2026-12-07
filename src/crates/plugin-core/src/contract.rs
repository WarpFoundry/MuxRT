//! A contract names what a plugin offers or what a consumer requires.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU32};

/// Two contracts are compatible when they are equal: name, version and every attribute.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub name: String,
    pub version: NonZeroU32,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

impl Contract {
    pub fn accepts(&self, offered: &Contract) -> bool {
        self == offered
    }
}

/// How many providers a consumer slot binds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cardinality {
    /// Exactly one provider; planning fails without it.
    #[default]
    One,
    /// At most one provider; the slot may stay unbound.
    ZeroOrOne,
}

impl Cardinality {
    pub fn from_optional(optional: bool) -> Self {
        if optional {
            Self::ZeroOrOne
        } else {
            Self::One
        }
    }
}
