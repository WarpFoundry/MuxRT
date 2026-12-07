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
    /// Between `min` and `max` providers, inclusive. `max` of 0 would bind nothing and is rejected.
    Many { min: u32, max: u32 },
}

impl Cardinality {
    pub fn from_optional(optional: bool) -> Self {
        if optional {
            Self::ZeroOrOne
        } else {
            Self::One
        }
    }

    /// Fewest providers that satisfy the slot.
    pub fn min(self) -> usize {
        match self {
            Self::One => 1,
            Self::ZeroOrOne => 0,
            Self::Many { min, .. } => min as usize,
        }
    }

    /// Most providers the slot accepts.
    pub fn max(self) -> usize {
        match self {
            Self::One | Self::ZeroOrOne => 1,
            Self::Many { max, .. } => max as usize,
        }
    }

    /// A declared range must be satisfiable.
    pub fn is_valid(self) -> bool {
        self.min() <= self.max() && self.max() > 0
    }

    pub fn admits(self, count: usize) -> bool {
        (self.min()..=self.max()).contains(&count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_follow_the_declared_range() {
        assert!(
            Cardinality::One.admits(1)
                && !Cardinality::One.admits(0)
                && !Cardinality::One.admits(2)
        );
        assert!(
            Cardinality::ZeroOrOne.admits(0)
                && Cardinality::ZeroOrOne.admits(1)
                && !Cardinality::ZeroOrOne.admits(2)
        );
        let many = Cardinality::Many { min: 2, max: 3 };
        assert!(!many.admits(1) && many.admits(2) && many.admits(3) && !many.admits(4));
    }

    #[test]
    fn an_unsatisfiable_range_is_invalid() {
        assert!(Cardinality::Many { min: 1, max: 4 }.is_valid());
        assert!(Cardinality::Many { min: 0, max: 1 }.is_valid());
        assert!(!Cardinality::Many { min: 3, max: 2 }.is_valid());
        assert!(!Cardinality::Many { min: 0, max: 0 }.is_valid());
    }
}
