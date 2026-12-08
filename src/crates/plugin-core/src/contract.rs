//! A contract names what a plugin offers or what a consumer requires.
//!
//! A contract is identified by its name, version and attributes, which must match exactly. It may
//! also carry an [`Interface`]: the methods the contract exposes, each with JSON Schemas for its
//! input and output. Interfaces are compared structurally, so a provider may offer more methods,
//! accept wider inputs and return narrower outputs than a consumer asks for.
use crate::schema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, num::NonZeroU32};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub name: String,
    pub version: NonZeroU32,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface: Option<Interface>,
}

/// The methods a contract exposes, by name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Interface {
    pub methods: BTreeMap<String, Method>,
}

/// One method: the JSON Schema of the value it takes and of the value it returns.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
    #[serde(default = "anything")]
    pub input: Value,
    #[serde(default = "anything")]
    pub output: Value,
}

fn anything() -> Value {
    Value::Bool(true)
}

impl Contract {
    /// A contract with no attributes and no interface.
    pub fn named(name: &str, version: NonZeroU32) -> Contract {
        Contract {
            name: name.into(),
            version,
            attributes: BTreeMap::new(),
            interface: None,
        }
    }

    /// Whether a provider offering `offered` satisfies a consumer requiring `self`.
    ///
    /// Name, version and attributes are equal. When the consumer names an interface, the provider
    /// declares every method it names, accepts every input the consumer may send (inputs are
    /// contravariant) and returns only outputs the consumer understands (outputs are covariant).
    /// A provider's interface does not matter to a consumer that names none.
    pub fn accepts(&self, offered: &Contract) -> bool {
        if (&self.name, self.version, &self.attributes)
            != (&offered.name, offered.version, &offered.attributes)
        {
            return false;
        }
        let Some(wanted) = &self.interface else {
            return true;
        };
        let Some(have) = &offered.interface else {
            return false;
        };
        wanted.methods.iter().all(|(name, want)| {
            have.methods.get(name).is_some_and(|got| {
                schema::is_subtype(&want.input, &got.input)
                    && schema::is_subtype(&got.output, &want.output)
            })
        })
    }

    /// Reject method schemas that are neither booleans nor objects.
    pub fn validate(&self) -> anyhow::Result<()> {
        for (method, m) in self.interface.iter().flat_map(|i| &i.methods) {
            anyhow::ensure!(
                !method.is_empty() && schema::is_schema(&m.input) && schema::is_schema(&m.output),
                "contract {} method {method:?} needs boolean or object schemas",
                self.name
            );
        }
        Ok(())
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
    use serde_json::json;

    fn with(methods: Value) -> Contract {
        let mut c = Contract::named("tokens", NonZeroU32::MIN);
        c.interface = Some(serde_json::from_value(json!({ "methods": methods })).unwrap());
        c
    }

    #[test]
    fn identity_is_exact_and_a_bare_consumer_ignores_the_interface() {
        let bare = Contract::named("tokens", NonZeroU32::MIN);
        assert!(bare.accepts(&bare));
        assert!(!bare.accepts(&Contract::named("tokens", NonZeroU32::new(2).unwrap())));
        let mut tagged = bare.clone();
        tagged.attributes.insert("layout".into(), "packed".into());
        assert!(!bare.accepts(&tagged));
        let rich = with(json!({"run": {}}));
        assert!(bare.accepts(&rich));
        assert!(!rich.accepts(&bare));
    }

    #[test]
    fn interfaces_are_contravariant_in_inputs_and_covariant_in_outputs() {
        let ids = json!({"type": "array", "items": {"type": "integer"}});
        let nums = json!({"type": "array", "items": {"type": "number"}});
        let consumer = with(json!({"run": {"input": ids, "output": nums}}));
        let wider = with(json!({"run": {"input": nums, "output": ids}, "extra": {}}));
        assert!(consumer.accepts(&wider));
        let narrower_input = with(json!({"run": {"input": ids, "output": nums}}));
        assert!(consumer.accepts(&narrower_input));
        let wider_output = with(json!({"run": {"input": ids, "output": true}}));
        assert!(!consumer.accepts(&wider_output));
        let missing = with(json!({"other": {}}));
        assert!(!consumer.accepts(&missing));
    }

    #[test]
    fn interfaces_round_trip_and_reject_unknown_fields() {
        let text = json!({"name": "t", "version": 1,
            "interface": {"methods": {"run": {"input": {"type": "string"}}}}});
        let parsed: Contract = serde_json::from_value(text.clone()).unwrap();
        parsed.validate().unwrap();
        assert_eq!(
            parsed.interface.as_ref().unwrap().methods["run"].output,
            json!(true)
        );
        let bare: Contract = serde_json::from_value(json!({"name": "t", "version": 1})).unwrap();
        assert_eq!(
            serde_json::to_value(&bare).unwrap(),
            json!({"name": "t", "version": 1, "attributes": {}})
        );
        let mut odd = text;
        odd["interface"]["methods"]["run"]["input"] = json!(3);
        let parsed: Contract = serde_json::from_value(odd.clone()).unwrap();
        assert!(parsed.validate().is_err());
        odd["interface"]["extra"] = json!(1);
        assert!(serde_json::from_value::<Contract>(odd).is_err());
    }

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
