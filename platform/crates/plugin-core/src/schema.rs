//! Structural subtyping over the JSON Schema subset that contract interfaces use.
//!
//! [`is_subtype`]`(sub, sup)` answers "is every value `sub` admits also admitted by `sup`?". The
//! check is sound but incomplete: it understands `type`, `enum`, `const`, `properties`,
//! `required`, `additionalProperties` and `items`, ignores annotations, and for any other keyword
//! in `sup` demands the identical keyword in `sub`. A `false` answer may therefore be
//! conservative; a `true` answer never is wrong.
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Keywords that never restrict which values a schema admits.
const ANNOTATIONS: [&str; 7] = [
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "deprecated",
    "readOnly",
];

/// A schema is a boolean or an object.
pub fn is_schema(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::Object(_))
}

fn admits_everything(schema: &Value) -> bool {
    match schema {
        Value::Bool(b) => *b,
        Value::Object(map) => map.keys().all(|k| ANNOTATIONS.contains(&k.as_str())),
        _ => false,
    }
}

fn type_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The finite set of values a schema admits, when it declares one.
fn values(schema: &Map<String, Value>) -> Option<Vec<&Value>> {
    match (schema.get("const"), schema.get("enum")) {
        (Some(c), _) => Some(vec![c]),
        (None, Some(Value::Array(items))) => Some(items.iter().collect()),
        _ => None,
    }
}

/// The JSON types a schema admits, or `None` when it does not restrict them.
fn types(schema: &Map<String, Value>) -> Option<BTreeSet<&str>> {
    let declared = match schema.get("type") {
        Some(Value::String(t)) => Some(BTreeSet::from([t.as_str()])),
        Some(Value::Array(ts)) => Some(ts.iter().filter_map(Value::as_str).collect()),
        _ => None,
    };
    let from_values = values(schema).map(|vs| vs.into_iter().map(type_of).collect::<BTreeSet<_>>());
    match (declared, from_values) {
        (Some(d), Some(v)) => Some(d.intersection(&v).copied().collect()),
        (d, v) => d.or(v),
    }
}

fn type_within(t: &str, allowed: &BTreeSet<&str>) -> bool {
    allowed.contains(t) || (t == "integer" && allowed.contains("number"))
}

/// The schema governing a property `sub` does not name.
fn additional(schema: &Map<String, Value>) -> Value {
    schema
        .get("additionalProperties")
        .cloned()
        .unwrap_or(Value::Bool(true))
}

fn property<'a>(schema: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    schema.get("properties")?.as_object()?.get(name)
}

fn required(schema: &Map<String, Value>) -> BTreeSet<&str> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// Whether every value `sub` admits is admitted by `sup`.
pub fn is_subtype(sub: &Value, sup: &Value) -> bool {
    if !is_schema(sub) || !is_schema(sup) {
        return false;
    }
    if admits_everything(sup) || sub == &Value::Bool(false) {
        return true;
    }
    let (Value::Object(sub), Value::Object(sup)) = (sub, sup) else {
        // `sub` admits everything or `sup` admits nothing, and `sup` is not `true`.
        return false;
    };
    if let (Some(vs), Some(allowed)) = (values(sub), values(sup)) {
        if !vs.iter().all(|v| allowed.contains(v)) {
            return false;
        }
    } else if values(sup).is_some() {
        return false;
    }
    for (keyword, constraint) in sup {
        let ok = match keyword.as_str() {
            k if ANNOTATIONS.contains(&k) => true,
            "enum" | "const" => true, // checked above
            "type" => match (types(sub), types(sup)) {
                (Some(have), Some(allowed)) => have.iter().all(|t| type_within(t, &allowed)),
                _ => false,
            },
            "required" => required(sub).is_superset(&required(sup)),
            "properties" => constraint.as_object().is_some_and(|props| {
                props
                    .iter()
                    .all(|(name, wanted)| match property(sub, name) {
                        Some(have) => is_subtype(have, wanted),
                        None => is_subtype(&additional(sub), wanted),
                    })
            }),
            "additionalProperties" => {
                let named = sub.get("properties").and_then(Value::as_object);
                named.into_iter().flatten().all(|(name, have)| {
                    property(sup, name).is_some() || is_subtype(have, constraint)
                }) && is_subtype(&additional(sub), constraint)
            }
            "items" => is_subtype(sub.get("items").unwrap_or(&Value::Bool(true)), constraint),
            _ => sub.get(keyword) == Some(constraint),
        };
        if !ok {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sub(a: Value, b: Value) -> bool {
        is_subtype(&a, &b)
    }

    #[test]
    fn booleans_and_empty_schemas_bound_the_lattice() {
        assert!(sub(json!(false), json!({"type": "string"})));
        assert!(sub(json!({"type": "string"}), json!(true)));
        assert!(sub(json!({"type": "string"}), json!({"description": "x"})));
        assert!(!sub(json!(true), json!({"type": "string"})));
        assert!(!sub(json!({"type": "string"}), json!(false)));
        assert!(!sub(json!(1), json!(true)));
    }

    #[test]
    fn types_narrow_and_integers_are_numbers() {
        assert!(sub(json!({"type": "integer"}), json!({"type": "number"})));
        assert!(!sub(json!({"type": "number"}), json!({"type": "integer"})));
        assert!(sub(
            json!({"type": "string"}),
            json!({"type": ["string", "null"]})
        ));
        assert!(!sub(json!({}), json!({"type": "string"})));
        assert!(sub(json!({"enum": ["a", "b"]}), json!({"type": "string"})));
    }

    #[test]
    fn enums_must_be_contained() {
        assert!(sub(json!({"const": "a"}), json!({"enum": ["a", "b"]})));
        assert!(sub(json!({"enum": ["a"]}), json!({"enum": ["a", "b"]})));
        assert!(!sub(
            json!({"enum": ["a", "c"]}),
            json!({"enum": ["a", "b"]})
        ));
        assert!(!sub(json!({"type": "string"}), json!({"enum": ["a"]})));
    }

    #[test]
    fn objects_are_width_and_depth_subtypes() {
        let wide = json!({"type": "object", "required": ["a", "b"],
            "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}});
        let narrow = json!({"type": "object", "required": ["a"],
            "properties": {"a": {"type": "number"}}});
        assert!(sub(wide.clone(), narrow.clone()));
        assert!(!sub(narrow.clone(), wide.clone()));
        let closed = json!({"type": "object", "properties": {"a": {"type": "number"}},
            "additionalProperties": false});
        assert!(!sub(wide, closed.clone()));
        assert!(sub(
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                "additionalProperties": false}),
            closed
        ));
    }

    #[test]
    fn arrays_are_covariant_in_their_items() {
        let ints = json!({"type": "array", "items": {"type": "integer"}});
        let nums = json!({"type": "array", "items": {"type": "number"}});
        assert!(sub(ints.clone(), nums.clone()));
        assert!(!sub(nums, ints));
    }

    #[test]
    fn unknown_keywords_in_the_supertype_must_match_exactly() {
        let bounded = json!({"type": "integer", "minimum": 0});
        assert!(sub(bounded.clone(), bounded.clone()));
        assert!(!sub(json!({"type": "integer"}), bounded.clone()));
        assert!(sub(bounded, json!({"type": "integer"})));
    }
}
