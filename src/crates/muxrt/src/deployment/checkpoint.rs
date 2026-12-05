//! Derive the ABI 1 checkpoint group without loading the model or its interpreter.
use anyhow::{ensure, Context, Result};
use contracts::StageBindings;
use serde_json::{json, Value};

const PROTOCOL: &str = "edge-model-checkpoint-v1";

pub(super) fn codec(
    target: &Value,
    plan: &Value,
    revision: &str,
    bindings: &StageBindings,
) -> Result<Option<Value>> {
    if let Some(codec) = target.get("input_snapshot_codec") {
        ensure!(
            ["snapshot_protocol", "snapshot_group"]
                .iter()
                .all(|key| { codec[key].as_str().is_some_and(|s| !s.trim().is_empty()) }),
            "input_snapshot_codec requires a snapshot_protocol and a snapshot_group"
        );
        return Ok(Some(codec.clone()));
    }
    if target.get("checkpoint_format").is_none() && target.get("checkpoint_compatibility").is_none()
    {
        return Ok(None);
    }
    let schema = target["checkpoint_format"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("checkpoint_format must be a nonempty format identifier")?;
    let mut identity = vec![
        json!(PROTOCOL),
        plan["model"].clone(),
        json!(revision),
        json!(schema),
    ];
    if !target["checkpoint_compatibility"].is_null() {
        let group = target["checkpoint_compatibility"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .context("checkpoint_compatibility must be a nonempty identifier")?;
        identity.extend([json!("compatible"), json!(group)]);
    } else if plan["profile"].is_string() {
        identity.extend([json!("profile"), plan["id"].clone()]);
    } else if !bindings.is_empty() {
        identity.extend([json!("stages"), plan["compute"].clone(), json!(bindings)]);
    }
    Ok(Some(
        json!({"snapshot_protocol": PROTOCOL, "snapshot_group": super::abi_json(&identity)?}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_codecs_match_persisted_package_identities() {
        let plan = json!({"model":"M","compute":["d:0"]});
        let bindings = serde_json::from_value(json!({"stage":{"slot":"impl"}})).unwrap();
        let mut target = json!({"checkpoint_format":"f"});
        let group = |target: &Value, bindings: &StageBindings| {
            codec(target, &plan, "r", bindings).unwrap().unwrap()["snapshot_group"].clone()
        };
        assert_eq!(
            group(&target, &StageBindings::new()),
            r#"["edge-model-checkpoint-v1","M","r","f"]"#
        );
        assert_eq!(
            group(&target, &bindings),
            r#"["edge-model-checkpoint-v1","M","r","f","stages",["d:0"],{"stage":{"slot":"impl"}}]"#
        );
        target["checkpoint_compatibility"] = json!("portable");
        assert_eq!(
            group(&target, &bindings),
            r#"["edge-model-checkpoint-v1","M","r","f","compatible","portable"]"#
        );
        target["input_snapshot_codec"] =
            json!({"snapshot_protocol":"external", "snapshot_group":"portable"});
        assert_eq!(
            codec(&target, &plan, "r", &bindings).unwrap(),
            Some(target["input_snapshot_codec"].clone())
        );
        target["input_snapshot_codec"] = json!({"snapshot_group":"no protocol"});
        assert!(codec(&target, &plan, "r", &bindings).is_err());
    }
}
