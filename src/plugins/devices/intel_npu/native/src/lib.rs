//! Native half of the Intel NPU device plugin: inventory, device fingerprints and the
//! compiled-graph binder.
use anyhow::{ensure, Context, Result};
use device_api::program::{DeviceFingerprint, Fingerprint};
use device_api::{settings, DeviceProvider, NativeTarget};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
pub const ID: &str = "intel-npu";
pub const FAMILY: &str = "npu";

/// The Intel NPU device provider.
pub struct IntelNpu;

impl DeviceProvider for IntelNpu {
    fn id(&self) -> &'static str {
        ID
    }
    fn family(&self) -> &'static str {
        FAMILY
    }
    fn class(&self) -> &'static str {
        "npu"
    }
    fn discover(&self, inventory: &mut Value) -> Result<()> {
        discover(inventory)
    }
    fn native_target(&self, target: &Value) -> Option<NativeTarget> {
        native_target(target)
    }
    fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
        Some(self)
    }
}

impl DeviceFingerprint for IntelNpu {
    fn fingerprint(&self, domain: &str) -> Result<Fingerprint> {
        let pci = domain.strip_prefix("npu:").context("invalid NPU domain")?;
        ensure!(
            pci.contains(':')
                && pci
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.'),
            "invalid NPU PCI address"
        );
        let bus = Path::new("/sys/bus/pci/devices").join(pci);
        let read = |name: &str| -> Result<String> {
            Ok(fs::read_to_string(bus.join(name))
                .with_context(|| format!("cannot read NPU {name}"))?
                .trim()
                .to_owned())
        };
        let driver = fs::read_to_string("/sys/module/intel_vpu/version")
            .or_else(|_| fs::read_to_string("/proc/sys/kernel/osrelease"))?;
        let out = Command::new("timeout")
            .arg("5s")
            .arg(worker())
            .args(["--probe", pci])
            .envs(settings::text("INTEL_NPU_LIBRARY_PATH").map(|l| ("LD_LIBRARY_PATH", l)))
            .output()?;
        ensure!(
            out.status.success(),
            "NPU worker probe failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
        let info: Value = serde_json::from_slice(&out.stdout)?;
        fingerprint_from(
            &read("vendor")?,
            &read("device")?,
            driver.trim(),
            info["graph_version"]
                .as_str()
                .context("missing NPU graph version")?,
        )
    }
}

/// What a compiled graph depends on: the NPU model, its driver and the graph ABI its compiler
/// accepts.
fn fingerprint_from(vendor: &str, device: &str, driver: &str, graph: &str) -> Result<Fingerprint> {
    ensure!(vendor == "0x8086", "not an Intel NPU");
    Fingerprint::new([
        ("vendor", "intel".to_owned()),
        ("arch", format!("npu-{}", device.trim_start_matches("0x"))),
        ("driver", driver.to_owned()),
        ("runtime", format!("npu-graph-{graph}")),
    ])
}

fn worker() -> PathBuf {
    settings::text("INTEL_NPU_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|exe| {
                    exe.ancestors()
                        .find(|p| p.ends_with("target"))
                        .and_then(Path::parent)
                        .map(|p| p.join("build/muxrt_npu"))
                })
                .filter(|p| p.is_file())
                .unwrap_or_else(|| "muxrt_npu".into())
        })
}
fn discover(inv: &mut Value) -> Result<()> {
    let sys = Path::new("/sys/class/accel");
    if !sys.exists() {
        return Ok(());
    }
    let worker = worker();
    let mut env = std::collections::BTreeMap::new();
    if let Some(libs) = settings::text("INTEL_NPU_LIBRARY_PATH") {
        env.insert("LD_LIBRARY_PATH", libs);
    }
    let mut queues = Vec::new();
    let mut addresses = Vec::new();
    for node in fs::read_dir(sys)? {
        let node = node?.path();
        if !node
            .join("device/driver")
            .canonicalize()
            .is_ok_and(|p| p.ends_with("intel_vpu"))
        {
            continue;
        }
        let bus = node.join("device").canonicalize()?;
        let pci = bus
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid NPU PCI address")?;
        let id = format!("npu:{pci}");
        let pci_id = format!(
            "{}:{}",
            fs::read_to_string(bus.join("vendor"))?.trim(),
            fs::read_to_string(bus.join("device"))?.trim()
        );
        let out = Command::new("timeout")
            .arg("5s")
            .arg(&worker)
            .args(["--probe", pci])
            .envs(&env)
            .output()?;
        let mut queue = json!({"provider":"intel-npu","device_class":"npu","ready":false,"pci_id":pci_id,"worker_env":env,"memory_domains":["cpu:0"],"features":["npu","intel_vpu","native-graph-v1"]});
        if out.status.success() {
            let info: Value = serde_json::from_slice(&out.stdout)?;
            queue["graph_version"] = info
                .get("graph_version")
                .context("missing NPU graph version")?
                .clone();
            queue["ready"] = json!(true);
            queues.push(id.clone());
            addresses.push(pci.to_owned());
            inv["features"][&id] = queue["features"].clone();
        } else {
            queue["reason"] = json!(String::from_utf8_lossy(&out.stderr).trim());
        }
        inv["compute_devices"][&id] = queue;
    }
    if !queues.is_empty() {
        let script = r#"worker=$1; shift
printf '{'
sep=''
for pci do
    if "$worker" --probe "$pci" >/dev/null; then ready=true; else ready=false; fi
    printf '%s"npu:%s":{"ready":%s}' "$sep" "$pci" "$ready"
    sep=','
done
printf '}'"#;
        let mut args = vec![
            "-c".into(),
            script.into(),
            "probe".into(),
            worker.to_string_lossy().into_owned(),
        ];
        args.extend(addresses);
        inv["compute_probes"]["intel-npu"] =
            json!({"queues":queues,"command":{"program":"sh","args":args,"env":env}});
    }
    Ok(())
}

/// Single compiled graphs use the native binder. Other provider formats use their installed adapter.
fn native_target(target: &Value) -> Option<NativeTarget> {
    (target["provider_options"]["blob"].is_string()
        && target["provider_options"].get("batch_graphs").is_none()
        && target.get("batch_resident_mib").is_none())
    .then_some(NativeTarget {
        plugin: ID,
        worker,
        bind: graph,
    })
}

fn graph(
    target: &Value,
    queue: &Value,
    release: &Value,
    plan: &mut Value,
) -> Result<Option<Value>> {
    let spec = &target["provider_options"];
    let version = |v: &Value| -> Result<(u32, u32)> {
        let (a, b) = v
            .as_str()
            .and_then(|s| s.split_once('.'))
            .context("invalid NPU graph version")?;
        Ok((a.parse()?, b.parse()?))
    };
    let minimum = version(&spec["min_graph_version"])?;
    let actual = version(&queue["graph_version"])?;
    ensure!(minimum.0 == 1, "unsupported NPU graph ABI");
    if !spec["pci_ids"]
        .as_array()
        .context("missing NPU PCI IDs")?
        .contains(&queue["pci_id"])
        || minimum.0 != actual.0
        || minimum > actual
    {
        return Ok(None);
    }
    let blob = spec["blob"].as_str().context("missing compiled graph")?;
    let item = release.get(blob).context("undeclared graph blob")?;
    let ports = spec["ports"]
        .as_object()
        .context("missing NPU tensor ports")?;
    ensure!(!ports.is_empty(), "empty graph ports");
    ensure!(
        target["batch"]
            .as_object()
            .into_iter()
            .chain(target["step_batch"].as_object())
            .flat_map(|m| m.values())
            .all(|width| width.as_u64() == Some(1)),
        "single NPU graph supports batch width one"
    );
    let mut bytes = u128::from(item["size"].as_u64().context("missing graph size")?);
    for port in ports.values() {
        let width = match port["dtype"].as_str() {
            Some("int8" | "uint8") => 1,
            Some("int16" | "uint16") => 2,
            Some("fp32" | "int32" | "uint32") => 4,
            _ => anyhow::bail!("unsupported NPU port dtype"),
        };
        let shape = port["shape"]
            .as_array()
            .filter(|s| !s.is_empty())
            .context("missing NPU port shape")?;
        let size = shape
            .iter()
            .try_fold(width, |n: u128, dim| {
                n.checked_mul(u128::from(dim.as_u64().filter(|d| *d > 0)?))
            })
            .context("invalid NPU port shape")?;
        bytes = bytes.checked_add(size).context("NPU graph size overflow")?;
    }
    ensure!(
        bytes <= u128::from(plan["resident_mib"]["cpu:0"].as_u64().unwrap_or(0)) << 20,
        "NPU graph exceeds its resident host budget"
    );
    for (name, port) in ports.iter().filter(|(_, p)| p["direction"] == "input") {
        let name = name.replace('~', "~0").replace('/', "~1");
        for field in ["shape", "dtype"] {
            let key = format!("/tensors/{name}/{field}");
            let optional = field == "dtype" && port[field] == "fp32";
            if !optional {
                if let Some(keys) = plan["input_optional"].as_array_mut() {
                    keys.retain(|k| k != &key);
                }
            }
            if let Some(expected) = plan["input_equals"].get(&key) {
                ensure!(
                    expected == &port[field],
                    "conflicting input constraint {key}"
                )
            } else {
                plan["input_equals"][&key] = port[field].clone();
                if optional {
                    if plan["input_optional"].is_null() {
                        plan["input_optional"] = json!([])
                    }
                    plan["input_optional"]
                        .as_array_mut()
                        .context("invalid input_optional")?
                        .push(json!(key));
                }
            }
        }
    }
    Ok(Some(
        json!({"blob":format!("@release/{blob}"),"sha256":item["sha256"],"ports":ports,"min_graph_version":[minimum.0,minimum.1],"pci_id":queue["pci_id"]}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_checks_hardware_and_preflights_shared_storage() {
        let queue = json!({"pci_id":"chip","graph_version":"1.14"});
        let release = json!({"net":{"size":100,"sha256":"abc"}});
        let mut target = json!({"provider_options":{"blob":"net","pci_ids":["other"],"min_graph_version":"1.0","ports":{
            "a/b":{"direction":"input","shape":[1,4],"dtype":"fp32"}
        }}});
        let mut plan = json!({"resident_mib":{"cpu:0":1}});
        assert!(graph(&target, &queue, &release, &mut plan)
            .unwrap()
            .is_none());
        target["provider_options"]["pci_ids"] = json!(["chip"]);
        target["provider_options"]["min_graph_version"] = json!("1.15");
        assert!(graph(&target, &queue, &release, &mut plan)
            .unwrap()
            .is_none());
        target["provider_options"]["min_graph_version"] = json!("1.14");
        let options = graph(&target, &queue, &release, &mut plan)
            .unwrap()
            .unwrap();
        assert_eq!(options["blob"], "@release/net");
        assert_eq!(plan["input_equals"]["/tensors/a~1b/shape"], json!([1, 4]));
        assert_eq!(plan["input_optional"], json!(["/tensors/a~1b/dtype"]));
        plan["resident_mib"]["cpu:0"] = json!(0);
        assert!(graph(&target, &queue, &release, &mut plan).is_err());
    }

    #[test]
    fn a_fingerprint_names_the_npu_driver_and_graph_abi() {
        let print = fingerprint_from("0x8086", "0xad1d", "1.0.0 6.18.36", "7.21").unwrap();
        assert_eq!(print.get("arch"), Some("npu-ad1d"));
        assert_eq!(print.get("runtime"), Some("npu-graph-7.21"));
        assert!(fingerprint_from("0x1002", "0xad1d", "1", "1.0").is_err());
    }

    #[test]
    fn only_single_compiled_graphs_bind_natively() {
        let graph = json!({"provider_options": {"blob": "compiled"}});
        assert_eq!(IntelNpu.native_target(&graph).unwrap().plugin, ID);
        let batched = json!({"provider_options": {"blob":"compiled", "batch_graphs":{}}});
        assert!(IntelNpu.native_target(&batched).is_none());
        let resident = json!({"provider_options": {"blob":"compiled"}, "batch_resident_mib": 1});
        assert!(IntelNpu.native_target(&resident).is_none());
        assert!(IntelNpu
            .native_target(&json!({"native_worker":"program"}))
            .is_none());
    }
}
