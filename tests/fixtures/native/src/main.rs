//! Independent JSON-lines peer for host and SDK protocol tests.
use anyhow::Result;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, Write},
    path::Path,
    process,
    thread::sleep,
    time::Duration,
};
mod device;
mod linear;

fn path(v: &Value) -> &Path {
    Path::new(v.as_str().unwrap())
}
fn append(p: &Path, s: &str) -> Result<()> {
    writeln!(
        fs::OpenOptions::new().create(true).append(true).open(p)?,
        "{s}"
    )?;
    Ok(())
}
fn wait(n: &Value) {
    sleep(Duration::from_millis(n.as_u64().unwrap_or_default()))
}
fn main() -> Result<()> {
    let mode = env::args().nth(1).unwrap_or("device".into());
    let arg = env::args().nth(2).unwrap_or_default();
    let mut plan = Value::Null;
    let mut weights = Value::Null;
    let mut states = BTreeMap::<String, Value>::new();
    let mut calls = 0;
    let mut sequences = BTreeMap::<String, u64>::new();
    for line in io::stdin().lock().lines() {
        let f: Value = serde_json::from_str(&line?)?;
        let op = f["op"].as_str().unwrap();
        let id = f["id"].as_str().unwrap_or_default();
        let job = &f["request"];
        if mode == "device" {
            println!(
                "{}",
                match device::dispatch(&f) {
                    Ok(v) => json!({"ok":v}),
                    Err(e) => json!({"error":e.to_string()}),
                }
            );
            break;
        }
        if mode == "stage" {
            append(Path::new("operations"), op)?
        }
        if op == "load" {
            plan = f["plan"].clone()
        }
        let options = &plan["options"];
        let mut reply = json!({"ok":{}});
        let m = mode.as_str();
        if m == "stream" && op == "open" {
            sequences.insert(job["id"].as_str().unwrap().into(), 0);
        }
        let result = match (m, op) {
            ("echo", "input" | "open" | "cancel")
            | ("stage", "warmup")
            | ("receipt", "prepare_fixed_pool") => json!({}),
            ("echo", "hello") => serde_json::from_str(&arg)?,
            ("echo", "tick") => json!({"phase":"echo","output":f}),
            ("echo", "stream_turns" | "input_turns") => {
                json!([{"phase":"first"},{"phase":"echo","output":f}])
            }
            ("echo", "tick_batch") => f.clone(),
            ("open", "hello") => {
                let clock = format!(
                    "{}/{}",
                    fs::read_to_string("/proc/sys/kernel/random/boot_id")?.trim(),
                    fs::read_link("/proc/self/ns/time")?.display()
                );
                json!({"abi":1,"batch_budget":true,"step_budget":true,"open_tick_batch":arg!="no","monotonic_clock":if arg=="foreign"{"other"}else{&clock},"open_tick_batch_deadline":matches!(arg.as_str(),"timed"|"foreign")})
            }
            ("open", "tick_batch" | "open_tick_batch") => {
                let ids = if op == "tick_batch" {
                    &f["ids"]
                } else {
                    &f["requests"]
                };
                Value::Array(ids.as_array().unwrap().iter().map(|v|json!({"id":if op=="tick_batch"{v}else{&v["id"]},"calls":calls+1,"op":op,"ms":f["budget_ms"],"cutoff":f["deadline_monotonic_ns"]})).collect())
            }
            ("fixed", "hello") => {
                fs::write(
                    "placement",
                    json!([env::var("CUDA_VISIBLE_DEVICES")?]).to_string(),
                )?;
                json!({"abi":1})
            }
            (_, "hello") => {
                json!({"abi":1,"bounded_snapshot_staging":matches!(m,"stream"|"relocate"|"directory"),"stateless_infer":m=="stateless" && arg=="hello"})
            }
            ("fixed", "prepare_fixed_pool") => {
                fs::write("pool", json!([f["domain"], f["peak_mib"]]).to_string())?;
                Value::Null
            }
            (_, "fixed_ready") => {
                if m == "stateless" {
                    assert_eq!(calls, 1)
                }
                json!({"backed_bytes":1048576})
            }
            ("fixed", "load") => plan["compute"].clone(),
            ("receipt", "load") => {
                json!({"program":serde_json::from_slice::<Value>(&fs::read("receipt")?)?})
            }
            ("stage", "load") => {
                assert!(plan.get("stage_composition").is_none());
                assert_eq!(
                    plan["stage_bindings"],
                    json!({"project":{"forward":"kernel"}})
                );
                let mut r = json!({"snapshot_protocol":"test","snapshot_group":"one","host_checkpoint":"directory-v1","verified_input_snapshot":true,"model_detail":"loaded"});
                if options["confirm"] == true {
                    r["stage_bindings"] = plan["stage_bindings"].clone()
                }
                r
            }
            ("linear" | "retire", "load") => {
                weights = serde_json::from_slice(&fs::read(path(&options["weights"]))?)?;
                Value::Null
            }
            ("stall", "load") => {
                fs::write(path(&options["stalled_pid"]), process::id().to_string())?;
                Value::Null
            }
            ("stall", "open") => {
                fs::write(path(&options["read_marker"]), "")?;
                wait(&options["before_reply_ms"]);
                Value::Null
            }
            ("partial", "load") => {
                let mut out = io::stdout().lock();
                if options["stall"] == true {
                    out.write_all(b"{\"ok\":\"")?;
                    loop {
                        out.write_all(b"x")?;
                        out.flush()?;
                        sleep(Duration::from_millis(20))
                    }
                }
                for part in format!("{}\n", json!({"ok":{"text":"é".repeat(10000)}}))
                    .as_bytes()
                    .chunks(1001)
                {
                    out.write_all(part)?;
                    out.flush()?
                }
                continue;
            }
            ("stateless", "load") => {
                reply["stateless_infer"] = json!(arg == "load");
                json!({})
            }
            ("stateless", "infer") => {
                if job["id"] == "profile-0-0" {
                    calls += 1
                }
                output(&job["input"], &mut reply)
            }
            ("directory", "load") => {
                json!({"snapshot_group":"counter","snapshot_protocol":"files"})
            }
            ("relocate" | "stream", "load") => {
                if m == "relocate" && plan["id"] == "src" {
                    fs::write("source-pid", process::id().to_string())?
                }
                reply["input_tick"] = options["combine"].clone();
                json!({"snapshot_group":"counter","snapshot_protocol":"files","host_checkpoint":"directory-v1","verified_input_snapshot":true})
            }
            ("warm", "load") => {
                if (options["register_probe"] != false)
                    != plan["plugin_warmups"].get("demo").is_some()
                {
                    reply = json!({"error":"plugin warmup registrations"})
                }
                json!({"plugin_warmup_cases":{"unverified":[]},"plugin_warmups":{"unverified":{"ready":true}},"fixed_memory":{"reserved_mib":{"cpu:0":123}},"package_version":7})
            }
            ("warm", "warmup") => {
                if options["provide_hook"] == false {
                    reply = json!({"error":"does not implement warmup(config)"})
                }
                calls += 1;
                json!({"configured":f["config"],"calls":calls})
            }
            ("warm", "warmup_plugin") => {
                let c = &f["config"];
                if c["mode"] == "exit" {
                    process::exit(2)
                }
                let mut r = json!({"ready":c["mode"]=="ok","model_warmup_calls":calls});
                if !c["rows"].is_null() {
                    r["rows"] = c["rows"].clone()
                }
                r
            }
            (_, "open") => {
                if m == "busy" && !states.is_empty() {
                    reply = json!({"error":"workspace in use","error_kind":"session_busy","owner":states.keys().next()})
                } else {
                    let value = if m == "model" {
                        json!([false, job["input"]])
                    } else {
                        job["input"].clone()
                    };
                    if m == "open" {
                        calls += 1
                    }
                    if m == "linear"
                        && (job["task"] != "embedding"
                            || linear::project(&value["vectors"], &weights).is_err())
                    {
                        reply = json!({"error":"expected a batch of input vectors"})
                    } else {
                        states.insert(job["id"].as_str().unwrap().into(), value);
                    }
                }
                Value::Null
            }
            ("linear" | "retire", "batch") => {
                linear::batch(f["requests"].as_array().unwrap(), &weights)
            }
            ("linear" | "retire", "tick") => {
                linear::project(&states.remove(id).unwrap()["vectors"], &weights)?
            }
            ("model", "tick") => {
                if states[id][0] == false {
                    states.get_mut(id).unwrap()[0] = json!(true);
                    json!({"phase":"begin"})
                } else {
                    output(&states.remove(id).unwrap()[1], &mut reply)
                }
            }
            ("busy", "tick") if states[id] == "hold" => {
                json!({"phase":"await","input_boundary":{"update":0}})
            }
            ("warm", "tick") => {
                json!({"phase":"done","output":states.remove(id).unwrap().as_i64().unwrap()*calls})
            }
            ("relocate", "tick") => {
                let n = states[id].as_i64().unwrap() + 1;
                states.insert(id.into(), json!(n));
                if n < 3 {
                    json!({"phase":"work"})
                } else {
                    json!({"phase":"done","output":n})
                }
            }
            ("stream" | "directory", "input" | "input_tick" | "tick") => {
                if m == "stream" && op != "tick" {
                    let seq = sequences.entry(id.into()).or_default();
                    if f["chunk"]["sequence"] != *seq {
                        println!(
                            "{}",
                            json!({"error":"sequence mismatch","error_kind":"input_rejected"})
                        );
                        continue;
                    }
                    *seq += 1;
                }
                let data = f["chunk"]["data"].as_i64().unwrap_or(0);
                if data == -1 {
                    process::exit(73)
                }
                let n = states[id].as_i64().unwrap() + data;
                states.insert(id.into(), json!(n));
                if op == "input" {
                    Value::Null
                } else if m == "stream" && n > 2 {
                    json!({"phase":"end","output":n})
                } else {
                    json!({"phase":"count","input_boundary":{"update":n}})
                }
            }
            (_, "export" | "restore") => {
                let dir = path(&f["directory"]);
                let file = dir.join("value");
                if op == "export" {
                    let n = states[id].as_u64().unwrap() as u8;
                    let boundary = &f["expected_boundary"];
                    if !boundary.is_null()
                        && (boundary["partial"] != n || boundary["next_sequence"] != sequences[id])
                    {
                        println!("{}", json!({"error":"stale input boundary"}));
                        continue;
                    }
                    if m == "directory" {
                        fs::write(file, [n])?;
                        fs::create_dir(dir.join("nested"))?;
                        fs::File::create(dir.join("nested/history"))?.set_len(
                            fs::read_to_string(path(&options["sidecar_length"]))?
                                .trim()
                                .parse()?,
                        )?;
                        json!({"bytes":1})
                    } else {
                        fs::write(file, [n, sequences.get(id).copied().unwrap_or(0) as u8])?;
                        json!({"bytes":2,"payload_bytes":1})
                    }
                } else {
                    if m == "directory" {
                        append(
                            &path(&options["sidecar_length"]).with_extension("imports"),
                            id,
                        )?
                    }
                    let bytes = fs::read(file)?;
                    let expected = &f["expected_boundary"];
                    if !expected.is_null() {
                        if expected["next_sequence"] != bytes[1] || expected["partial"] != bytes[0]
                        {
                            println!("{}", json!({"error":"stale snapshot"}));
                            continue;
                        }
                        sequences.insert(id.into(), bytes[1].into());
                    }
                    states.insert(id.into(), json!(bytes[0]));
                    json!({"payload_bytes":1})
                }
            }
            (_, "tick") => json!({"phase":"done","output":states.remove(id)}),
            (_, "cancel") => {
                states.remove(id);
                if m == "relocate" && plan["id"] == "src" {
                    reply = json!({"error":"source cleanup failed"})
                }
                Value::Null
            }
            (_, "load" | "unload") => json!({}),
            _ => anyhow::bail!("{mode}: unexpected {op}"),
        };
        if reply.get("error").is_none() {
            reply["ok"] = result
        }
        println!("{reply}");
        if op == "load" && m == "stall" {
            wait(&options["before_read_ms"])
        }
        if op == "unload" {
            break;
        }
    }
    if mode == "retire" {
        sleep(Duration::from_millis(50));
        fs::write("retired", "")?
    }
    Ok(())
}
fn output(value: &Value, reply: &mut Value) -> Value {
    if *value == 0 {
        *reply = json!({"error_kind":"model_output_error","error":"invalid output"})
    }
    json!({"phase":"forward","output":value})
}
