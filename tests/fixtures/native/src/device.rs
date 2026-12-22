use super::*;
use sha2::{Digest, Sha256};

pub fn dispatch(frame: &Value) -> Result<Value> {
    Ok(match frame["op"].as_str().unwrap() {
        "hello" => json!({"abi":1,"id":"fixture","family":"fixture","class":"cpu",
 "interfaces":["fingerprint","builder","executor","operators"],
 "builders":[{"name":"fixture","version":"1","source_formats":["muxrt.reference"],"program_format":"muxrt.fixture.program"}],
 "program_formats":["muxrt.fixture.program"],"operators":[{"contract":"paged_attn@1","implementation":"fixture_attention","dtypes":["float32"],"layouts":["paged"]}]}),
        "discover" => {
            let mut inv = frame["inventory"].clone();
            if inv["devices"].is_null() {
                inv["devices"] = json!([])
            }
            inv["devices"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id":"fixture:0","family":"fixture"}));
            inv
        }
        "fingerprint" => {
            json!({"vendor":"muxrt","arch":env::consts::ARCH,"runtime":"fixture","driver":env::var("FIXTURE_DRIVER").unwrap_or("1".into())})
        }
        "bind" => {
            json!({"program":"/bin/true","args":["--program",frame["program"]],"env":{},"profile_identity_args":null})
        }
        "build" => build(&frame["request"])?,
        op => anyhow::bail!("unknown op {op}"),
    })
}
fn build(r: &Value) -> Result<Value> {
    let source = &r["source"];
    let graph = fs::read(path(&source["path"]))?;
    anyhow::ensure!(
        format!("sha256:{:x}", Sha256::digest(&graph)) == source["digest"],
        "source graph does not match its digest"
    );
    let out = path(&r["output"]);
    fs::write(out.join("graph.json"), graph)?;
    let mut files = vec![String::from("graph.json")];
    let buckets = r["buckets"].as_array().unwrap();
    for (i, b) in buckets.iter().enumerate() {
        let name = format!("bucket-{b}.json");
        fs::write(
            out.join(&name),
            json!({"bucket":b,"state_spec":r["state_spec"]}).to_string(),
        )?;
        files.push(name);
        println!("{}", json!({"event":{"ready":[b]}}));
        println!(
            "{}",
            json!({"event":{"progress":(i+1) as f64/buckets.len() as f64,"note":format!("bucket {b}")}})
        );
    }
    let manifest = json!({"abi":1,"format":"muxrt.fixture.program","builder":"fixture","builder_version":"1","fingerprint":r["fingerprint_digest"],"source_digest":source["digest"],"state_spec_digest":r["state_spec_digest"],"buckets":buckets,"files":files});
    fs::write(out.join("program.json"), manifest.to_string())?;
    Ok(manifest)
}
