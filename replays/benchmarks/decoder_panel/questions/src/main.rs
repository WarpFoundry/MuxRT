use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::Field,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
};
use tokenizers::Tokenizer;

const DATA: &str = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8";
const TOKENIZER: &str = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42";
const Q4: &str = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e";
const Q4_DEV: &str = "1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775";
const Q4_HELD: &str = "ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac";
const PANEL: &str = "1361a4a96c49f262a391d831e3bb9d875ae83f3955799cae18b0b6a0cfbf8912";
const HOLDOUT: &str = "bb7f26fce63974983ec17eb6ef5766e9a6eeb20397d606745037a2386e188c66";
const EXCLUSIONS: &str = "212b3ac55302e5602b38d9fb3e7230400a325dca3f68b5ca948515c68d00af3e";
const LETTERS: &str = "ABCDEFGHIJ";
const SUBJECTS: [&str; 6] = [
    "business",
    "economics",
    "history",
    "math",
    "philosophy",
    "psychology",
];

fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn text(field: &Field) -> &str {
    match field {
        Field::Str(s) => s,
        _ => panic!("expected string"),
    }
}
fn number(field: &Field) -> i64 {
    match field {
        Field::Long(n) => *n,
        Field::Int(n) => i64::from(*n),
        _ => panic!("expected integer"),
    }
}
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = env::args().collect();
    let [_, dataset, tokenizer, mode, metadata] = args.as_slice() else {
        return Err(
            "expected TEST.parquet TOKENIZER.json development|holdout METADATA.json".into(),
        );
    };
    let meta = fs::read(metadata)?;
    let (source, skip): (String, BTreeSet<i64>) = match mode.as_str() {
        "development" => {
            let labels: Value = serde_json::from_slice(&meta)?;
            (
                labels["prefix"]
                    .as_str()
                    .ok_or("missing prefix")?
                    .to_string(),
                BTreeSet::new(),
            )
        }
        "holdout" if hash(&meta) == EXCLUSIONS => {
            (EXCLUSIONS.to_string(), serde_json::from_slice(&meta)?)
        }
        _ => return Err("unknown mode or wrong exclusion list".into()),
    };
    let bytes = fs::read(tokenizer)?;
    let data = fs::read(dataset)?;
    let digest = hash(&bytes);
    let q4 = digest == Q4;
    if (!q4 && digest != TOKENIZER) || hash(&data) != DATA {
        return Err("tokenizer or test split digest mismatch".into());
    }
    let tokenizer = Tokenizer::from_bytes(bytes)?;
    let mut letters = BTreeMap::new();
    for c in LETTERS.chars() {
        let enc = tokenizer.encode(c.to_string(), false)?;
        let [id] = enc.get_ids() else {
            return Err("expected one token per letter".into());
        };
        letters.insert(c, *id);
    }
    let reader = SerializedFileReader::new(bytes::Bytes::from(data))?;
    let mut groups = BTreeMap::new();
    for record in reader.get_row_iter(None)? {
        let item: BTreeMap<_, _> = record?.into_columns().into_iter().collect();
        let subject = text(&item["category"]);
        let id = number(&item["question_id"]);
        if !SUBJECTS.contains(&subject) || skip.contains(&id) {
            continue;
        }
        let key = hash(format!("muxrt-w8-v1/{id}").as_bytes());
        groups
            .entry(subject.to_owned())
            .or_insert_with(BTreeMap::new)
            .insert(key, item);
    }
    let mut rows = vec![];
    for subject in SUBJECTS {
        let quota = match (mode.as_str(), subject) {
            ("holdout", "history") => 60,
            ("holdout", "psychology") => 64,
            ("holdout", _) => 65,
            _ => 64,
        };
        let mut count = 0;
        for item in groups[subject].values() {
            let id = number(&item["question_id"]);
            let answer = text(&item["answer"]);
            let Field::ListInternal(options) = &item["options"] else {
                return Err("invalid option list".into());
            };
            let choices = options.elements().len();
            let index = usize::try_from(number(&item["answer_index"]))?;
            if !(2..=10).contains(&choices)
                || index >= choices
                || answer != &LETTERS[index..index + 1]
            {
                return Err("invalid answer".into());
            }
            let system = if q4 {
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            } else {
                ""
            };
            let mut prompt = format!("{system}<|im_start|>user\n{}", text(&item["question"]));
            for (letter, option) in LETTERS.chars().zip(options.elements()) {
                prompt.push_str(&format!("\n{letter}. {}", text(option)));
            }
            if q4 {
                prompt.push_str("\nReply with the letter only.<|im_end|>\n<|im_start|>assistant\n<think></think>The correct answer is (");
            } else {
                prompt.push_str("\nReply with the letter only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe correct answer is (");
            }
            let enc = tokenizer.encode(prompt, false)?;
            if enc.len() > 1023 {
                continue;
            }
            rows.push(json!({"id":id,"answer":answer,"subject":subject,"choices":choices,"tokens":enc.get_ids()}));
            count += 1;
            if count == quota {
                break;
            }
        }
        if count != quota {
            return Err("incomplete subject".into());
        }
    }
    let output = format!(
        "{}\n",
        json!({"data":DATA,"tokenizer":digest,"letters":letters,"source_sha256":source,"rows":rows})
    );
    let expected = match (q4, mode.as_str()) {
        (true, "development") => Q4_DEV,
        (true, _) => Q4_HELD,
        (false, "development") => PANEL,
        (false, _) => HOLDOUT,
    };
    if hash(output.as_bytes()) != expected {
        return Err("panel digest mismatch".into());
    }
    print!("{output}");
    Ok(())
}
