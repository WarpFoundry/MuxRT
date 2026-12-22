use super::*;

pub fn project(rows: &Value, weights: &Value) -> Result<Value> {
    let weights: Vec<Vec<f64>> = serde_json::from_value(weights.clone())?;
    let rows: Vec<Vec<f64>> = serde_json::from_value(rows.clone())?;
    anyhow::ensure!(
        !rows.is_empty() && rows.iter().all(|r| r.len() == weights[0].len()),
        "invalid vector size"
    );
    let vectors: Vec<_> = rows
        .iter()
        .map(|r| {
            let mut v: Vec<f64> = weights
                .iter()
                .map(|w| w.iter().zip(r).map(|(x, y)| x * y).sum())
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm
                }
            }
            v
        })
        .collect();
    Ok(json!({"phase":"embedding","tokens":rows.len(),"output":{"vectors":vectors}}))
}
pub fn batch(jobs: &[Value], weights: &Value) -> Value {
    Value::Array(
        jobs.iter()
            .map(|job| match project(&job["input"]["vectors"], weights) {
                Ok(mut output) => {
                    output["telemetry"] = json!({"batch_requests":jobs.len()});
                    json!({"id":job["id"],"ok":output})
                }
                Err(e) => json!({"id":job["id"],"error":e.to_string()}),
            })
            .collect(),
    )
}
