//! Compare packed openings within the existing ticket window. The common
//! prefix is mandatory. Only the current round is a scheduling proposal.
use contracts::OpeningWork;
use serde_json::Value;

const WINDOW: usize = 8;

/// Return a mask including the leader and the complete FIFO prefix, only
/// if a different first batch leaves fewer FIFO rounds for the same peers.
pub fn packed_opening<'a>(
    rule: &OpeningWork,
    inputs: impl Iterator<Item = &'a Value>,
) -> Option<u8> {
    if rule.padded || !rule.pack {
        return None;
    }
    let mut lengths = [0; WINDOW];
    let mut len = 0;
    for input in inputs {
        *lengths.get_mut(len)? = rule.units(input)?;
        len += 1;
    }
    select(&lengths[..len], rule.limit.get())
}

fn select(rows: &[u64], limit: u64) -> Option<u8> {
    if rows.len() < 3 || rows.iter().any(|&n| n == 0 || n > limit) {
        return None;
    }
    let mut free = limit;
    let mut prefix = 0;
    for &n in rows {
        if n > free {
            break;
        }
        free -= n;
        prefix += 1;
    }
    // The first non-fitting request stays at the head of the remainder.
    if prefix + 1 >= rows.len() || free == 0 {
        return None;
    }
    let suffix = &rows[prefix..];
    let rounds = |mask: usize| {
        let mut left = 0;
        let mut count = 0;
        let mut space = free;
        for (i, &n) in suffix.iter().enumerate() {
            if mask & (1 << i) != 0 {
                space = space.checked_sub(n)?;
                continue;
            }
            if left < n {
                left = limit;
                count += 1;
            }
            left -= n;
        }
        Some(count)
    };
    let baseline = rounds(0)?;
    if baseline == 1 {
        return None;
    }
    // Prefer fewer bypasses on ties, then the earliest finishing window.
    let (_, _, mask) = (2..1 << suffix.len())
        .step_by(2)
        .filter_map(|mask| Some((rounds(mask)?, mask.count_ones(), mask)))
        .filter(|&(count, _, _)| count < baseline)
        .min()?;
    Some(((mask << prefix) | ((1 << prefix) - 1)) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_windows_fail_closed_on_unknown_shapes_or_oversize_queues() {
        let mut rule: OpeningWork = serde_json::from_value(serde_json::json!({
            "pointer":"/input","limit":4,"padded":false
        }))
        .unwrap();
        let inputs = [2, 4, 1, 1, 1, 1, 1, 1, 1].map(|n| serde_json::json!({"input":vec![0;n]}));
        assert_eq!(packed_opening(&rule, inputs[..4].iter()), None);
        rule.pack = true;
        assert_eq!(packed_opening(&rule, inputs[..4].iter()), Some(13));
        assert_eq!(packed_opening(&rule, inputs.iter()), None);
        assert_eq!(
            packed_opening(&rule, inputs[..4].iter().chain([&Value::Null])),
            None
        );
        rule.padded = true;
        assert_eq!(packed_opening(&rule, inputs[..4].iter()), None);
    }

    #[test]
    fn avoid_unnecessary_bypass_and_handle_extreme_sizes() {
        assert_eq!(select(&[128, 192, 64, 64], 256), Some(0b0101));
        assert_eq!(select(&[32, 256, 96, 128], 256), Some(0b1101));
        assert_eq!(select(&[128, 192, 64], 256), None);
        assert_eq!(select(&[128, 192, 0, 64], 256), None);
        assert_eq!(select(&[128, 257, 1, 64], 256), None);
        assert_eq!(select(&[u64::MAX - 1, u64::MAX, 1], u64::MAX), Some(5));
    }

    #[test]
    fn compare_every_four_row_window_to_an_independent_partition_oracle() {
        for mut encoded in 0..4096 {
            let rows: [u64; 4] = std::array::from_fn(|_| {
                let n = encoded % 8 + 1;
                encoded /= 8;
                n
            });
            let prefix = (1..=4)
                .take_while(|&k| rows[..k].iter().sum::<u64>() <= 8)
                .last()
                .unwrap();
            let required = (1u8 << prefix) - 1;
            let cost = |mask: u8| {
                let mut used = 0;
                let mut tail = Vec::new();
                for (i, &n) in rows.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        used += n;
                    } else {
                        tail.push(n);
                    }
                }
                if used > 8 {
                    return 99;
                }
                if tail.is_empty() {
                    return 1;
                }
                if tail.iter().sum::<u64>() <= 8 {
                    return 2;
                }
                if (1..tail.len()).any(|k| {
                    tail[..k].iter().sum::<u64>() <= 8 && tail[k..].iter().sum::<u64>() <= 8
                }) {
                    return 3;
                }
                4
            };
            let best = (1..16)
                .filter(|m| m & required == required)
                .map(cost)
                .min()
                .unwrap();
            let selected = select(&rows, 8);
            assert_eq!(selected.is_some(), best < cost(required));
            let mask = selected.unwrap_or(required);
            assert_eq!(mask & required, required);
            assert_eq!(cost(mask), best);
        }
    }
}
