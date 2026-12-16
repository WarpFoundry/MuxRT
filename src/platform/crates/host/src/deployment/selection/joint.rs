//! Select one base target per deployment row before granting optional layouts.
//! Only compare already eligible plans. No package binding or probing here.
use super::Candidate;
use anyhow::Result;
use contracts::Memory;
use serde_json::{json, Value};

type Group = (bool, Vec<Candidate>);

#[derive(Default, Clone)]
struct State {
    used: Memory,
    unknown: usize,
    step_ms: u128,
    missing: u128,
    indices: Vec<usize>,
}

impl State {
    fn extend(mut self, index: usize, candidate: &Candidate, limits: &Memory) -> Option<Self> {
        for (pool, &cost) in &candidate.peak {
            if cost == 0 {
                continue;
            }
            let amount = self.used.entry(pool.clone()).or_default();
            *amount = amount.checked_add(cost)?;
            if *amount > *limits.get(pool)? {
                return None;
            }
        }
        if candidate.rank.0 == u128::MAX {
            self.unknown += 1;
        } else {
            self.step_ms += candidate.rank.0;
        }
        self.missing = self.missing.saturating_add(candidate.rank.1);
        self.indices.push(index);
        Some(self)
    }

    fn rank(&self) -> (usize, u128, u128, &[usize]) {
        (self.unknown, self.step_ms, self.missing, &self.indices)
    }

    fn fits_within(&self, other: &State) -> bool {
        self.used
            .iter()
            .all(|(d, n)| *n <= other.used.get(d).copied().unwrap_or(0))
    }
}

fn assignment(groups: &[Group], limits: &Memory, only_warm: bool) -> Option<Vec<usize>> {
    // Normally each independent winner fits and no search is necessary.
    let mut best = State::default();
    let mut fits = true;
    for (warm, choices) in groups {
        if only_warm && !warm {
            continue;
        }
        let Some(next) = best.extend(0, &choices[0], limits) else {
            fits = false;
            break;
        };
        best = next;
    }
    if fits {
        return Some(vec![0; groups.len()]);
    }

    if groups
        .iter()
        .all(|(warm, choices)| (only_warm && !warm) || choices.len() == 1)
    {
        return None;
    }

    let mut frontier = vec![State::default()];
    for (warm, choices) in groups {
        if only_warm && !warm {
            for state in &mut frontier {
                state.indices.push(0);
            }
            continue;
        }
        let mut expanded = Vec::new();
        for state in &frontier {
            for (i, candidate) in choices.iter().enumerate() {
                if let Some(next) = state.clone().extend(i, candidate, limits) {
                    expanded.push(next);
                }
            }
        }
        if expanded.is_empty() {
            return None;
        }
        expanded.sort_unstable_by(|a, b| a.rank().cmp(&b.rank()));
        frontier.clear();
        // A better ranked prefix using no more of any domain can take
        // every remaining combination that a dominated prefix could.
        for state in expanded {
            if !frontier.iter().any(|prior| prior.fits_within(&state)) {
                frontier.push(state);
            }
        }
    }
    frontier.into_iter().next().map(|s| s.indices)
}

pub(in crate::deployment) fn select(
    groups: Vec<Group>,
    inventory: &Value,
) -> Result<Vec<(bool, Value, Value)>> {
    let limits = match inventory.get("devices") {
        Some(v) if !v.is_null() => serde::Deserialize::deserialize(v)?,
        _ => Memory::default(),
    };
    // Evictable lazy workers may intentionally exceed the pool together.
    // Preserve best-effort prewarm and runtime admission when no set fits.
    let all = inventory["evict_idle_fixed"] != true;
    let indices = if all {
        assignment(&groups, &limits, false)
    } else {
        None
    }
    .or_else(|| {
        if all && groups.iter().all(|(warm, _)| *warm) {
            None
        } else {
            assignment(&groups, &limits, true)
        }
    })
    .unwrap_or_else(|| vec![0; groups.len()]);
    Ok(groups
        .into_iter()
        .zip(indices)
        .map(|((warm, mut choices), i)| {
            let mut winner = choices.swap_remove(i);
            if i != 0 {
                winner.plan["options"]["muxrt_resolution"]["joint_selection"] = json!({
                    "independent_plan": choices[0].rank.3,
                    "independent_peak_mib": choices[0].peak,
                    "selected_peak_mib": winner.peak
                });
            }
            (warm, winner.command, winner.plan)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(host: u64, device: u64, latency: u128, bytes: u128) -> Candidate {
        Candidate {
            peak: Memory::from([("host".into(), host), ("pool".into(), device)]),
            rank: (latency, bytes, 0, String::new()),
            command: Value::Null,
            plan: Value::Null,
        }
    }

    #[test]
    fn multidomain_frontier_matches_exhaustive_search() {
        let groups = vec![
            (
                true,
                vec![
                    candidate(4, 9, 1, 1),
                    candidate(5, 6, 2, 1),
                    candidate(3, 3, 5, 0),
                ],
            ),
            (
                true,
                vec![
                    candidate(5, 7, 1, 3),
                    candidate(4, 4, 2, 2),
                    candidate(2, 3, 2, 4),
                ],
            ),
            (
                true,
                vec![
                    candidate(3, 5, 2, 2),
                    candidate(4, 6, 2, 4),
                    candidate(1, 3, u128::MAX, 0),
                ],
            ),
        ];
        for host in 5..=14 {
            for pool in 8..=21 {
                let limits = Memory::from([("host".into(), host), ("pool".into(), pool)]);
                let mut feasible = Vec::new();
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            let picks = [a, b, c];
                            let choices =
                                picks.iter().enumerate().map(|(row, &i)| &groups[row].1[i]);
                            if limits
                                .iter()
                                .all(|(d, n)| choices.clone().map(|x| x.peak[d]).sum::<u64>() <= *n)
                            {
                                let unknown =
                                    choices.clone().filter(|x| x.rank.0 == u128::MAX).count();
                                let time = choices
                                    .clone()
                                    .filter(|x| x.rank.0 != u128::MAX)
                                    .map(|x| x.rank.0)
                                    .sum::<u128>();
                                let bytes = choices.map(|x| x.rank.1).sum::<u128>();
                                feasible.push((unknown, time, bytes, picks.to_vec()));
                            }
                        }
                    }
                }
                assert_eq!(
                    assignment(&groups, &limits, false),
                    feasible.into_iter().min().map(|x| x.3),
                    "{limits:?}"
                );
            }
        }
    }

    #[test]
    fn sum_overflow_cannot_look_like_a_fit() {
        let groups = vec![
            (
                true,
                vec![candidate(0, u64::MAX, 1, 0), candidate(0, 1, 2, 0)],
            ),
            (true, vec![candidate(0, 2, 1, 0)]),
        ];
        let limits = Memory::from([("pool".into(), u64::MAX)]);
        assert_eq!(assignment(&groups, &limits, false), Some(vec![1, 0]));
    }
}
