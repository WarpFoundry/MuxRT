use instance_batch::{Offer, Row, Turn};
use serde_json::json;

struct Session(u64, Option<Offer>);
impl Row for Session {
    fn ticket(&self) -> u64 {
        self.0
    }
    fn offer(&self) -> Option<&Offer> {
        self.1.as_ref()
    }
}

#[test]
fn proposal_prefixes_fit_the_instance_without_a_dispatcher() {
    let plan = serde_json::from_value(json!({
        "id":"x","model":"m","plugin":"p","tasks":["read"],"compute":["queue"],
        "resident_mib":{},"work_mib":{},"session_mib":{}
    }))
    .unwrap();
    let row = |ticket, key: &str, units| {
        Session(
            ticket,
            Offer::from_progress(
                &plan,
                Some(key.into()),
                &json!({"next_batch_work":{"units":units,"limit":8}}),
            ),
        )
    };
    let leader = row(0, "read", 2);
    let rows = [
        row(4, "read", 2),
        row(2, "read", 6),
        row(1, "read", 3),
        row(3, "other", 1),
        Session(5, None),
    ];
    let turn = Turn::Resume(leader.offer().unwrap());
    for (width, expected) in [(1, vec![]), (2, vec![1]), (3, vec![1, 4]), (8, vec![1, 4])] {
        let peers = turn.peers(width, rows.iter());
        assert_eq!(
            peers.iter().map(|r| r.ticket()).collect::<Vec<_>>(),
            expected
        );
    }
    // Admission can reject the first proposal without spending the last
    // slot. A later row may consume all six remaining units instead.
    let (budget, proposals) = turn.proposals(2, rows.iter());
    assert_eq!(
        proposals.iter().map(|r| r.ticket()).collect::<Vec<_>>(),
        [1, 2, 4]
    );
    let tentative = budget.including(proposals[0]).unwrap();
    assert_eq!(tentative.remaining(), 0);
    assert!(tentative.including(proposals[1]).is_none());
    assert_eq!(budget.including(proposals[1]).unwrap().remaining(), 0);
    assert_eq!(
        Turn::Open
            .peers(4, rows.iter())
            .iter()
            .map(|r| r.ticket())
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
}

#[test]
fn padded_width_charges_every_row_at_the_longest_length() {
    let plan = serde_json::from_value(json!({
        "id":"x","model":"m","plugin":"p","tasks":["read"],"compute":["queue"],
        "resident_mib":{},"work_mib":{},"session_mib":{}
    }))
    .unwrap();
    let row = |ticket, units: u64, field: &str, limit: u64| {
        Session(
            ticket,
            Offer::from_progress(
                &plan,
                Some("read".into()),
                &json!({"next_batch_work":{"units":units,(field):limit}}),
            ),
        )
    };
    let padded = |ticket, units, limit| row(ticket, units, "padded_limit", limit);
    let leader = padded(0, 2, u64::MAX);
    let rows = [
        row(1, 1, "limit", 100),
        padded(2, u64::MAX, u64::MAX),
        padded(3, 4, 12),
        padded(4, 5, 14),
        padded(5, 2, 11),
        padded(6, 3, 12),
        padded(7, 1, 100),
    ];
    // The second accepted row raises the cost of the first to 4. Once
    // its ceiling of 12 applies, only one more row can join this turn.
    let turn = Turn::Resume(leader.offer().unwrap());
    for (width, expected) in [(2, vec![3]), (3, vec![3, 6]), (8, vec![3, 6])] {
        let peers = turn.peers(width, rows.iter().rev());
        assert_eq!(
            peers.iter().map(|r| r.ticket()).collect::<Vec<_>>(),
            expected
        );
    }
}
