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
    assert_eq!(
        Turn::Open
            .peers(4, rows.iter())
            .iter()
            .map(|r| r.ticket())
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
}
