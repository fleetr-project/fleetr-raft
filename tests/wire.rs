//! Wire encoding of Raft messages.

#[allow(dead_code)]
mod common;

use common::{Cluster, Cmd};
use fleetr_raft::{
    Body, ConfChange, DecodeError, Entry, Membership, Message, NodeId, SnapshotChunk, WIRE_VERSION,
};
use fleetr_sim as sim;
use std::collections::BTreeSet;

fn set(ids: &[NodeId]) -> BTreeSet<NodeId> {
    ids.iter().copied().collect()
}

fn msg(body: Body) -> Message {
    Message {
        from: 1,
        to: 2,
        term: u64::MAX - 3,
        body,
    }
}

fn every_body() -> Vec<Message> {
    // Joint, so the round trip covers the new voter set in both the
    // Append-entry and Snapshot membership encodings.
    let conf = Membership {
        voters: set(&[1, 2, 3]),
        learners: set(&[9, u64::MAX]),
        new_voters: Some(set(&[3, 4])),
    };
    vec![
        msg(Body::PreVote {
            last_index: 7,
            last_term: 3,
        }),
        msg(Body::PreVoteResp { granted: true }),
        msg(Body::PreVoteResp { granted: false }),
        msg(Body::Vote {
            last_index: u64::MAX,
            last_term: 0,
        }),
        msg(Body::VoteResp { granted: true }),
        msg(Body::VoteResp { granted: false }),
        msg(Body::Append {
            prev_index: 4,
            prev_term: 2,
            entries: vec![],
            commit: 4,
        }),
        msg(Body::Append {
            prev_index: 4,
            prev_term: 2,
            entries: vec![
                Entry {
                    term: 2,
                    index: 5,
                    data: b"hello".to_vec(),
                    conf: None,
                },
                Entry {
                    term: 3,
                    index: 6,
                    data: vec![],
                    conf: Some(conf.clone()),
                },
                Entry {
                    term: 3,
                    index: 7,
                    data: vec![0, 255, 7],
                    conf: Some(Membership {
                        voters: set(&[1]),
                        learners: set(&[]),
                        new_voters: None,
                    }),
                },
            ],
            commit: 5,
        }),
        msg(Body::AppendResp {
            success: true,
            index: 9,
        }),
        msg(Body::AppendResp {
            success: false,
            index: 0,
        }),
        msg(Body::SnapshotChunk(SnapshotChunk {
            index: 100,
            term: 4,
            membership: conf,
            offset: 300,
            total: 900,
            data: vec![1; 300],
        })),
        msg(Body::SnapshotResp {
            index: 100,
            term: 4,
            received: 600,
            gap: true,
            done: false,
        }),
        msg(Body::SnapshotResp {
            index: 100,
            term: 4,
            received: 900,
            gap: false,
            done: true,
        }),
        msg(Body::ReadProbe { seq: 42 }),
        msg(Body::ReadProbeResp { seq: 43 }),
        msg(Body::TimeoutNow),
    ]
}

#[test]
fn wire_round_trips_every_body() {
    for m in every_body() {
        let bytes = m.encode();
        assert_eq!(bytes[0], WIRE_VERSION);
        assert_eq!(Message::decode(&bytes), Ok(m.clone()), "{m:?}");
    }
}

#[test]
fn wire_rejects_malformed_input() {
    for m in every_body() {
        let bytes = m.encode();
        for n in 0..bytes.len() {
            assert!(
                Message::decode(&bytes[..n]).is_err(),
                "prefix of {n}/{} bytes accepted for {m:?}",
                bytes.len()
            );
        }
        let mut bad = bytes.clone();
        bad[0] = WIRE_VERSION + 1;
        assert_eq!(
            Message::decode(&bad),
            Err(DecodeError::BadVersion(WIRE_VERSION + 1))
        );
        // Byte 25 is the body tag (version + three u64).
        let mut bad = bytes.clone();
        bad[25] = 200;
        assert_eq!(Message::decode(&bad), Err(DecodeError::BadTag(200)));
        let mut bad = bytes;
        bad.push(0);
        assert_eq!(Message::decode(&bad), Err(DecodeError::TrailingBytes));
    }
}

#[test]
fn wire_rejects_oversized_lengths_without_allocating() {
    // An Append claiming u32::MAX entries, and a Snapshot claiming u32::MAX
    // bytes of data, in a few dozen bytes of input.
    let mut append = msg(Body::Append {
        prev_index: 0,
        prev_term: 0,
        entries: vec![],
        commit: 0,
    })
    .encode();
    let n = append.len();
    append[n - 4..].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_eq!(Message::decode(&append), Err(DecodeError::Truncated));

    let mut snap = msg(Body::SnapshotChunk(SnapshotChunk {
        index: 0,
        term: 0,
        membership: Membership {
            voters: set(&[1]),
            learners: set(&[]),
            new_voters: None,
        },
        offset: 0,
        total: 0,
        data: vec![],
    }))
    .encode();
    let n = snap.len();
    snap[n - 4..].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_eq!(Message::decode(&snap), Err(DecodeError::Truncated));

    // A non-0/1 flag is malformed, not "true".
    let mut resp = msg(Body::VoteResp { granted: true }).encode();
    let n = resp.len();
    resp[n - 1] = 2;
    assert_eq!(Message::decode(&resp), Err(DecodeError::BadTag(2)));
}

#[test]
fn wire_rejects_invalid_memberships() {
    // Memberships no ConfChange sequence can produce are refused at decode
    // time, in both the Snapshot and the Append-entry positions, instead of
    // being installed as the configuration in effect.
    let invalid = [
        // Empty voter set: no majority exists under it.
        Membership {
            voters: set(&[]),
            learners: set(&[]),
            new_voters: None,
        },
        // Empty joint new set.
        Membership {
            voters: set(&[1]),
            learners: set(&[]),
            new_voters: Some(set(&[])),
        },
        // Learner duplicating an old-set voter.
        Membership {
            voters: set(&[1, 2]),
            learners: set(&[2]),
            new_voters: None,
        },
        // Learner duplicating a new-set voter.
        Membership {
            voters: set(&[1, 2]),
            learners: set(&[3]),
            new_voters: Some(set(&[2, 3])),
        },
        // Joint new set identical to the old set.
        Membership {
            voters: set(&[1, 2]),
            learners: set(&[]),
            new_voters: Some(set(&[1, 2])),
        },
    ];
    for m in invalid {
        let snap = msg(Body::SnapshotChunk(SnapshotChunk {
            index: 10,
            term: 2,
            membership: m.clone(),
            offset: 0,
            total: 0,
            data: vec![],
        }));
        assert_eq!(
            Message::decode(&snap.encode()),
            Err(DecodeError::BadMembership),
            "snapshot {m:?}"
        );
        let append = msg(Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![Entry {
                term: 2,
                index: 1,
                data: vec![],
                conf: Some(m.clone()),
            }],
            commit: 0,
        });
        assert_eq!(
            Message::decode(&append.encode()),
            Err(DecodeError::BadMembership),
            "append {m:?}"
        );
    }

    // Duplicate member ids within one set cannot be produced by encoding a
    // Membership (the sets deduplicate), so craft the bytes by hand: a
    // Snapshot whose voter set is [1, 1], learner set [9, 9], and joint
    // new set [2, 2] respectively.
    fn snapshot_bytes(voters: &[u64], learners: &[u64], new: Option<&[u64]>) -> Vec<u8> {
        let mut w = vec![WIRE_VERSION];
        for v in [1u64, 2, 3] {
            w.extend_from_slice(&v.to_be_bytes());
        }
        w.push(6); // Snapshot tag
        w.extend_from_slice(&10u64.to_be_bytes());
        w.extend_from_slice(&2u64.to_be_bytes());
        let put_set = |w: &mut Vec<u8>, ids: &[u64]| {
            w.extend_from_slice(&(ids.len() as u32).to_be_bytes());
            for id in ids {
                w.extend_from_slice(&id.to_be_bytes());
            }
        };
        put_set(&mut w, voters);
        put_set(&mut w, learners);
        match new {
            None => w.push(0),
            Some(ids) => {
                w.push(1);
                put_set(&mut w, ids);
            }
        }
        w.extend_from_slice(&0u64.to_be_bytes()); // offset
        w.extend_from_slice(&0u64.to_be_bytes()); // total
        w.extend_from_slice(&0u32.to_be_bytes());
        w
    }
    for bytes in [
        snapshot_bytes(&[1, 1], &[], None),
        snapshot_bytes(&[1], &[9, 9], None),
        snapshot_bytes(&[1], &[], Some(&[2, 2])),
    ] {
        assert_eq!(
            Message::decode(&bytes),
            Err(DecodeError::BadMembership),
            "{bytes:?}"
        );
    }
    // The same shape without duplicates still decodes.
    assert!(Message::decode(&snapshot_bytes(&[1], &[9], Some(&[2, 3]))).is_ok());
}

/// Drive a 3-node cluster (plus a spare host for the membership change)
/// through the shared `fleetr-sim` harness in `tests/common`, with seeded
/// message faults (drop, duplicate, delay/reorder) and every sent message
/// passed through the wire encoding. The scenario still covers a snapshot
/// for a node that missed compacted entries and an `AddLearner` change
/// whose `conf: Some(..)` entry crosses the wire; the shared checker also
/// asserts the usual safety properties throughout.
///
/// The per-kind `encoded == sent` assertion is what catches a host that
/// skips the encoding for one message kind: such a kind would be sent but
/// never counted as encoded. A field corrupted by encode/decode is caught
/// by the exact round-trip assertion in the host.
#[test]
fn wire_round_trips_simulated_traffic() {
    let faults = sim::Faults {
        drop: 100,
        duplicate: 50,
        max_delay: 4,
        ..sim::Faults::NONE
    };
    let mut c = Cluster::with_pool_wire(3, 4, 17, faults, true);
    c.workload = false;
    // Node 3 is cut off until its missed entries are compacted away.
    c.isolate(3, true);
    c.drive_until(
        2000,
        "a leader among the reachable nodes",
        |_| Ok(()),
        |c| c.leader().is_some_and(|l| l != 3),
    )
    .unwrap();
    let leader = c.leader().expect("leader");
    for _ in 0..10 {
        c.propose(leader).unwrap();
    }
    c.drive_until(
        2000,
        "proposals committed",
        |c| c.propose_at_leader(),
        |c| c.committed().len() >= 11,
    )
    .unwrap();
    // AddLearner(4): its conf entry crosses the wire to the spare host.
    // Retried at whoever leads, since a conf proposal can be refused while
    // an earlier change is uncommitted or its leader is deposed.
    c.drive_until(
        3000,
        "AddLearner(4) committed",
        |c| {
            c.propose_conf(ConfChange::AddLearner(4))?;
            c.propose_at_leader()
        },
        |c| {
            c.committed_membership()
                .is_some_and(|m| m.learners.contains(&4))
        },
    )
    .unwrap();
    c.drive_until(
        2000,
        "a ReadIndex read served",
        |c| match c.leader() {
            Some(l) => c.read(l),
            None => Ok(()),
        },
        |c| c.stats().reads_served >= 1,
    )
    .unwrap();
    // Compact the leader's log (data is opaque to Raft), then reconnect the
    // lagging node so it needs a snapshot. Re-compacting at whoever leads
    // covers a leader change after the heal; the snapshot kind is counted
    // when sent, even if that copy is then dropped.
    if let Some(l) = c.leader() {
        c.command(l, Cmd::Compact).unwrap();
    }
    c.isolate(3, false);
    c.drive_until(
        3000,
        "node 3 caught up via snapshot",
        |c| match c.leader() {
            Some(l) => c.command(l, Cmd::Compact),
            None => Ok(()),
        },
        |c| c.sent("snapshot") > 0 && c.applied(3) == c.committed(),
    )
    .unwrap();

    let st = c.sim.stats();
    assert!(
        st.dropped > 0 && st.duplicated > 0 && st.reordered > 0,
        "message faults never fired: {st:?}"
    );
    assert!(
        c.delivered() > 50,
        "only {} messages delivered",
        c.delivered()
    );
    for kind in [
        "prevote",
        "prevote_resp",
        "vote",
        "vote_resp",
        "append",
        "append_conf",
        "heartbeat",
        "append_resp",
        "snapshot",
        "snapshot_resp",
        "read_probe",
        "read_probe_resp",
    ] {
        assert!(c.sent(kind) > 0, "traffic never carried {kind}");
        assert_eq!(
            c.encoded(kind),
            c.sent(kind),
            "not every {kind} message passed through the wire encoding"
        );
    }
}

fn hex(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Pins the byte layout: a change that encode and decode agree on still
/// breaks every peer running the previous build, so round trips cannot catch
/// it. Changing these vectors means changing `WIRE_VERSION`.
#[test]
fn wire_layout_is_stable() {
    let append = msg_at(
        1,
        2,
        3,
        Body::Append {
            prev_index: 4,
            prev_term: 5,
            entries: vec![Entry {
                term: 6,
                index: 7,
                data: b"ab".to_vec(),
                conf: Some(Membership {
                    voters: set(&[1, 2]),
                    learners: set(&[9]),
                    new_voters: Some(set(&[2, 3])),
                }),
            }],
            commit: 8,
        },
    );
    let snapshot = msg_at(
        1,
        2,
        3,
        Body::SnapshotChunk(SnapshotChunk {
            index: 10,
            term: 2,
            membership: Membership {
                voters: set(&[1]),
                learners: set(&[]),
                new_voters: None,
            },
            offset: 0,
            total: 2,
            data: vec![0xAA, 0xBB],
        }),
    );
    const HEAD: &str = "04 0000000000000001 0000000000000002 0000000000000003";
    // Membership ends voters, learners, joint flag, and the new voter set
    // when joint.
    let append_hex = format!(
        "{HEAD} 04 0000000000000004 0000000000000005 0000000000000008 00000001 \
         0000000000000006 0000000000000007 00000002 6162 01 \
         00000002 0000000000000001 0000000000000002 00000001 0000000000000009 \
         01 00000002 0000000000000002 0000000000000003"
    );
    let snapshot_hex = format!(
        "{HEAD} 06 000000000000000a 0000000000000002 \
         00000001 0000000000000001 00000000 00 \
         0000000000000000 0000000000000002 00000002 aabb"
    );
    assert_eq!(append.encode(), hex(&append_hex));
    assert_eq!(Message::decode(&hex(&append_hex)), Ok(append.clone()));
    assert_eq!(snapshot.encode(), hex(&snapshot_hex));
    assert_eq!(Message::decode(&hex(&snapshot_hex)), Ok(snapshot.clone()));

    // Version 3 (pre-TimeoutNow) bytes of the same messages still decode.
    const HEAD_V3: &str = "03 0000000000000001 0000000000000002 0000000000000003";
    let append_v3 = append_hex.replacen(HEAD, HEAD_V3, 1);
    assert_eq!(Message::decode(&hex(&append_v3)), Ok(append.clone()));
    // Tag 10 did not exist before version 4.
    let timeout_v3 = format!("{HEAD_V3} 0a");
    assert_eq!(
        Message::decode(&hex(&timeout_v3)),
        Err(DecodeError::BadTag(10))
    );

    // Older versions still decode: version 2 sent the whole snapshot in
    // one message (read here as a single complete chunk), and version 1
    // (pre-joint) memberships read as non-joint. These are the exact
    // bytes previous builds produced for the snapshot above and for an
    // Append carrying a plain membership.
    const HEAD_V2: &str = "02 0000000000000001 0000000000000002 0000000000000003";
    let snapshot_v2 = format!(
        "{HEAD_V2} 06 000000000000000a 0000000000000002 \
         00000001 0000000000000001 00000000 00 00000002 aabb"
    );
    assert_eq!(Message::decode(&hex(&snapshot_v2)), Ok(snapshot.clone()));
    const HEAD_V1: &str = "01 0000000000000001 0000000000000002 0000000000000003";
    let snapshot_v1 = format!(
        "{HEAD_V1} 06 000000000000000a 0000000000000002 \
         00000001 0000000000000001 00000000 00000002 aabb"
    );
    assert_eq!(Message::decode(&hex(&snapshot_v1)), Ok(snapshot));
    let append_v1 = format!(
        "{HEAD_V1} 04 0000000000000004 0000000000000005 0000000000000008 00000001 \
         0000000000000006 0000000000000007 00000002 6162 01 \
         00000002 0000000000000001 0000000000000002 00000001 0000000000000009"
    );
    let mut plain = append.clone();
    if let Body::Append { entries, .. } = &mut plain.body {
        entries[0].conf.as_mut().unwrap().new_voters = None;
    }
    assert_eq!(Message::decode(&hex(&append_v1)), Ok(plain));

    // Fixed-width bodies, with distinct field values so a swap shows.
    let fixed = [
        (
            Body::PreVote {
                last_index: 0x11,
                last_term: 0x22,
            },
            "00 0000000000000011 0000000000000022",
        ),
        (Body::PreVoteResp { granted: true }, "01 01"),
        (
            Body::Vote {
                last_index: 0x33,
                last_term: 0x44,
            },
            "02 0000000000000033 0000000000000044",
        ),
        (Body::VoteResp { granted: false }, "03 00"),
        (
            Body::AppendResp {
                success: true,
                index: 0x55,
            },
            "05 01 0000000000000055",
        ),
        (
            Body::SnapshotResp {
                index: 0x11,
                term: 0x22,
                received: 0x33,
                gap: true,
                done: false,
            },
            "09 0000000000000011 0000000000000022 0000000000000033 01 00",
        ),
        (Body::ReadProbe { seq: 0x66 }, "07 0000000000000066"),
        (Body::ReadProbeResp { seq: 0x77 }, "08 0000000000000077"),
        (Body::TimeoutNow, "0a"),
    ];
    for (body, tail) in fixed {
        let m = msg_at(1, 2, 3, body);
        let bytes = hex(&format!("{HEAD} {tail}"));
        assert_eq!(m.encode(), bytes, "{m:?}");
        assert_eq!(Message::decode(&bytes), Ok(m));
    }

    // Tag byte of every body, at offset 25 (version + three u64).
    let tags: Vec<u8> = every_body().iter().map(|m| m.encode()[25]).collect();
    assert_eq!(tags, [0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 9, 9, 7, 8, 10]);
    assert_eq!(WIRE_VERSION, 4);
}

fn msg_at(from: NodeId, to: NodeId, term: u64, body: Body) -> Message {
    Message {
        from,
        to,
        term,
        body,
    }
}
