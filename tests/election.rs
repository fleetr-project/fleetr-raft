//! Election liveness of a 3-node cluster whose seeds differ only in the
//! lowest bit (fleetr-raft#13).
//!
//! The network is the lock-step kind: every node ticks, then messages are
//! delivered in rounds (everything sent in a round arrives before any reply is
//! sent). One-at-a-time delivery breaks the symmetry between nodes with equal
//! timeouts and cannot expose the bug, so the order matters here.

use fleetr_raft::{Config, Input, Message, Node, NodeId, Role};
use std::collections::VecDeque;

/// Runs 3 voters with the given seeds. `cut` isolates that node from tick 0, or
/// (when `None`) isolates whichever node leads first. Returns the leader that
/// emerges among the connected nodes after the cut, within `max_ticks`.
fn second_leader(seeds: [u64; 3], mut cut: Option<NodeId>, max_ticks: u32) -> Option<NodeId> {
    let voters = vec![1, 2, 3];
    let mut nodes: Vec<Node> = voters
        .iter()
        .map(|&id| {
            Node::new(Config {
                id,
                voters: voters.clone(),
                election_ticks: 10,
                heartbeat_ticks: 2,
                seed: seeds[id as usize - 1],
            })
        })
        .collect();
    let isolate_first = cut.is_none();
    let mut q: VecDeque<Message> = VecDeque::new();
    for _ in 0..max_ticks {
        for n in nodes.iter_mut() {
            if Some(n.id()) != cut {
                q.extend(n.step(Input::Tick).messages);
            }
        }
        while !q.is_empty() {
            let round: Vec<Message> = q.drain(..).collect();
            for m in round {
                if Some(m.to) == cut || Some(m.from) == cut {
                    continue;
                }
                q.extend(nodes[m.to as usize - 1].step(Input::Message(m)).messages);
            }
        }
        let leader = nodes
            .iter()
            .find(|n| Some(n.id()) != cut && n.role() == Role::Leader)
            .map(|n| n.id());
        match (cut, leader) {
            (None, Some(l)) if isolate_first => cut = Some(l),
            (Some(_), Some(l)) if !isolate_first || cut != Some(l) => return Some(l),
            _ => {}
        }
    }
    None
}

#[test]
fn seeds_2_and_3_elect_after_seed_1_is_isolated() {
    // Only nodes 2 and 3 (seeds 2 and 3) compete.
    let l = second_leader([1, 2, 3], Some(1), 500);
    assert!(matches!(l, Some(2 | 3)), "no leader among seeds 2 and 3");
}

#[test]
fn seeds_elect_a_new_leader_after_the_first_is_isolated() {
    for seeds in [[1, 2, 3], [2, 3, 1], [3, 2, 1], [1, 3, 2]] {
        let l = second_leader(seeds, None, 500);
        assert!(l.is_some(), "no second leader for seeds {seeds:?}");
    }
}
