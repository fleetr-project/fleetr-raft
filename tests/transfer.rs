//! Leadership transfer (fleetr-raft#34): a leader hands leadership to a
//! caught-up voter with TimeoutNow and steps down, waits for a lagging
//! target to catch up first, and refuses or expires transfers that cannot
//! complete, so a dead or partitioned target never wedges the cluster.
//!
//! The network is a queue the test delivers by hand; `cut` isolates one
//! node (its messages are dropped both ways) until the test heals it.
//! Delivering without ticking proves the target campaigns on TimeoutNow,
//! not on an election timeout.

use fleetr_raft::{
    Body, ConfChange, Config, Input, Message, Node, NodeId, Output, Role, TransferOutcome,
    TransferRefusal,
};
use std::collections::VecDeque;

struct Cluster {
    nodes: Vec<Node>,
    queue: VecDeque<Message>,
    cut: Option<NodeId>,
    /// Every transfer outcome any node reported, in order.
    outcomes: Vec<TransferOutcome>,
    /// Total messages any node counted as rejected.
    rejected: u32,
}

impl Cluster {
    fn new(n: u64) -> Self {
        let voters: Vec<NodeId> = (1..=n).collect();
        Cluster {
            nodes: voters
                .iter()
                .map(|&id| {
                    Node::new(Config {
                        id,
                        voters: voters.clone(),
                        election_ticks: 10,
                        heartbeat_ticks: 2,
                        seed: id * 7919,
                    })
                })
                .collect(),
            queue: VecDeque::new(),
            cut: None,
            outcomes: Vec::new(),
            rejected: 0,
        }
    }

    fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize - 1]
    }

    fn leader(&self) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|n| n.role() == Role::Leader && Some(n.id()) != self.cut)
            .map(|n| n.id())
    }

    fn feed(&mut self, id: NodeId, input: Input) -> Output {
        let out = self.nodes[id as usize - 1].step(input);
        if let Some(t) = out.transfer {
            self.outcomes.push(t);
        }
        self.rejected += out.rejected;
        self.queue.extend(out.messages.iter().cloned());
        out
    }

    /// Deliver queued messages (dropping the cut node's) until none are
    /// left. No node ticks.
    fn deliver(&mut self) {
        while let Some(m) = self.queue.pop_front() {
            if Some(m.to) == self.cut || Some(m.from) == self.cut {
                continue;
            }
            self.feed(m.to, Input::Message(m));
        }
    }

    fn tick(&mut self) {
        for id in 1..=self.nodes.len() as NodeId {
            if Some(id) != self.cut {
                self.feed(id, Input::Tick);
            }
        }
        self.deliver();
    }

    fn tick_until(&mut self, max: u32, what: &str, mut done: impl FnMut(&Self) -> bool) {
        for _ in 0..max {
            if done(self) {
                return;
            }
            self.tick();
        }
        assert!(done(self), "not reached within {max} ticks: {what}");
    }

    /// Elect a leader and commit one entry everywhere reachable.
    fn elect_and_commit(&mut self) -> NodeId {
        self.tick_until(200, "a leader", |c| c.leader().is_some());
        let leader = self.leader().unwrap();
        let out = self.feed(leader, Input::Propose(b"entry".to_vec()));
        assert!(out.proposed.is_some());
        self.deliver();
        self.tick_until(200, "entry committed at leader", |c| {
            c.node(leader).commit() >= 2
        });
        leader
    }

    fn follower(&self, leader: NodeId) -> NodeId {
        (1..=self.nodes.len() as NodeId)
            .find(|&id| id != leader && Some(id) != self.cut)
            .unwrap()
    }
}

#[test]
fn transfer_to_caught_up_voter_makes_it_leader_without_a_timeout() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    // Make sure the leader has heard the target's acknowledgement, so the
    // target is known caught up.
    c.tick_until(50, "target caught up", |c| {
        c.node(target).last_index() == c.node(leader).last_index()
    });
    c.deliver();
    let term = c.node(leader).term();

    let out = c.feed(leader, Input::TransferLeadership { to: target });
    assert_eq!(out.transfer, Some(TransferOutcome::Sent));
    assert!(
        out.messages
            .iter()
            .any(|m| m.to == target && m.body == Body::TimeoutNow),
        "TimeoutNow sent to the target: {:?}",
        out.messages
    );
    // The old leader steps down at once and refuses proposals.
    assert_eq!(c.node(leader).role(), Role::Follower);
    let out = c.feed(leader, Input::Propose(b"late".to_vec()));
    assert_eq!(out.proposed, None);

    // Delivery alone (no ticks, so no election timeout can fire) makes
    // the target leader in the next term.
    c.deliver();
    assert_eq!(c.node(target).role(), Role::Leader);
    assert_eq!(c.node(target).term(), term + 1);
    assert_eq!(c.leader(), Some(target));
}

#[test]
fn transfer_refusals_are_distinguishable() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let follower = c.follower(leader);

    // On a follower.
    let out = c.feed(follower, Input::TransferLeadership { to: leader });
    assert_eq!(
        out.transfer,
        Some(TransferOutcome::Refused(TransferRefusal::NotLeader))
    );
    // To itself.
    let out = c.feed(leader, Input::TransferLeadership { to: leader });
    assert_eq!(
        out.transfer,
        Some(TransferOutcome::Refused(TransferRefusal::SelfTransfer))
    );
    // To a non-member.
    let out = c.feed(leader, Input::TransferLeadership { to: 99 });
    assert_eq!(
        out.transfer,
        Some(TransferOutcome::Refused(TransferRefusal::NotVoter))
    );
    assert_eq!(
        c.node(leader).role(),
        Role::Leader,
        "refusals change nothing"
    );

    // To a learner: add node 4 as a learner first.
    let mut c = Cluster::new(4);
    // Node 4 starts as a voter in this harness; demote it instead, which
    // is the same membership shape (a learner) for the refusal.
    let leader = c.elect_and_commit();
    let learner = c.follower(leader);
    let out = c.feed(leader, Input::ProposeConf(ConfChange::Demote(learner)));
    assert!(out.proposed.is_some(), "demote proposed");
    c.deliver();
    c.tick_until(100, "demote committed", |c| {
        c.node(leader).membership().learners.contains(&learner)
            && c.node(leader).commit() >= c.node(leader).last_index()
    });
    let out = c.feed(leader, Input::TransferLeadership { to: learner });
    assert_eq!(
        out.transfer,
        Some(TransferOutcome::Refused(TransferRefusal::NotVoter))
    );
}

#[test]
fn lagging_target_catches_up_before_timeout_now() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    // Isolate the target, then commit more entries without it.
    c.cut = Some(target);
    for i in 0..3 {
        let out = c.feed(leader, Input::Propose(vec![i]));
        assert!(out.proposed.is_some());
        c.deliver();
    }
    c.tick_until(100, "entries committed without target", |c| {
        c.node(leader).commit() == c.node(leader).last_index()
    });
    assert!(c.node(target).last_index() < c.node(leader).last_index());

    // Heal, but do not tick: the transfer must wait for catch-up, refuse
    // proposals meanwhile, and complete on the acknowledgement alone.
    c.cut = None;
    let out = c.feed(leader, Input::TransferLeadership { to: target });
    assert_eq!(out.transfer, Some(TransferOutcome::WaitingForCatchUp));
    assert_eq!(
        c.node(leader).role(),
        Role::Leader,
        "still leading while waiting"
    );
    let out = c.feed(leader, Input::Propose(b"blocked".to_vec()));
    assert_eq!(out.proposed, None, "proposals refused during catch-up");
    let out = c.feed(
        leader,
        Input::TransferLeadership {
            to: c.follower(leader),
        },
    );
    // The other follower is the target itself here only if it is first;
    // either way a second transfer is refused while one waits.
    assert_eq!(
        out.transfer,
        Some(TransferOutcome::Refused(TransferRefusal::AlreadyInProgress))
    );

    c.deliver();
    assert!(
        c.outcomes.contains(&TransferOutcome::Sent),
        "transfer completed after catch-up: {:?}",
        c.outcomes
    );
    assert_eq!(c.node(target).role(), Role::Leader);
    assert_eq!(c.node(target).last_index(), c.node(leader).last_index());
}

#[test]
fn partitioned_target_expires_and_proposals_resume() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    c.cut = Some(target);
    let out = c.feed(leader, Input::Propose(b"more".to_vec()));
    assert!(out.proposed.is_some());
    c.deliver();
    c.tick_until(100, "committed without target", |c| {
        c.node(leader).commit() == c.node(leader).last_index()
    });

    let out = c.feed(leader, Input::TransferLeadership { to: target });
    assert_eq!(out.transfer, Some(TransferOutcome::WaitingForCatchUp));
    // The target stays partitioned: within a few election timeouts the
    // transfer expires instead of wedging the leader.
    c.tick_until(100, "transfer expired", |c| {
        c.outcomes.contains(&TransferOutcome::Expired)
    });
    assert_eq!(c.node(leader).role(), Role::Leader);
    let out = c.feed(leader, Input::Propose(b"resumed".to_vec()));
    assert!(out.proposed.is_some(), "proposals resume after expiry");
}

#[test]
fn dead_target_after_timeout_now_does_not_wedge_the_cluster() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    c.deliver();

    // Partition the target at the moment of transfer: TimeoutNow is lost
    // and the old leader has already stepped down.
    c.cut = Some(target);
    let out = c.feed(leader, Input::TransferLeadership { to: target });
    assert_eq!(out.transfer, Some(TransferOutcome::Sent));
    c.deliver();
    assert_ne!(c.node(target).role(), Role::Leader);

    // The two reachable voters elect a leader by ordinary timeouts and
    // can commit again.
    c.tick_until(500, "a reachable leader", |c| c.leader().is_some());
    let new_leader = c.leader().unwrap();
    assert_ne!(new_leader, target);
    let before = c.node(new_leader).commit();
    let out = c.feed(new_leader, Input::Propose(b"after".to_vec()));
    assert!(out.proposed.is_some());
    c.tick_until(200, "commit after failed transfer", |c| {
        c.node(new_leader).commit() > before
    });
}

#[test]
fn timeout_now_from_a_non_leader_is_rejected() {
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    let other = (1..=3).find(|&id| id != leader && id != target).unwrap();
    c.deliver();
    let term = c.node(target).term();
    // A follower impersonating the leader's transfer must not start an
    // election at the target.
    let out = c.feed(
        target,
        Input::Message(Message {
            from: other,
            to: target,
            term,
            body: Body::TimeoutNow,
        }),
    );
    assert_eq!(out.rejected, 1);
    assert_eq!(c.node(target).role(), Role::Follower);
    assert_eq!(c.node(target).term(), term);

    // Neighbouring states, same term: a Leader rejects a TimeoutNow
    // from a follower, and a Candidate rejects one from the old leader.
    // A duplicate carrying the earlier term is stale, not rejected.
    let timeout_now = |from, to, term| {
        Input::Message(Message {
            from,
            to,
            term,
            body: Body::TimeoutNow,
        })
    };
    let out = c.feed(leader, timeout_now(target, leader, term));
    assert_eq!(out.rejected, 1, "leader in the same term");
    assert_eq!(c.node(leader).role(), Role::Leader);

    let out = c.feed(target, timeout_now(leader, target, term));
    assert_eq!(out.rejected, 0, "follower following the sender");
    assert_eq!(c.node(target).role(), Role::Candidate);
    assert_eq!(c.node(target).term(), term + 1);
    let out = c.feed(target, timeout_now(leader, target, term));
    assert_eq!(out.rejected, 0, "duplicate from an earlier term is stale");
    assert_eq!(c.node(target).role(), Role::Candidate);
    let out = c.feed(target, timeout_now(leader, target, term + 1));
    assert_eq!(out.rejected, 1, "candidate in the same term");
    assert_eq!(c.node(target).role(), Role::Candidate);
    assert_eq!(c.node(target).term(), term + 1);
}

#[test]
fn timeout_now_to_a_precandidate_target_still_campaigns() {
    // Regression: the target's election timeout fires (partitioned, so
    // it becomes PreCandidate in the leader's term) just before the
    // leader transfers to it. The old leader steps down on sending, so
    // the target must campaign on receipt, not count the legitimate
    // TimeoutNow as rejected.
    let mut c = Cluster::new(3);
    let leader = c.elect_and_commit();
    let target = c.follower(leader);
    let other = (1..=3).find(|&id| id != leader && id != target).unwrap();
    c.tick_until(50, "target caught up", |c| {
        c.node(target).last_index() == c.node(leader).last_index()
    });
    c.deliver();
    let term = c.node(leader).term();

    // Partition the target and tick only it until it pre-votes; the
    // leader does not tick, so it still leads and knows the target is
    // caught up.
    c.cut = Some(target);
    for _ in 0..100 {
        if c.node(target).role() == Role::PreCandidate {
            break;
        }
        c.feed(target, Input::Tick);
    }
    assert_eq!(c.node(target).role(), Role::PreCandidate);
    assert_eq!(c.node(target).term(), term, "pre-vote keeps the term");
    assert_eq!(c.node(leader).role(), Role::Leader);
    c.queue.clear(); // the partition dropped the pre-vote requests
    c.cut = None;

    // A TimeoutNow from a non-leader is still rejected while
    // PreCandidate; only the followed leader's word counts.
    let rejected_before = c.rejected;
    let out = c.feed(
        target,
        Input::Message(Message {
            from: other,
            to: target,
            term,
            body: Body::TimeoutNow,
        }),
    );
    assert_eq!(out.rejected, 1);
    assert_eq!(c.node(target).role(), Role::PreCandidate);

    let out = c.feed(leader, Input::TransferLeadership { to: target });
    assert_eq!(out.transfer, Some(TransferOutcome::Sent));
    assert_eq!(
        c.node(leader).role(),
        Role::Follower,
        "old leader steps down"
    );

    // Delivery alone (no ticks) makes the PreCandidate target leader,
    // with no further rejection.
    c.deliver();
    assert_eq!(c.node(target).role(), Role::Leader);
    assert_eq!(c.node(target).term(), term + 1);
    assert_eq!(c.leader(), Some(target));
    assert_eq!(c.rejected, rejected_before + 1, "only the forged one");
}
