//! Sans-IO Raft consensus.
//!
//! A [`Node`] is a pure state machine: the host feeds it [`Input`]s (a tick, a
//! message from a peer, or a proposal) and gets back an [`Output`] describing
//! what to persist, which messages to send and which committed entries to
//! apply. The node never touches the network, disk, threads or the system
//! clock; time only advances through [`Input::Tick`] and randomness comes from
//! a seeded PRNG in [`Config::seed`].
//!
//! Implemented: leader election with pre-vote, log replication.
//! Not yet implemented (see fleetr-raft#2): snapshots, check-quorum, ReadIndex,
//! learners, membership change.
//!
//! # Host contract
//! For every [`Output`], in this order:
//! 1. Persist [`Output::hard_state`] if present.
//! 2. Persist [`Output::persist`]: write each entry at its index, discarding any
//!    stored entries at or after that index.
//! 3. Send [`Output::messages`] (they may be dropped, delayed or reordered).
//! 4. Apply [`Output::apply`] to the state machine in order. An entry with empty
//!    `data` written by a new leader is a no-op; hosts usually skip it.
//!
//! After a crash, rebuild the node with [`Node::restore`] from the persisted
//! hard state and log. The commit index is volatile, so committed entries are
//! re-applied from index 1; the host state machine must be rebuilt from scratch
//! (snapshots will remove that cost, fleetr-raft#2).

use std::collections::{BTreeMap, BTreeSet};

pub mod sim;

pub type NodeId = u64;
pub type Term = u64;
pub type Index = u64;

/// Maximum number of entries per Append message.
const MAX_BATCH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub term: Term,
    pub index: Index,
    pub data: Vec<u8>,
}

/// State that must be durable before any message of the same [`Output`] is sent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HardState {
    pub term: Term,
    pub voted_for: Option<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub from: NodeId,
    pub to: NodeId,
    /// Sender's term, except for pre-votes and granted pre-vote responses,
    /// which carry the proposed term (sender's term + 1).
    pub term: Term,
    pub body: Body,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body {
    PreVote {
        last_index: Index,
        last_term: Term,
    },
    PreVoteResp {
        granted: bool,
    },
    Vote {
        last_index: Index,
        last_term: Term,
    },
    VoteResp {
        granted: bool,
    },
    Append {
        prev_index: Index,
        prev_term: Term,
        entries: Vec<Entry>,
        commit: Index,
    },
    /// On success `index` is the follower's match index; on failure it is a
    /// hint: the highest index that might still match the leader's log.
    AppendResp {
        success: bool,
        index: Index,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    Tick,
    Message(Message),
    Propose(Vec<u8>),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Output {
    pub hard_state: Option<HardState>,
    pub persist: Vec<Entry>,
    pub messages: Vec<Message>,
    pub apply: Vec<Entry>,
    /// Log index of an accepted [`Input::Propose`]. `None` after a proposal
    /// means this node is not the leader; retry at [`Node::leader`].
    pub proposed: Option<Index>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub id: NodeId,
    /// All voting members, including `id`.
    pub voters: Vec<NodeId>,
    /// Minimum election timeout in ticks; the actual timeout is drawn from
    /// `[election_ticks, 2 * election_ticks)`.
    pub election_ticks: u32,
    pub heartbeat_ticks: u32,
    /// Seed for the election-timeout PRNG.
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Follower,
    PreCandidate,
    Candidate,
    Leader,
}

pub struct Node {
    cfg: Config,
    term: Term,
    voted_for: Option<NodeId>,
    role: Role,
    leader: Option<NodeId>,
    log: Vec<Entry>,
    commit: Index,
    applied: Index,
    /// Ticks since the last leader contact (follower), the start of the
    /// campaign (candidates) or the last heartbeat (leader).
    elapsed: u32,
    timeout: u32,
    rng: u64,
    votes: BTreeSet<NodeId>,
    next: BTreeMap<NodeId, Index>,
    matched: BTreeMap<NodeId, Index>,
    out: Output,
}

impl Node {
    pub fn new(cfg: Config) -> Self {
        Self::restore(cfg, HardState::default(), Vec::new())
    }

    /// Rebuild a node from persisted state. `log` must hold indices 1..=n in order.
    pub fn restore(cfg: Config, hs: HardState, log: Vec<Entry>) -> Self {
        assert!(cfg.voters.contains(&cfg.id), "voters must include id");
        assert!(cfg.election_ticks > 0 && cfg.heartbeat_ticks > 0);
        for (i, e) in log.iter().enumerate() {
            assert_eq!(e.index, i as Index + 1, "log must be contiguous from 1");
        }
        let mut n = Node {
            rng: cfg.seed | 1,
            cfg,
            term: hs.term,
            voted_for: hs.voted_for,
            role: Role::Follower,
            leader: None,
            log,
            commit: 0,
            applied: 0,
            elapsed: 0,
            timeout: 0,
            votes: BTreeSet::new(),
            next: BTreeMap::new(),
            matched: BTreeMap::new(),
            out: Output::default(),
        };
        n.reset_timer();
        n
    }

    pub fn id(&self) -> NodeId {
        self.cfg.id
    }
    pub fn term(&self) -> Term {
        self.term
    }
    pub fn role(&self) -> Role {
        self.role
    }
    pub fn leader(&self) -> Option<NodeId> {
        self.leader
    }
    pub fn log(&self) -> &[Entry] {
        &self.log
    }
    pub fn commit(&self) -> Index {
        self.commit
    }
    pub fn hard_state(&self) -> HardState {
        HardState {
            term: self.term,
            voted_for: self.voted_for,
        }
    }

    pub fn step(&mut self, input: Input) -> Output {
        let hs = self.hard_state();
        match input {
            Input::Tick => self.tick(),
            Input::Message(m) => self.on_message(m),
            Input::Propose(data) => {
                if self.role == Role::Leader {
                    self.out.proposed = Some(self.append_local(data));
                    self.broadcast_append();
                    self.maybe_commit();
                }
            }
        }
        while self.applied < self.commit {
            self.applied += 1;
            self.out
                .apply
                .push(self.log[self.applied as usize - 1].clone());
        }
        if self.hard_state() != hs {
            self.out.hard_state = Some(self.hard_state());
        }
        std::mem::take(&mut self.out)
    }

    fn last_index(&self) -> Index {
        self.log.len() as Index
    }
    fn last_term(&self) -> Term {
        self.log.last().map_or(0, |e| e.term)
    }
    fn term_at(&self, i: Index) -> Option<Term> {
        if i == 0 {
            return Some(0);
        }
        self.log.get(i as usize - 1).map(|e| e.term)
    }
    fn quorum(&self) -> usize {
        self.cfg.voters.len() / 2 + 1
    }
    fn peers(&self) -> Vec<NodeId> {
        let id = self.cfg.id;
        self.cfg
            .voters
            .iter()
            .copied()
            .filter(|&p| p != id)
            .collect()
    }
    /// Raft's "at least as up-to-date" rule (§5.4.1).
    fn log_ok(&self, last_index: Index, last_term: Term) -> bool {
        (last_term, last_index) >= (self.last_term(), self.last_index())
    }
    fn send(&mut self, to: NodeId, term: Term, body: Body) {
        let from = self.cfg.id;
        self.out.messages.push(Message {
            from,
            to,
            term,
            body,
        });
    }

    fn reset_timer(&mut self) {
        // xorshift64: deterministic, no system entropy.
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let e = self.cfg.election_ticks;
        self.elapsed = 0;
        self.timeout = e + (self.rng % e as u64) as u32;
    }

    fn tick(&mut self) {
        self.elapsed += 1;
        if self.role == Role::Leader {
            if self.elapsed >= self.cfg.heartbeat_ticks {
                self.elapsed = 0;
                self.broadcast_append();
            }
        } else if self.elapsed >= self.timeout {
            self.start_pre_vote();
        }
    }

    fn become_follower(&mut self, term: Term, leader: Option<NodeId>) {
        if term > self.term {
            self.term = term;
            self.voted_for = None;
        }
        self.role = Role::Follower;
        self.leader = leader;
        self.votes.clear();
        self.reset_timer();
    }

    /// Pre-vote (§9.6 of Ongaro's thesis): ask whether we could win before
    /// bumping the term, so a partitioned node cannot disrupt the cluster.
    fn start_pre_vote(&mut self) {
        self.role = Role::PreCandidate;
        self.leader = None;
        self.reset_timer();
        self.votes = BTreeSet::from([self.cfg.id]);
        if self.votes.len() >= self.quorum() {
            return self.start_election();
        }
        let (li, lt, t) = (self.last_index(), self.last_term(), self.term + 1);
        for p in self.peers() {
            let body = Body::PreVote {
                last_index: li,
                last_term: lt,
            };
            self.send(p, t, body);
        }
    }

    fn start_election(&mut self) {
        self.term += 1;
        self.voted_for = Some(self.cfg.id);
        self.role = Role::Candidate;
        self.leader = None;
        self.reset_timer();
        self.votes = BTreeSet::from([self.cfg.id]);
        if self.votes.len() >= self.quorum() {
            return self.become_leader();
        }
        let (li, lt, t) = (self.last_index(), self.last_term(), self.term);
        for p in self.peers() {
            let body = Body::Vote {
                last_index: li,
                last_term: lt,
            };
            self.send(p, t, body);
        }
    }

    fn become_leader(&mut self) {
        self.role = Role::Leader;
        self.leader = Some(self.cfg.id);
        self.elapsed = 0;
        let next = self.last_index() + 1;
        for p in self.peers() {
            self.next.insert(p, next);
            self.matched.insert(p, 0);
        }
        // A no-op entry of the new term lets earlier-term entries commit (§5.4.2).
        self.append_local(Vec::new());
        self.broadcast_append();
        self.maybe_commit();
    }

    fn append_local(&mut self, data: Vec<u8>) -> Index {
        let e = Entry {
            term: self.term,
            index: self.last_index() + 1,
            data,
        };
        self.log.push(e.clone());
        self.out.persist.push(e);
        self.last_index()
    }

    fn broadcast_append(&mut self) {
        for p in self.peers() {
            self.send_append(p);
        }
    }

    fn send_append(&mut self, to: NodeId) {
        let prev_index = self.next[&to] - 1;
        let prev_term = self.term_at(prev_index).expect("next index within log");
        let end = self.log.len().min(prev_index as usize + MAX_BATCH);
        let body = Body::Append {
            prev_index,
            prev_term,
            entries: self.log[prev_index as usize..end].to_vec(),
            commit: self.commit,
        };
        self.send(to, self.term, body);
    }

    fn maybe_commit(&mut self) {
        let mut m: Vec<Index> = self.matched.values().copied().collect();
        m.push(self.last_index());
        m.sort_unstable_by(|a, b| b.cmp(a));
        let n = m[self.quorum() - 1];
        // Only entries of the current term commit by counting replicas (§5.4.2).
        if n > self.commit && self.term_at(n) == Some(self.term) {
            self.commit = n;
        }
    }

    fn on_message(&mut self, m: Message) {
        if m.to != self.cfg.id || !self.cfg.voters.contains(&m.from) {
            return;
        }
        match m.body {
            Body::PreVote {
                last_index,
                last_term,
            } => {
                // Reject while we believe a leader is alive, so a rejoining
                // node cannot depose a healthy leader.
                let in_lease = self.leader.is_some() && self.elapsed < self.cfg.election_ticks;
                let granted = m.term > self.term && !in_lease && self.log_ok(last_index, last_term);
                let term = if granted { m.term } else { self.term };
                self.send(m.from, term, Body::PreVoteResp { granted });
                return;
            }
            Body::PreVoteResp { granted } => {
                if granted {
                    if self.role == Role::PreCandidate && m.term == self.term + 1 {
                        self.votes.insert(m.from);
                        if self.votes.len() >= self.quorum() {
                            self.start_election();
                        }
                    }
                } else if m.term > self.term {
                    self.become_follower(m.term, None);
                }
                return;
            }
            _ => {}
        }

        if m.term > self.term {
            let leader = matches!(m.body, Body::Append { .. }).then_some(m.from);
            self.become_follower(m.term, leader);
        } else if m.term < self.term {
            // Tell a stale candidate or leader about the newer term.
            match m.body {
                Body::Vote { .. } => {
                    self.send(m.from, self.term, Body::VoteResp { granted: false })
                }
                Body::Append { .. } => {
                    let body = Body::AppendResp {
                        success: false,
                        index: self.last_index(),
                    };
                    self.send(m.from, self.term, body)
                }
                _ => {}
            }
            return;
        }

        match m.body {
            Body::Vote {
                last_index,
                last_term,
            } => {
                let free = self.voted_for == Some(m.from)
                    || (self.voted_for.is_none() && self.leader.is_none());
                let granted = free && self.log_ok(last_index, last_term);
                if granted {
                    self.voted_for = Some(m.from);
                    self.reset_timer();
                }
                self.send(m.from, self.term, Body::VoteResp { granted });
            }
            Body::VoteResp { granted } => {
                if granted && self.role == Role::Candidate {
                    self.votes.insert(m.from);
                    if self.votes.len() >= self.quorum() {
                        self.become_leader();
                    }
                }
            }
            Body::Append {
                prev_index,
                prev_term,
                entries,
                commit,
            } => self.on_append(m.from, prev_index, prev_term, entries, commit),
            Body::AppendResp { success, index } => {
                if self.role == Role::Leader {
                    self.on_append_resp(m.from, success, index);
                }
            }
            Body::PreVote { .. } | Body::PreVoteResp { .. } => unreachable!(),
        }
    }

    fn on_append(
        &mut self,
        from: NodeId,
        prev_index: Index,
        prev_term: Term,
        entries: Vec<Entry>,
        commit: Index,
    ) {
        assert_ne!(self.role, Role::Leader, "two leaders in term {}", self.term);
        if self.role != Role::Follower {
            self.become_follower(self.term, Some(from));
        } else {
            self.leader = Some(from);
            self.reset_timer();
        }
        if self.term_at(prev_index) != Some(prev_term) {
            let hint = (prev_index - 1).min(self.last_index());
            let body = Body::AppendResp {
                success: false,
                index: hint,
            };
            return self.send(from, self.term, body);
        }
        let match_index = prev_index + entries.len() as Index;
        for e in entries {
            match self.term_at(e.index) {
                Some(t) if t == e.term => continue,
                Some(_) => {
                    assert!(e.index > self.commit, "conflict at committed index");
                    self.log.truncate(e.index as usize - 1);
                }
                None => {}
            }
            self.log.push(e.clone());
            self.out.persist.push(e);
        }
        // Bound by match_index, not last_index: entries past it are unverified.
        self.commit = self.commit.max(commit.min(match_index));
        let body = Body::AppendResp {
            success: true,
            index: match_index,
        };
        self.send(from, self.term, body);
    }

    fn on_append_resp(&mut self, from: NodeId, success: bool, index: Index) {
        let matched = self.matched[&from];
        let next = self.next[&from];
        if success {
            if index > matched {
                self.matched.insert(from, index);
                self.maybe_commit();
            }
            self.next.insert(from, next.max(index + 1));
            if self.next[&from] <= self.last_index() {
                self.send_append(from);
            }
        } else {
            // Stale rejections can only move next down to matched + 1.
            let n = next.min(index + 1).max(matched + 1);
            if n != next {
                self.next.insert(from, n);
                self.send_append(from);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(id: NodeId, n: u64) -> Config {
        Config {
            id,
            voters: (1..=n).collect(),
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: id,
        }
    }

    fn msg(from: NodeId, to: NodeId, term: Term, body: Body) -> Input {
        Input::Message(Message {
            from,
            to,
            term,
            body,
        })
    }

    fn e(term: Term, index: Index) -> Entry {
        Entry {
            term,
            index,
            data: vec![index as u8],
        }
    }

    #[test]
    fn single_node_elects_itself_and_commits() {
        let mut n = Node::new(cfg(1, 1));
        let mut out = Output::default();
        for _ in 0..20 {
            out = n.step(Input::Tick);
            if n.role() == Role::Leader {
                break;
            }
        }
        assert_eq!(n.role(), Role::Leader);
        assert_eq!(out.hard_state.map(|h| h.term), Some(1));
        assert_eq!(out.apply.len(), 1, "leader no-op applied");
        let out = n.step(Input::Propose(b"x".to_vec()));
        assert_eq!(out.proposed, Some(2));
        assert_eq!(out.persist[0].data, b"x");
        assert_eq!(out.apply[0].data, b"x");
    }

    #[test]
    fn old_term_entry_commits_only_with_current_term_entry() {
        // Figure 8 of the Raft paper: replicating an old-term entry to a
        // majority must not commit it.
        let mut n = Node::restore(
            cfg(1, 3),
            HardState {
                term: 2,
                voted_for: None,
            },
            vec![e(1, 1), e(2, 2)],
        );
        while n.role() != Role::PreCandidate {
            n.step(Input::Tick);
        }
        n.step(msg(2, 1, 3, Body::PreVoteResp { granted: true }));
        n.step(msg(2, 1, 3, Body::VoteResp { granted: true }));
        assert_eq!((n.role(), n.term(), n.log().len()), (Role::Leader, 3, 3));
        let resp = |index| Body::AppendResp {
            success: true,
            index,
        };
        n.step(msg(2, 1, 3, resp(2)));
        assert_eq!(n.commit(), 0, "term-2 entry on a majority is not committed");
        let out = n.step(msg(2, 1, 3, resp(3)));
        assert_eq!(n.commit(), 3);
        assert_eq!(out.apply.len(), 3);
    }

    #[test]
    fn follower_rejects_proposal() {
        let mut n = Node::new(cfg(1, 3));
        let out = n.step(Input::Propose(b"x".to_vec()));
        assert_eq!(out.proposed, None);
        assert!(out.persist.is_empty());
    }

    #[test]
    fn pre_vote_does_not_bump_term() {
        let mut n = Node::new(cfg(1, 3));
        for _ in 0..100 {
            let out = n.step(Input::Tick);
            for m in &out.messages {
                assert!(matches!(m.body, Body::PreVote { .. }));
                assert_eq!(m.term, 1);
            }
        }
        assert_eq!(n.term(), 0, "isolated node must not inflate its term");
        assert_eq!(n.role(), Role::PreCandidate);
    }

    #[test]
    fn vote_denied_to_stale_log() {
        let mut n = Node::restore(
            cfg(1, 3),
            HardState {
                term: 2,
                voted_for: None,
            },
            vec![e(1, 1), e(2, 2)],
        );
        let vote = |li, lt| Body::Vote {
            last_index: li,
            last_term: lt,
        };
        let granted = |o: &Output| o.messages[0].body == Body::VoteResp { granted: true };
        // Longer log but older last term: denied.
        assert!(!granted(&n.step(msg(2, 1, 3, vote(5, 1)))));
        // Same last term, shorter log: denied.
        assert!(!granted(&n.step(msg(2, 1, 3, vote(1, 2)))));
        // Up to date: granted, and only once per term.
        let out = n.step(msg(2, 1, 3, vote(2, 2)));
        assert!(granted(&out));
        assert_eq!(
            out.hard_state,
            Some(HardState {
                term: 3,
                voted_for: Some(2)
            })
        );
        assert!(!granted(&n.step(msg(3, 1, 3, vote(9, 3)))));
    }

    #[test]
    fn follower_truncates_conflicting_suffix_and_bounds_commit() {
        let mut n = Node::restore(
            cfg(1, 3),
            HardState {
                term: 2,
                voted_for: None,
            },
            vec![e(1, 1), e(2, 2), e(2, 3)],
        );
        let append = Body::Append {
            prev_index: 1,
            prev_term: 1,
            entries: vec![e(3, 2)],
            commit: 3,
        };
        let out = n.step(msg(2, 1, 3, append));
        assert_eq!(n.log(), &[e(1, 1), e(3, 2)]);
        assert_eq!(out.persist, vec![e(3, 2)]);
        // Commit is bounded by the verified prefix (index 2), not the leader's 3.
        assert_eq!(n.commit(), 2);
        assert_eq!(out.apply, vec![e(1, 1), e(3, 2)]);
        assert_eq!(
            out.messages[0].body,
            Body::AppendResp {
                success: true,
                index: 2
            }
        );
    }

    #[test]
    fn heartbeat_does_not_commit_unverified_suffix() {
        // Index 2 and 3 are stale; the leader's commit 3 refers to its own entries.
        let mut n = Node::restore(
            cfg(1, 3),
            HardState::default(),
            vec![e(1, 1), e(1, 2), e(1, 3)],
        );
        let append = Body::Append {
            prev_index: 1,
            prev_term: 1,
            entries: vec![],
            commit: 3,
        };
        let out = n.step(msg(2, 1, 2, append));
        assert_eq!(n.commit(), 1);
        assert_eq!(out.apply, vec![e(1, 1)]);
    }

    #[test]
    fn mismatched_prev_is_rejected_with_hint() {
        let mut n = Node::restore(cfg(1, 3), HardState::default(), vec![e(1, 1)]);
        let append = Body::Append {
            prev_index: 5,
            prev_term: 1,
            entries: vec![],
            commit: 0,
        };
        let out = n.step(msg(2, 1, 1, append));
        assert_eq!(
            out.messages[0].body,
            Body::AppendResp {
                success: false,
                index: 1
            }
        );
        assert_eq!(n.leader(), Some(2));
    }

    #[test]
    fn stale_term_append_tells_leader_to_step_down() {
        let mut n = Node::restore(
            cfg(1, 3),
            HardState {
                term: 5,
                voted_for: None,
            },
            vec![],
        );
        let append = Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![e(4, 1)],
            commit: 1,
        };
        let out = n.step(msg(2, 1, 4, append));
        assert!(n.log().is_empty());
        assert_eq!(out.messages[0].term, 5);
    }
}
