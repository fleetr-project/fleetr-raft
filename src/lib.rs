//! Sans-IO Raft consensus.
//!
//! A [`Node`] is a pure state machine: the host feeds it [`Input`]s (a tick, a
//! message from a peer, a proposal, a read or a compaction request) and gets
//! back an [`Output`] describing what to persist, which messages to send and
//! which committed entries to apply. The node never touches the network, disk,
//! threads or the system clock; time only advances through [`Input::Tick`] and
//! randomness comes from a seeded PRNG in [`Config::seed`].
//!
//! Implemented: leader election with pre-vote, check-quorum (a leader that
//! has not heard from a quorum within an election timeout steps down), log
//! replication, snapshots with log compaction and InstallSnapshot, ReadIndex
//! reads, learners, leadership transfer ([`Input::TransferLeadership`]:
//! the leader brings a voter up to date, tells it to campaign at once with
//! a TimeoutNow message, and steps down), and membership change:
//! single-server changes and joint
//! consensus, where entering a joint (old + new voter set) configuration and
//! then finalizing it replaces the whole voter set. While joint, every
//! quorum (election, commit, check-quorum, ReadIndex) requires a majority
//! of both voter sets. The [`heal`] module is the self-healing decision
//! core: fed per-member health observations, it decides when to demote a
//! failing voter to learner and when to promote it back, without
//! performing I/O itself.
//!
//! # Host contract
//! For every [`Output`], in this order:
//! 1. If [`Output::snapshot`] is present, persist it. Keep stored entries after
//!    its index only if the stored entry at its index has the snapshot's term;
//!    otherwise discard every stored entry. If its index is above the index the
//!    host has applied, replace the state machine with the snapshot's `data`.
//! 2. Persist [`Output::hard_state`] if present.
//! 3. Persist [`Output::persist`]: write each entry at its index, discarding any
//!    stored entries at or after that index.
//! 4. Send [`Output::messages`] (they may be dropped, delayed or reordered).
//! 5. Apply [`Output::apply`] to the state machine in order. Entries with empty
//!    `data` (a new leader's no-op) or with `conf` set (a membership change,
//!    already in effect inside the node) carry no command; hosts usually skip
//!    them, or use `conf` to update their peer address book.
//! 6. Answer [`Output::reads`]: a read with `index: Some(i)` may be served from
//!    the local state machine once it has applied index `i`; `None` means the
//!    node could not confirm leadership, so retry at [`Node::leader`].
//!
//! To bound the log, the host periodically takes a snapshot of its state
//! machine at its applied index and feeds [`Input::Compact`].
//!
//! After a crash, rebuild the node with [`Node::restore`] from the persisted
//! hard state, snapshot and log. The commit index is volatile, so the host
//! restores its state machine from the snapshot (if any) and the node
//! re-applies committed entries after it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub mod heal;
pub mod sim;
mod wire;

pub use wire::{DecodeError, VERSION as WIRE_VERSION};

pub type NodeId = u64;
pub type Term = u64;
pub type Index = u64;

/// Maximum number of entries per Append message.
const MAX_BATCH: usize = 64;

/// Maximum snapshot payload bytes per [`Body::SnapshotChunk`] message, so a
/// snapshot of any size crosses the network as bounded messages.
pub const SNAPSHOT_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum number of unacknowledged snapshot chunks in flight per peer
/// (flow control): the leader sends more only as the follower's
/// [`Body::SnapshotResp`] acknowledges contiguous progress.
const SNAPSHOT_WINDOW_CHUNKS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub term: Term,
    pub index: Index,
    pub data: Vec<u8>,
    /// The new membership, for a configuration-change entry. It takes effect
    /// as soon as the entry is in the log, not when it commits.
    pub conf: Option<Membership>,
}

/// Cluster membership. Only voters count towards quorums; learners only
/// receive the log.
///
/// In a joint configuration (`new_voters` is `Some`), `voters` is the old
/// voter set and `new_voters` is the set being moved to; learners are
/// unchanged and disjoint from both voter sets. The joint form is entered
/// with [`ConfChange::EnterJoint`] and left with
/// [`ConfChange::FinalizeJoint`], which makes the new set the voter set.
/// While joint, every quorum requires a majority of both sets, so no
/// decision is made by either set alone; a voter of either set may
/// campaign, and a leader that is not in the new set keeps leading until
/// the finalize entry commits, then steps down.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Membership {
    pub voters: BTreeSet<NodeId>,
    pub learners: BTreeSet<NodeId>,
    /// The new voter set of a joint configuration, or `None` for a plain
    /// (single) configuration.
    pub new_voters: Option<BTreeSet<NodeId>>,
}

/// A membership change. Single-server changes move one member at a time: new
/// members join as learners and are promoted once they have caught up. A
/// joint change replaces the whole voter set in two steps: enter the joint
/// configuration, then finalize it once it has committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfChange {
    AddLearner(NodeId),
    Promote(NodeId),
    /// Demote a voter to learner: it keeps receiving the log but no
    /// longer counts towards quorums. The self-healing path
    /// ([`heal`]) uses this for a persistently failing voter and
    /// `Promote` to bring it back after resync; `Remove` followed by
    /// `AddLearner` would need two changes and drop the member (and its
    /// replication progress) in between.
    Demote(NodeId),
    Remove(NodeId),
    /// Enter a joint configuration whose new voter set is the given set.
    /// The set must be non-empty, differ from the current voters, and not
    /// contain learners (promote them first, or add them as learners of the
    /// new configuration after finalizing).
    EnterJoint(BTreeSet<NodeId>),
    /// Leave a joint configuration, keeping only the new voter set.
    FinalizeJoint,
}

impl Membership {
    /// True in a joint configuration (old and new voter sets both present).
    pub fn is_joint(&self) -> bool {
        self.new_voters.is_some()
    }

    /// True if this membership could result from `ConfChange`s applied to a
    /// valid starting membership: a non-empty voter set, learners disjoint
    /// from both voter sets, and a joint new set that is non-empty and
    /// differs from the old set. Wire decoding rejects memberships for
    /// which this is false, so a malformed or hand-crafted message cannot
    /// install an empty or self-overlapping configuration (an empty voter
    /// set has no majority, so nothing could ever commit under it).
    pub fn is_valid(&self) -> bool {
        !self.voters.is_empty()
            && self.learners.is_disjoint(&self.voters)
            && self.new_voters.as_ref().is_none_or(|new| {
                !new.is_empty() && *new != self.voters && self.learners.is_disjoint(new)
            })
    }

    pub fn contains(&self, id: NodeId) -> bool {
        self.voters.contains(&id)
            || self.learners.contains(&id)
            || self.new_voters.as_ref().is_some_and(|v| v.contains(&id))
    }

    /// Every voter of either set, deduplicated. Replication and peer
    /// tracking cover this union so new voters receive the log while joint;
    /// quorum counting is separate (see the type-level note).
    pub fn all_voters(&self) -> BTreeSet<NodeId> {
        let mut v = self.voters.clone();
        if let Some(new) = &self.new_voters {
            v.extend(new);
        }
        v
    }

    /// The membership after `cc`, or `None` if `cc` does not apply (adding an
    /// existing member, promoting a non-learner, removing a non-member or
    /// the last voter, demoting a non-voter or the last voter, entering a
    /// joint configuration from a joint one or with an
    /// empty/unchanged/learner-containing new set or from an empty
    /// voter set, finalizing a non-joint configuration or one whose new
    /// set is empty). While joint, only `AddLearner` (of a node in
    /// neither voter set) and `FinalizeJoint` apply: `Promote`, `Demote`
    /// and `Remove` would be ambiguous about which voter set they edit,
    /// so they are refused until the configuration is finalized.
    pub fn apply(&self, cc: ConfChange) -> Option<Membership> {
        let mut m = self.clone();
        let ok = match cc {
            ConfChange::AddLearner(id) => !m.contains(id) && m.learners.insert(id),
            ConfChange::Promote(id) => {
                !m.is_joint() && m.learners.remove(&id) && m.voters.insert(id)
            }
            ConfChange::Demote(id) => {
                !m.is_joint() && m.voters.len() > 1 && m.voters.remove(&id) && m.learners.insert(id)
            }
            ConfChange::Remove(id) => {
                !m.is_joint()
                    && (m.voters.remove(&id) || m.learners.remove(&id))
                    && !m.voters.is_empty()
            }
            ConfChange::EnterJoint(new) => {
                let ok = !m.is_joint()
                    && !m.voters.is_empty()
                    && !new.is_empty()
                    && new != m.voters
                    && new.is_disjoint(&m.learners);
                if ok {
                    m.new_voters = Some(new);
                }
                ok
            }
            ConfChange::FinalizeJoint => match m.new_voters.take() {
                // An empty new set would finalize to no voters at all.
                Some(new) if new.is_empty() => false,
                Some(new) => {
                    // EnterJoint keeps learners disjoint from the new set;
                    // a decoded membership might not, so restore the
                    // invariant instead of carrying a voter-learner.
                    m.learners.retain(|id| !new.contains(id));
                    m.voters = new;
                    true
                }
                None => false,
            },
        };
        ok.then_some(m)
    }
}

/// A state machine image covering every entry up to and including `index`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub index: Index,
    pub term: Term,
    /// Membership in effect at `index`.
    pub membership: Membership,
    /// Opaque state machine image produced by the host.
    pub data: Vec<u8>,
}

/// One piece of a snapshot being transferred to a lagging follower. The
/// snapshot is identified by (`index`, `term`); `data` is the payload slice
/// starting at byte `offset` of `total` payload bytes, at most
/// [`SNAPSHOT_CHUNK_BYTES`] long. Every chunk repeats the membership so a
/// chunk that arrives out of order can start (or supersede) the follower's
/// partial copy on its own. An empty snapshot is one chunk with
/// `total == 0` and empty `data`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotChunk {
    pub index: Index,
    pub term: Term,
    /// Membership in effect at `index`.
    pub membership: Membership,
    pub offset: u64,
    pub total: u64,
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
    /// InstallSnapshot, one bounded piece at a time: sent instead of Append
    /// when the entries a follower needs were compacted away. The follower
    /// installs the snapshot only once every chunk has arrived, and
    /// acknowledges progress with [`Body::SnapshotResp`].
    SnapshotChunk(SnapshotChunk),
    /// Acknowledges a snapshot transfer: `received` is the number of
    /// contiguous payload bytes the follower holds for the snapshot at
    /// (`index`, `term`), so the leader can advance its flow-control
    /// window and resume from there after a drop. `gap` is true when the
    /// chunk being answered arrived past a missing piece, so the leader
    /// resumes from `received` at once instead of waiting for the resend
    /// interval; a plain progress acknowledgement leaves the in-flight
    /// window alone. `done` is true once the snapshot is installed (or
    /// was already covered by the follower's commit index).
    SnapshotResp {
        index: Index,
        term: Term,
        received: u64,
        gap: bool,
        done: bool,
    },
    /// Leadership check for ReadIndex: a voter that still follows this leader
    /// echoes `seq`.
    ReadProbe {
        seq: u64,
    },
    ReadProbeResp {
        seq: u64,
    },
    /// Leadership transfer (thesis §3.10): the leader sends this to a
    /// caught-up voter, which campaigns immediately instead of waiting
    /// out its election timeout. The sender steps down as it sends, so
    /// the target's election is not split by the old leader.
    TimeoutNow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    Tick,
    Message(Message),
    Propose(Vec<u8>),
    ProposeConf(ConfChange),
    /// Request a linearizable read; `ctx` is the host's id for it and comes
    /// back in [`Output::reads`].
    ReadIndex(u64),
    /// Hand leadership to voter `to` (thesis §3.10). Only the leader can
    /// transfer, only to another voter of every voter set (a learner, a
    /// non-member, or — while joint — a voter of only one set is refused;
    /// see [`TransferRefusal`]). If the target's log is behind, the
    /// transfer waits: the leader replicates to it and refuses new
    /// proposals and configuration changes meanwhile, so the target can
    /// finish catching up, then sends [`Body::TimeoutNow`] and steps
    /// down. A target that does not catch up within one election timeout
    /// expires the transfer ([`TransferOutcome::Expired`]) and proposals
    /// resume, so a dead or partitioned target cannot wedge the cluster.
    /// The outcome of the request — and of a waiting transfer when it
    /// completes, expires, or is cancelled — is reported in
    /// [`Output::transfer`].
    TransferLeadership {
        to: NodeId,
    },
    /// The host's state machine image at `index`, which must not exceed the
    /// index the node has emitted for apply. Log entries up to `index` are
    /// discarded.
    Compact {
        index: Index,
        data: Vec<u8>,
    },
}

/// Outcome of an [`Input::ReadIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadState {
    pub ctx: u64,
    /// Serve the read once the state machine has applied this index. `None`:
    /// rejected because this node is not (or no longer) a confirmed leader.
    pub index: Option<Index>,
}

/// Why an [`Input::TransferLeadership`] request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferRefusal {
    /// This node is not the leader.
    NotLeader,
    /// The target is this node itself.
    SelfTransfer,
    /// The target is not a voter of every voter set: a learner, a
    /// non-member, or, in a joint configuration, a voter of only the
    /// old or only the new set.
    NotVoter,
    /// Another transfer is already waiting for its target to catch up.
    AlreadyInProgress,
}

/// Outcome of an [`Input::TransferLeadership`], reported in
/// [`Output::transfer`] on the step that decides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferOutcome {
    /// [`Body::TimeoutNow`] was sent to the target and this node stepped
    /// down; the target should campaign as soon as it arrives.
    Sent,
    /// The target is behind; the transfer completes (and reports
    /// [`TransferOutcome::Sent`] on that step) once it catches up, or
    /// expires after one election timeout.
    WaitingForCatchUp,
    /// The target did not catch up within one election timeout; the
    /// transfer is abandoned and this node keeps leading.
    Expired,
    /// A waiting transfer was abandoned because this node stopped
    /// leading, or the target stopped being a voter, before the target
    /// caught up.
    Cancelled,
    /// The request was refused; nothing changed.
    Refused(TransferRefusal),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Output {
    pub hard_state: Option<HardState>,
    pub snapshot: Option<Snapshot>,
    pub persist: Vec<Entry>,
    pub messages: Vec<Message>,
    pub apply: Vec<Entry>,
    /// Log index of an accepted [`Input::Propose`] or [`Input::ProposeConf`].
    /// `None` means this node is not the leader (retry at [`Node::leader`]) or
    /// the configuration change was refused (one is still uncommitted, the
    /// leader has not committed an entry in its term yet, or it does not
    /// apply to the current membership).
    pub proposed: Option<Index>,
    pub reads: Vec<ReadState>,
    /// Outcome of an [`Input::TransferLeadership`]: set on the step that
    /// accepts, refuses, completes, expires, or cancels a transfer, and
    /// `None` on every other step.
    pub transfer: Option<TransferOutcome>,
    /// Peer messages dropped because they were malformed or violated the
    /// protocol (for example an `Append` with non-contiguous entries, or a
    /// second leader in our term while we lead). Always 0 among correct peers.
    pub rejected: u32,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub id: NodeId,
    /// Voting members at bootstrap (index 0). A node joining an existing
    /// cluster uses the cluster's bootstrap voters and learns the current
    /// membership from the log or a snapshot.
    pub voters: Vec<NodeId>,
    /// Minimum election timeout in ticks; the actual timeout is drawn from
    /// `[election_ticks, 2 * election_ticks)`. Also the check-quorum period.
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
    /// The leader followed in this term before pre-vote cleared `leader`.
    /// Only used to authenticate a same-term `Body::TimeoutNow` that races
    /// the target's election timeout: the transfer is legitimate even
    /// though the target has already become a PreCandidate. Cleared on
    /// any leader contact, term change, or election.
    followed_leader: Option<NodeId>,
    /// Compacted prefix; index 0 means none.
    snap: Snapshot,
    /// Entries `snap.index + 1 ..`.
    log: Vec<Entry>,
    /// Latest membership in the log and the index that set it.
    conf: Membership,
    conf_index: Index,
    /// Every configuration entry currently in the log, oldest first, so the
    /// effective membership is maintained incrementally: appending a
    /// configuration entry pushes here, truncating pops the entries it
    /// removed, and compaction/snapshot installation drop the covered
    /// prefix. The effective membership is the last entry here, or the
    /// snapshot membership when this is empty.
    conf_history: Vec<(Index, Membership)>,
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
    /// Leader only: per peer, the snapshot transfer in flight (see
    /// `send_snapshot`).
    snap_sent: BTreeMap<NodeId, SnapTransfer>,
    /// Follower only: a partially received snapshot. It is never visible
    /// (not installed, not in `snap`) until every chunk has arrived.
    snap_partial: Option<PartialSnapshot>,
    /// Monotonic tick count; only differences are used.
    ticks: u64,
    /// Check-quorum: peers heard from in the current period (leader only).
    active: BTreeSet<NodeId>,
    quorum_elapsed: u32,
    /// ReadIndex: last probe sequence, highest echo per peer, and pending
    /// reads as (seq, ctx, read index) in seq order.
    read_seq: u64,
    read_acks: BTreeMap<NodeId, u64>,
    reads: VecDeque<(u64, u64, Index)>,
    /// Leader only: a transfer waiting for its target to catch up, as
    /// (target, tick deadline). Proposals are refused while this is set.
    transfer_to: Option<(NodeId, u64)>,
    out: Output,
}

/// Leader-side state of one peer's snapshot transfer.
struct SnapTransfer {
    index: Index,
    term: Term,
    /// Payload length of the snapshot being sent.
    total: usize,
    /// Contiguous bytes the follower has acknowledged.
    acked: usize,
    /// One past the last byte sent; `sent - acked` is the unacknowledged
    /// window, bounded by `SNAPSHOT_WINDOW_CHUNKS` chunks.
    sent: usize,
    /// Tick of the last chunk sent, for the resend interval.
    last_sent: u64,
    /// The single empty chunk of an empty snapshot has been sent (`sent`
    /// stays 0 for it, so it cannot record that).
    sent_empty: bool,
}

/// Follower-side partial snapshot: the contiguous prefix received so far,
/// plus a bounded number of out-of-order chunks waiting for their gap to
/// fill. `leader_term` is the term of the leader sending it, so a chunk
/// from a newer leader supersedes it whatever snapshot it carries, while
/// a delayed chunk of an older snapshot from the same leader does not.
struct PartialSnapshot {
    index: Index,
    term: Term,
    membership: Membership,
    total: usize,
    leader_term: Term,
    data: Vec<u8>,
    pending: BTreeMap<u64, Vec<u8>>,
    pending_bytes: usize,
}

impl Node {
    pub fn new(cfg: Config) -> Self {
        Self::restore(cfg, HardState::default(), None, Vec::new())
    }

    /// Rebuild a node from persisted state. `log` must hold the entries right
    /// after the snapshot (or from index 1), in order.
    pub fn restore(cfg: Config, hs: HardState, snap: Option<Snapshot>, log: Vec<Entry>) -> Self {
        assert!(cfg.election_ticks > 0 && cfg.heartbeat_ticks > 0);
        let snap = snap.unwrap_or_else(|| Snapshot {
            membership: Membership {
                voters: cfg.voters.iter().copied().collect(),
                learners: BTreeSet::new(),
                new_voters: None,
            },
            ..Snapshot::default()
        });
        for (i, e) in log.iter().enumerate() {
            assert_eq!(
                e.index,
                snap.index + i as Index + 1,
                "log must be contiguous after the snapshot"
            );
        }
        let mut n = Node {
            rng: mix_seed(cfg.seed),
            cfg,
            term: hs.term,
            voted_for: hs.voted_for,
            role: Role::Follower,
            leader: None,
            followed_leader: None,
            commit: snap.index,
            applied: snap.index,
            snap,
            log,
            conf: Membership::default(),
            conf_index: 0,
            conf_history: Vec::new(),
            elapsed: 0,
            timeout: 0,
            votes: BTreeSet::new(),
            next: BTreeMap::new(),
            matched: BTreeMap::new(),
            snap_sent: BTreeMap::new(),
            snap_partial: None,
            ticks: 0,
            active: BTreeSet::new(),
            quorum_elapsed: 0,
            read_seq: 0,
            read_acks: BTreeMap::new(),
            reads: VecDeque::new(),
            transfer_to: None,
            out: Output::default(),
        };
        n.conf_history = n
            .log
            .iter()
            .filter_map(|e| e.conf.clone().map(|m| (e.index, m)))
            .collect();
        n.sync_conf();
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
    /// Entries after the snapshot.
    pub fn log(&self) -> &[Entry] {
        &self.log
    }
    /// The entry at `index`, if it is in the log (not compacted).
    pub fn entry(&self, index: Index) -> Option<&Entry> {
        let i = index.checked_sub(self.snap.index + 1)?;
        self.log.get(i as usize)
    }
    /// The latest snapshot, if the log was ever compacted.
    pub fn snapshot(&self) -> Option<&Snapshot> {
        (self.snap.index > 0).then_some(&self.snap)
    }
    /// The latest membership in the log (in effect even if uncommitted).
    pub fn membership(&self) -> &Membership {
        &self.conf
    }
    pub fn commit(&self) -> Index {
        self.commit
    }
    pub fn last_index(&self) -> Index {
        self.snap.index + self.log.len() as Index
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
                // While a transfer waits for its target to catch up, new
                // entries would move the finish line; refuse them (the
                // transfer expires within one election timeout).
                if self.role == Role::Leader && self.transfer_to.is_none() {
                    self.out.proposed = Some(self.append_local(data, None));
                    self.broadcast_append();
                    self.maybe_commit();
                }
            }
            Input::ProposeConf(cc) => self.propose_conf(cc),
            Input::TransferLeadership { to } => self.transfer_leadership(to),
            Input::ReadIndex(ctx) => self.read_index(ctx),
            Input::Compact { index, data } => self.compact(index, data),
        }
        while self.applied < self.commit {
            self.applied += 1;
            let e = self.entry(self.applied).expect("committed entry in log");
            self.out.apply.push(e.clone());
        }
        if self.hard_state() != hs {
            self.out.hard_state = Some(self.hard_state());
        }
        std::mem::take(&mut self.out)
    }

    fn last_term(&self) -> Term {
        self.log.last().map_or(self.snap.term, |e| e.term)
    }
    /// Term of the entry at `i`; `None` if beyond the log or compacted away.
    fn term_at(&self, i: Index) -> Option<Term> {
        if i == self.snap.index {
            return Some(self.snap.term);
        }
        self.entry(i).map(|e| e.term)
    }
    /// True if this node is a voter of either set of a joint configuration:
    /// old-set voters keep voting until the change finalizes, and new-set
    /// voters vote from the moment the joint entry is in their log.
    fn is_voter(&self) -> bool {
        self.conf.voters.contains(&self.cfg.id)
            || self
                .conf
                .new_voters
                .as_ref()
                .is_some_and(|v| v.contains(&self.cfg.id))
    }
    /// True if `ids` holds a majority of the voters — of both voter sets
    /// while joint, so elections, check-quorum and ReadIndex cannot be
    /// decided by the old or the new set alone.
    fn has_quorum(&self, ids: &BTreeSet<NodeId>) -> bool {
        let majority = |v: &BTreeSet<NodeId>| v.intersection(ids).count() > v.len() / 2;
        majority(&self.conf.voters) && self.conf.new_voters.as_ref().is_none_or(majority)
    }
    fn other_voters(&self) -> Vec<NodeId> {
        let id = self.cfg.id;
        self.conf
            .all_voters()
            .into_iter()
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

    /// Set the effective membership from `conf_history` (the latest
    /// configuration entry still in the log) or, when the log holds none,
    /// from the snapshot. Callers maintain `conf_history` alongside every
    /// log/snapshot mutation, so this never scans the log.
    fn sync_conf(&mut self) {
        (self.conf, self.conf_index) = match self.conf_history.last() {
            Some((index, m)) => (m.clone(), *index),
            None => (self.snap.membership.clone(), self.snap.index),
        };
    }

    /// Drop configuration entries at or after `index` (a truncation cut the
    /// log there). Returns true if any were dropped, i.e. the effective
    /// membership may have reverted to an earlier configuration.
    fn truncate_conf_history(&mut self, index: Index) -> bool {
        let keep = self.conf_history.partition_point(|(i, _)| *i < index);
        let dropped = keep < self.conf_history.len();
        self.conf_history.truncate(keep);
        dropped
    }

    /// Drop configuration entries at or before `index` (compaction or a
    /// snapshot now covers them; the snapshot membership carries the latest
    /// of them).
    fn drop_covered_conf_history(&mut self, index: Index) {
        let covered = self.conf_history.partition_point(|(i, _)| *i <= index);
        self.conf_history.drain(..covered);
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
        self.ticks = self.ticks.saturating_add(1);
        self.elapsed = self.elapsed.saturating_add(1);
        if self.role == Role::Leader {
            if let Some((to, deadline)) = self.transfer_to {
                if !self.is_transfer_target(to) {
                    self.transfer_to = None;
                    self.out.transfer = Some(TransferOutcome::Cancelled);
                } else if self.ticks >= deadline {
                    // The target did not catch up in time (dead or
                    // partitioned): keep leading and accept proposals
                    // again instead of wedging on it.
                    self.transfer_to = None;
                    self.out.transfer = Some(TransferOutcome::Expired);
                }
            }
            self.quorum_elapsed += 1;
            if self.quorum_elapsed >= self.cfg.election_ticks {
                // Check-quorum: without recent contact from a majority we may
                // have been deposed, so stop accepting writes and reads.
                self.quorum_elapsed = 0;
                let mut active = std::mem::take(&mut self.active);
                active.insert(self.cfg.id);
                if !self.has_quorum(&active) {
                    return self.become_follower(self.term, None);
                }
            }
            if self.elapsed >= self.cfg.heartbeat_ticks {
                self.elapsed = 0;
                self.broadcast_append();
                if !self.reads.is_empty() {
                    self.broadcast_read_probe();
                }
            }
        } else if self.elapsed >= self.timeout && self.is_voter() {
            self.start_pre_vote();
        }
    }

    fn become_follower(&mut self, term: Term, leader: Option<NodeId>) {
        if term > self.term {
            self.term = term;
            self.voted_for = None;
            // A partial snapshot from the previous term's leader is stale;
            // the new leader's chunks start a fresh transfer.
            self.snap_partial = None;
        }
        self.role = Role::Follower;
        self.leader = leader;
        self.followed_leader = None;
        self.votes.clear();
        self.snap_sent.clear();
        if self.transfer_to.take().is_some() && self.out.transfer.is_none() {
            self.out.transfer = Some(TransferOutcome::Cancelled);
        }
        for (_, ctx, _) in std::mem::take(&mut self.reads) {
            self.out.reads.push(ReadState { ctx, index: None });
        }
        self.reset_timer();
    }

    /// Pre-vote (§9.6 of Ongaro's thesis): ask whether we could win before
    /// bumping the term, so a partitioned node cannot disrupt the cluster.
    fn start_pre_vote(&mut self) {
        self.role = Role::PreCandidate;
        // Remember whom we followed in this term (a repeat pre-vote keeps
        // the original): a TimeoutNow from that leader racing this
        // timeout is still a legitimate transfer, not a rejection.
        if self.leader.is_some() {
            self.followed_leader = self.leader;
        }
        self.leader = None;
        self.reset_timer();
        self.votes = BTreeSet::from([self.cfg.id]);
        if self.has_quorum(&self.votes) {
            return self.start_election();
        }
        let (li, lt, t) = (self.last_index(), self.last_term(), self.term + 1);
        for p in self.other_voters() {
            let body = Body::PreVote {
                last_index: li,
                last_term: lt,
            };
            self.send(p, t, body);
        }
    }

    fn start_election(&mut self) {
        self.snap_partial = None;
        self.term += 1;
        self.voted_for = Some(self.cfg.id);
        self.role = Role::Candidate;
        self.leader = None;
        self.followed_leader = None;
        self.reset_timer();
        self.votes = BTreeSet::from([self.cfg.id]);
        if self.has_quorum(&self.votes) {
            return self.become_leader();
        }
        let (li, lt, t) = (self.last_index(), self.last_term(), self.term);
        for p in self.other_voters() {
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
        self.quorum_elapsed = 0;
        self.active.clear();
        self.read_acks.clear();
        self.next.clear();
        self.matched.clear();
        self.snap_sent.clear();
        self.snap_partial = None;
        self.sync_progress();
        // A no-op entry of the new term lets earlier-term entries commit (§5.4.2).
        self.append_local(Vec::new(), None);
        self.broadcast_append();
        self.maybe_commit();
    }

    /// Track replication progress for exactly the current members.
    fn sync_progress(&mut self) {
        let (id, next) = (self.cfg.id, self.last_index() + 1);
        let conf = &self.conf;
        self.next.retain(|p, _| conf.contains(*p));
        self.matched.retain(|p, _| conf.contains(*p));
        self.snap_sent.retain(|p, _| conf.contains(*p));
        for p in conf
            .all_voters()
            .into_iter()
            .chain(conf.learners.iter().copied())
        {
            if p != id && !self.next.contains_key(&p) {
                self.next.insert(p, next);
                self.matched.insert(p, 0);
            }
        }
    }

    fn append_local(&mut self, data: Vec<u8>, conf: Option<Membership>) -> Index {
        let e = Entry {
            term: self.term,
            index: self.last_index() + 1,
            data,
            conf,
        };
        if let Some(m) = &e.conf {
            self.conf_history.push((e.index, m.clone()));
            self.conf = m.clone();
            self.conf_index = e.index;
        }
        self.log.push(e.clone());
        self.out.persist.push(e);
        self.last_index()
    }

    fn propose_conf(&mut self, cc: ConfChange) {
        // One change at a time, and only after this leader has committed an
        // entry of its own term: otherwise two leaders could each commit a
        // different single-server change (Ongaro, raft-dev 2015).
        let ready = self.role == Role::Leader
            && self.transfer_to.is_none()
            && self.conf_index <= self.commit
            && self.term_at(self.commit) == Some(self.term);
        let Some(m) = self.conf.apply(cc).filter(|_| ready) else {
            return;
        };
        self.out.proposed = Some(self.append_local(Vec::new(), Some(m)));
        self.sync_progress();
        self.broadcast_append();
        self.maybe_commit();
    }

    /// True if `to` may receive leadership: a voter of the old set and,
    /// while joint, of the new set too, so the target can lead under
    /// either configuration the cluster may settle on.
    fn is_transfer_target(&self, to: NodeId) -> bool {
        self.conf.voters.contains(&to)
            && self
                .conf
                .new_voters
                .as_ref()
                .is_none_or(|v| v.contains(&to))
    }

    fn transfer_leadership(&mut self, to: NodeId) {
        let refusal = if self.role != Role::Leader {
            Some(TransferRefusal::NotLeader)
        } else if to == self.cfg.id {
            Some(TransferRefusal::SelfTransfer)
        } else if !self.is_transfer_target(to) {
            Some(TransferRefusal::NotVoter)
        } else if self.transfer_to.is_some() {
            Some(TransferRefusal::AlreadyInProgress)
        } else {
            None
        };
        if let Some(r) = refusal {
            self.out.transfer = Some(TransferOutcome::Refused(r));
            return;
        }
        if self.matched.get(&to).copied().unwrap_or(0) >= self.last_index() {
            self.send_timeout_now(to);
        } else {
            // Bring the target up to date first (thesis §3.10): replicate
            // now, refuse new proposals meanwhile (see `step`), and send
            // TimeoutNow from the acknowledgement that catches it up.
            let deadline = self.ticks + u64::from(self.cfg.election_ticks);
            self.transfer_to = Some((to, deadline));
            self.out.transfer = Some(TransferOutcome::WaitingForCatchUp);
            self.send_append(to);
        }
    }

    /// Send TimeoutNow to a caught-up target and step down, so this node
    /// neither re-wins nor splits the target's election: it follows the
    /// target (rejecting other pre-votes for one election timeout) and
    /// its own election timer restarts. If the message is lost or the
    /// target is dead, the remaining voters' ordinary election timeouts
    /// still elect a leader.
    fn send_timeout_now(&mut self, to: NodeId) {
        self.transfer_to = None;
        self.send(to, self.term, Body::TimeoutNow);
        self.become_follower(self.term, Some(to));
        self.out.transfer = Some(TransferOutcome::Sent);
    }

    /// Complete a waiting transfer whose target just caught up. Called
    /// after replication acknowledgements; a no-op otherwise.
    fn maybe_finish_transfer(&mut self) {
        if self.role != Role::Leader {
            return;
        }
        if let Some((to, _)) = self.transfer_to {
            if !self.is_transfer_target(to) {
                self.transfer_to = None;
                self.out.transfer = Some(TransferOutcome::Cancelled);
            } else if self.matched.get(&to).copied().unwrap_or(0) >= self.last_index() {
                self.send_timeout_now(to);
            }
        }
    }

    fn compact(&mut self, index: Index, data: Vec<u8>) {
        if index <= self.snap.index || index > self.applied {
            return;
        }
        let term = self.term_at(index).expect("applied entry in log");
        // The snapshot membership is the latest configuration at or before
        // `index`: the last covered history entry, else the old snapshot's.
        let covered = self.conf_history.partition_point(|(i, _)| *i <= index);
        let membership = match covered.checked_sub(1) {
            Some(i) => self.conf_history[i].1.clone(),
            None => self.snap.membership.clone(),
        };
        self.log.drain(..(index - self.snap.index) as usize);
        self.drop_covered_conf_history(index);
        self.snap = Snapshot {
            index,
            term,
            membership,
            data,
        };
        // If the latest configuration was just compacted away, conf_index
        // advances to the snapshot index; a later configuration entry in
        // the remaining log keeps its own index.
        self.sync_conf();
        self.out.snapshot = Some(self.snap.clone());
    }

    fn read_index(&mut self, ctx: u64) {
        // The commit index is only known to be up to date once the leader
        // has committed an entry of its own term (thesis §6.4).
        if self.role != Role::Leader || self.term_at(self.commit) != Some(self.term) {
            self.out.reads.push(ReadState { ctx, index: None });
            return;
        }
        self.read_seq += 1;
        self.reads.push_back((self.read_seq, ctx, self.commit));
        self.broadcast_read_probe();
        self.release_reads();
    }

    fn broadcast_read_probe(&mut self) {
        let seq = self.read_seq;
        for p in self.other_voters() {
            self.send(p, self.term, Body::ReadProbe { seq });
        }
    }

    /// Answer every pending read whose probe a quorum has echoed.
    fn release_reads(&mut self) {
        while let Some(&(seq, ctx, index)) = self.reads.front() {
            let mut acked: BTreeSet<NodeId> = self
                .read_acks
                .iter()
                .filter(|&(_, &s)| s >= seq)
                .map(|(&p, _)| p)
                .collect();
            acked.insert(self.cfg.id);
            if !self.has_quorum(&acked) {
                break;
            }
            self.reads.pop_front();
            self.out.reads.push(ReadState {
                ctx,
                index: Some(index),
            });
        }
    }

    fn broadcast_append(&mut self) {
        for p in self.next.keys().copied().collect::<Vec<_>>() {
            self.send_append(p);
        }
    }

    fn send_append(&mut self, to: NodeId) {
        let prev_index = self.next[&to] - 1;
        if prev_index < self.snap.index {
            return self.send_snapshot(to);
        }
        let prev_term = self.term_at(prev_index).expect("next index within log");
        let start = (prev_index - self.snap.index) as usize;
        let end = self.log.len().min(start + MAX_BATCH);
        let body = Body::Append {
            prev_index,
            prev_term,
            entries: self.log[start..end].to_vec(),
            commit: self.commit,
        };
        self.send(to, self.term, body);
    }

    /// Send the next snapshot chunks to a peer whose next index was
    /// compacted away, honouring the flow-control window: at most
    /// `SNAPSHOT_WINDOW_CHUNKS` chunks unacknowledged per peer, each at
    /// most `SNAPSHOT_CHUNK_BYTES` of payload. When everything sent is
    /// still unacknowledged, resends are suppressed for one election
    /// timeout (so a lagging follower does not get the snapshot again on
    /// every heartbeat); after that interval the transfer resumes from
    /// the last acknowledged byte, so a dropped chunk costs only the
    /// unacknowledged window, never the acknowledged prefix. The
    /// outstanding transfer is cleared when the peer acknowledges the
    /// installed snapshot, when leadership is lost, and when the peer
    /// leaves the membership.
    fn send_snapshot(&mut self, to: NodeId) {
        let total = self.snap.data.len();
        let stale = self
            .snap_sent
            .get(&to)
            .is_none_or(|t| (t.index, t.term, t.total) != (self.snap.index, self.snap.term, total));
        if stale {
            // A newer snapshot supersedes any transfer in flight.
            self.snap_sent.insert(
                to,
                SnapTransfer {
                    index: self.snap.index,
                    term: self.snap.term,
                    total,
                    acked: 0,
                    sent: 0,
                    last_sent: self.ticks,
                    sent_empty: false,
                },
            );
        }
        let window = SNAPSHOT_WINDOW_CHUNKS * SNAPSHOT_CHUNK_BYTES;
        let t = self.snap_sent.get_mut(&to).expect("transfer just ensured");
        if t.sent >= total && (total > 0 || t.sent_empty) || t.sent - t.acked >= window {
            // Nothing new may go out until an acknowledgement arrives.
            // After one election timeout without one, assume the
            // unacknowledged chunks were dropped and resume from the
            // acknowledged prefix.
            let resend_after = u64::from(self.cfg.election_ticks);
            if self.ticks.saturating_sub(t.last_sent) < resend_after {
                return;
            }
            t.sent = t.acked;
            t.sent_empty = false;
        }
        let mut chunks = Vec::new();
        loop {
            let t = self.snap_sent.get(&to).expect("transfer present");
            let (offset, acked) = (t.sent, t.acked);
            if offset >= total && !(total == 0 && offset == 0 && acked == 0 && chunks.is_empty()) {
                break;
            }
            if offset - acked >= window {
                break;
            }
            let end = total.min(offset + SNAPSHOT_CHUNK_BYTES);
            chunks.push(SnapshotChunk {
                index: self.snap.index,
                term: self.snap.term,
                membership: self.snap.membership.clone(),
                offset: offset as u64,
                total: total as u64,
                data: self.snap.data[offset..end].to_vec(),
            });
            let t = self.snap_sent.get_mut(&to).expect("transfer present");
            t.sent = end;
            t.last_sent = self.ticks;
            if total == 0 {
                t.sent_empty = true;
                break;
            }
        }
        for chunk in chunks {
            self.send(to, self.term, Body::SnapshotChunk(chunk));
        }
    }

    fn maybe_commit(&mut self) {
        // The highest index a majority of `voters` holds: the median match
        // index, counting this leader's whole log for itself.
        let quorum_index = |voters: &BTreeSet<NodeId>| {
            let mut m: Vec<Index> = voters
                .iter()
                .map(|&v| match v == self.cfg.id {
                    true => self.last_index(),
                    false => self.matched.get(&v).copied().unwrap_or(0),
                })
                .collect();
            m.sort_unstable_by(|a, b| b.cmp(a));
            m[m.len() / 2]
        };
        // While joint, an entry commits only once a majority of both sets
        // holds it, so the commit index is the lower of the two medians.
        let mut n = quorum_index(&self.conf.voters);
        if let Some(new) = &self.conf.new_voters {
            n = n.min(quorum_index(new));
        }
        // Only entries of the current term commit by counting replicas (§5.4.2).
        if n > self.commit && self.term_at(n) == Some(self.term) {
            self.commit = n;
        }
        // A leader removed from the voters steps down once the change
        // commits. While joint it is still an old-set voter, so a leader
        // missing from the new set steps down only when the finalize entry
        // commits and leaves it in no voter set.
        if !self.is_voter() && self.conf_index <= self.commit {
            self.become_follower(self.term, None);
        }
    }

    fn on_message(&mut self, m: Message) {
        if m.to != self.cfg.id {
            return;
        }
        // Vote requests are answered whatever our membership says: a lagging
        // node must be able to vote for a voter it has not heard of yet (thesis
        // §4.1). Pre-vote and the lease check below keep removed nodes from
        // disrupting the cluster.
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
                        if self.has_quorum(&self.votes) {
                            self.start_election();
                        }
                    }
                } else if m.term > self.term {
                    self.become_follower(m.term, None);
                }
                return;
            }
            Body::Append {
                prev_index,
                prev_term,
                ref entries,
                ..
            } if !append_ok(m.term, prev_index, prev_term, entries) => {
                self.out.rejected += 1;
                return;
            }
            Body::SnapshotChunk(ref c) if !chunk_ok(m.term, c) => {
                self.out.rejected += 1;
                return;
            }
            _ => {}
        }

        if m.term > self.term {
            let from_leader = matches!(
                m.body,
                Body::Append { .. }
                    | Body::SnapshotChunk(_)
                    | Body::ReadProbe { .. }
                    | Body::TimeoutNow
            );
            self.become_follower(m.term, from_leader.then_some(m.from));
        } else if m.term < self.term {
            // Tell a stale candidate or leader about the newer term.
            match m.body {
                Body::Vote { .. } => {
                    self.send(m.from, self.term, Body::VoteResp { granted: false })
                }
                Body::Append { .. } | Body::SnapshotChunk(_) | Body::ReadProbe { .. } => {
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
        if self.role == Role::Leader {
            self.active.insert(m.from);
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
                    if self.has_quorum(&self.votes) {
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
            Body::SnapshotChunk(c) => self.on_snapshot_chunk(m.from, m.term, c),
            Body::SnapshotResp {
                index,
                term,
                received,
                gap,
                done,
            } => {
                if self.role == Role::Leader {
                    self.on_snapshot_resp(m.from, index, term, received, gap, done);
                }
            }
            Body::ReadProbe { seq } => {
                if !self.follow(m.from) {
                    return;
                }
                self.send(m.from, self.term, Body::ReadProbeResp { seq });
            }
            Body::ReadProbeResp { seq } => {
                if self.role == Role::Leader {
                    let s = self.read_acks.entry(m.from).or_default();
                    *s = (*s).max(seq);
                    self.release_reads();
                }
            }
            Body::TimeoutNow => {
                // Campaign at once, skipping pre-vote, but only on the
                // word of the leader we follow in this term: a TimeoutNow
                // from anyone else (or while we lead this term ourselves)
                // is not a transfer, it is a broken or stale peer. A
                // PreCandidate that followed the sender in this term
                // counts too: its election timeout racing the transfer
                // must not turn a legitimate TimeoutNow into a rejection
                // after the old leader has already stepped down. A
                // Candidate or Leader in the same term rejects it; a
                // duplicate from an earlier term is stale and dropped
                // above without counting as rejected. The election itself
                // is still decided by votes, so a target whose log is
                // behind cannot win on this alone.
                let from_followed = match self.role {
                    Role::Follower => self.leader == Some(m.from),
                    Role::PreCandidate => self.followed_leader == Some(m.from),
                    Role::Candidate | Role::Leader => false,
                };
                if from_followed && self.is_voter() {
                    self.start_election();
                } else {
                    self.out.rejected += 1;
                }
            }
            Body::PreVote { .. } | Body::PreVoteResp { .. } => unreachable!(),
        }
    }

    /// Record contact from the leader of the current term. Returns false, and
    /// counts the message as rejected, if we lead this term ourselves: a peer
    /// claiming the same term's leadership is broken, not a reason to crash.
    fn follow(&mut self, leader: NodeId) -> bool {
        if self.role == Role::Leader {
            self.out.rejected += 1;
            return false;
        }
        if self.role != Role::Follower {
            self.become_follower(self.term, Some(leader));
        } else {
            self.leader = Some(leader);
            self.followed_leader = None;
            self.reset_timer();
        }
        true
    }

    fn on_append(
        &mut self,
        from: NodeId,
        prev_index: Index,
        prev_term: Term,
        entries: Vec<Entry>,
        commit: Index,
    ) {
        if !self.follow(from) {
            return;
        }
        if prev_index < self.commit {
            // Our committed prefix (possibly compacted) is in every current
            // leader's log; ask for what follows it.
            let body = Body::AppendResp {
                success: true,
                index: self.commit,
            };
            return self.send(from, self.term, body);
        }
        if self.term_at(prev_index) != Some(prev_term) {
            let hint = prev_index.saturating_sub(1).min(self.last_index());
            let body = Body::AppendResp {
                success: false,
                index: hint,
            };
            return self.send(from, self.term, body);
        }
        let match_index = prev_index + entries.len() as Index;
        let mut conf_changed = false;
        for e in entries {
            match self.term_at(e.index) {
                Some(t) if t == e.term => continue,
                Some(_) => {
                    // append_ok and the prev_index check above put every entry
                    // past our commit, so this is a local bug, not a peer's.
                    assert!(e.index > self.commit, "conflict at committed index");
                    self.log.truncate((e.index - self.snap.index - 1) as usize);
                    conf_changed |= self.truncate_conf_history(e.index);
                }
                None => {}
            }
            if let Some(m) = &e.conf {
                self.conf_history.push((e.index, m.clone()));
                conf_changed = true;
            }
            self.log.push(e.clone());
            self.out.persist.push(e);
        }
        if conf_changed {
            self.sync_conf();
        }
        // Bound by match_index, not last_index: entries past it are unverified.
        self.commit = self.commit.max(commit.min(match_index));
        let body = Body::AppendResp {
            success: true,
            index: match_index,
        };
        self.send(from, self.term, body);
    }

    fn on_snapshot_chunk(&mut self, from: NodeId, leader_term: Term, c: SnapshotChunk) {
        if !self.follow(from) {
            return;
        }
        let reply =
            |node: &mut Self, index: Index, term: Term, received: u64, gap: bool, done: bool| {
                node.send(
                    from,
                    node.term,
                    Body::SnapshotResp {
                        index,
                        term,
                        received,
                        gap,
                        done,
                    },
                );
            };
        if c.index <= self.commit {
            // Already covered (installed earlier, or committed past it):
            // tell the leader the transfer is done so it can move on to
            // Append, e.g. when the final acknowledgement was dropped.
            // A delayed covered chunk must not clear a partial of a
            // newer snapshot still being received.
            if self
                .snap_partial
                .as_ref()
                .is_none_or(|p| (p.index, p.term) <= (c.index, c.term))
            {
                self.snap_partial = None;
            }
            return reply(self, c.index, c.term, c.total, false, true);
        }
        // Decide whether this chunk starts/continues our partial copy or
        // is a delayed piece of a superseded one.
        if let Some(partial) = &self.snap_partial {
            let same = (partial.index, partial.term) == (c.index, c.term);
            if !same {
                let supersedes = leader_term > partial.leader_term
                    || (c.index, c.term) > (partial.index, partial.term);
                if !supersedes {
                    // Delayed chunk of an older snapshot from this leader:
                    // report the newer partial's progress instead.
                    let (index, term, received) =
                        (partial.index, partial.term, partial.data.len() as u64);
                    return reply(self, index, term, received, false, false);
                }
                self.snap_partial = None;
            } else if partial.total as u64 != c.total || partial.membership != c.membership {
                // Same snapshot identity, different shape: a broken peer.
                self.out.rejected += 1;
                return;
            }
        }
        let partial = self.snap_partial.get_or_insert_with(|| PartialSnapshot {
            index: c.index,
            term: c.term,
            membership: c.membership.clone(),
            total: c.total as usize,
            leader_term,
            data: Vec::new(),
            pending: BTreeMap::new(),
            pending_bytes: 0,
        });
        partial.leader_term = leader_term;
        let offset = c.offset as usize;
        let received = partial.data.len();
        let gap = offset > received;
        if offset <= received {
            // Contiguous (or overlapping a duplicate): keep only the new
            // suffix, then drain any pending chunks the gap-fill unblocks.
            let skip = received - offset;
            if skip < c.data.len() {
                partial.data.extend_from_slice(&c.data[skip..]);
            }
            while let Some(next) = partial.pending.remove(&(partial.data.len() as u64)) {
                partial.pending_bytes -= next.len();
                partial.data.extend_from_slice(&next);
            }
            // Pending chunks now fully covered by the prefix are dead.
            let covered: Vec<u64> = partial
                .pending
                .iter()
                .filter(|&(&o, d)| o as usize + d.len() <= partial.data.len())
                .map(|(&o, _)| o)
                .collect();
            for o in covered {
                if let Some(d) = partial.pending.remove(&o) {
                    partial.pending_bytes -= d.len();
                }
            }
        } else if !partial.pending.contains_key(&c.offset)
            && partial.pending_bytes + c.data.len() <= SNAPSHOT_WINDOW_CHUNKS * SNAPSHOT_CHUNK_BYTES
        {
            // Out of order: buffer it, bounded by the leader's window, so
            // a reordered chunk is not resent. Beyond the bound it is
            // dropped and the acknowledgement below makes the leader
            // resume from the contiguous prefix.
            partial.pending_bytes += c.data.len();
            partial.pending.insert(c.offset, c.data.clone());
        }
        let partial = self.snap_partial.as_ref().expect("partial present");
        if partial.data.len() < partial.total {
            // Partial snapshots are never installed or otherwise visible.
            let (index, term, received) = (partial.index, partial.term, partial.data.len() as u64);
            return reply(self, index, term, received, gap, false);
        }
        let partial = self.snap_partial.take().expect("partial present");
        let snap = Snapshot {
            index: partial.index,
            term: partial.term,
            membership: partial.membership,
            data: partial.data,
        };
        let (index, term, total) = (snap.index, snap.term, snap.data.len() as u64);
        self.install_snapshot(snap);
        reply(self, index, term, total, false, true);
    }

    /// Install a complete snapshot newer than our commit index.
    fn install_snapshot(&mut self, s: Snapshot) {
        debug_assert!(s.index > self.commit);
        if self.term_at(s.index) == Some(s.term) {
            // Keep the matching suffix, including any configuration
            // entries in it; the snapshot covers the rest.
            self.log.drain(..(s.index - self.snap.index) as usize);
            self.drop_covered_conf_history(s.index);
        } else {
            self.log.clear();
            self.conf_history.clear();
        }
        self.commit = s.index;
        self.applied = s.index;
        self.snap = s;
        self.sync_conf();
        self.out.snapshot = Some(self.snap.clone());
    }

    fn on_snapshot_resp(
        &mut self,
        from: NodeId,
        index: Index,
        term: Term,
        received: u64,
        gap: bool,
        done: bool,
    ) {
        // Replies from nodes that are no longer members are ignored.
        let (Some(&matched), Some(&next)) = (self.matched.get(&from), self.next.get(&from)) else {
            return;
        };
        if done {
            if index > self.last_index() {
                // A follower cannot hold a snapshot past our log.
                self.out.rejected += 1;
                return;
            }
            // A stale `done` for an older snapshot must not clear the
            // transfer of a newer one still in flight.
            if self
                .snap_sent
                .get(&from)
                .is_none_or(|t| (t.index, t.term) == (index, term))
            {
                self.snap_sent.remove(&from);
            }
            if index > matched {
                self.matched.insert(from, index);
                self.maybe_commit();
                if self.role != Role::Leader {
                    return;
                }
            }
            self.next.insert(from, next.max(index + 1));
            if self.next[&from] <= self.last_index() {
                self.send_append(from);
            }
            self.maybe_finish_transfer();
            return;
        }
        let Some(t) = self.snap_sent.get_mut(&from) else {
            return;
        };
        if (t.index, t.term) != (index, term) || received > t.total as u64 {
            // Acknowledgement for a superseded transfer, or claiming more
            // than the snapshot holds: ignore it; the resend interval
            // recovers a live transfer.
            return;
        }
        let received = received as usize;
        if received < t.acked {
            // The follower holds less than it once acknowledged: it
            // restarted mid-transfer and lost its volatile partial (or
            // this is a reordered stale ack). Rewind to what it reports
            // and resume from there; duplicate chunks from a merely
            // stale ack are trimmed by the follower, while never
            // rewinding would stall a restarted follower forever.
            t.acked = received;
            t.sent = received;
        } else if received > t.acked {
            t.acked = received;
        }
        // The follower may hold bytes from an earlier transfer of the same
        // snapshot that this transfer has not sent yet.
        t.sent = t.sent.max(t.acked);
        if gap {
            // The follower is missing bytes we already sent (a chunk was
            // dropped, or reordered past its buffer): rewind so the next
            // send resumes exactly at the acknowledged prefix. Chunks the
            // follower buffered out of order come back as duplicates and
            // are trimmed there. A plain progress ack must not do this:
            // the rest of the window is still in flight.
            t.sent = t.acked;
        }
        self.send_snapshot(from);
    }

    fn on_append_resp(&mut self, from: NodeId, success: bool, index: Index) {
        // Replies from nodes that are no longer members are ignored.
        let (Some(&matched), Some(&next)) = (self.matched.get(&from), self.next.get(&from)) else {
            return;
        };
        if success && index > self.last_index() {
            // A follower cannot match entries we never had.
            self.out.rejected += 1;
            return;
        }
        if success {
            if index >= self.snap.index {
                // The peer holds the snapshot (its reply index is at least
                // the snapshot index), so nothing is outstanding.
                self.snap_sent.remove(&from);
            }
            if index > matched {
                self.matched.insert(from, index);
                self.maybe_commit();
                if self.role != Role::Leader {
                    return;
                }
            }
            self.next.insert(from, next.max(index + 1));
            if self.next[&from] <= self.last_index() {
                self.send_append(from);
            }
            self.maybe_finish_transfer();
        } else {
            // Stale rejections can only move next down to matched + 1.
            let n = next.min(index.saturating_add(1)).max(matched + 1);
            if n != next {
                self.next.insert(from, n);
                self.send_append(from);
            }
        }
    }
}
/// Shape check for an `Append` from a peer: `prev_term` is 0 iff `prev_index`
/// is 0, and entries are contiguous from `prev_index + 1` with terms that are
/// at least 1, non-decreasing from `prev_term`, and not above the message term.
fn append_ok(term: Term, prev_index: Index, prev_term: Term, entries: &[Entry]) -> bool {
    if (prev_index == 0) != (prev_term == 0) {
        return false;
    }
    let (mut index, mut last_term) = (prev_index, prev_term.max(1));
    entries.iter().all(|e| {
        let ok = Some(e.index) == index.checked_add(1) && last_term <= e.term && e.term <= term;
        (index, last_term) = (e.index, e.term);
        ok
    })
}

/// Shape check for a snapshot chunk from a peer: it names a real snapshot
/// (index and term at least 1, term not above the message term), carries a
/// valid membership, lies inside the declared total, and is at most
/// [`SNAPSHOT_CHUNK_BYTES`] — except a complete single chunk, which is how
/// a pre-chunking peer's whole snapshot decodes (see the wire module).
/// Empty chunks are only the empty snapshot itself.
fn chunk_ok(term: Term, c: &SnapshotChunk) -> bool {
    let len = c.data.len() as u64;
    c.index >= 1
        && c.term >= 1
        && c.term <= term
        && c.membership.is_valid()
        && c.offset.checked_add(len).is_some_and(|end| end <= c.total)
        && usize::try_from(c.total).is_ok()
        && usize::try_from(c.offset).is_ok()
        && (len > 0 || c.total == 0)
        && (c.data.len() <= SNAPSHOT_CHUNK_BYTES || (c.offset == 0 && len == c.total))
}

/// Derive the xorshift state from a user seed with splitmix64, so that
/// distinct seeds (including ones differing only in the lowest bit) give
/// distinct states. xorshift needs a non-zero state.
fn mix_seed(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        z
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

    fn restore(c: Config, hs: HardState, log: Vec<Entry>) -> Node {
        Node::restore(c, hs, None, log)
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
            conf: None,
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
        let mut n = restore(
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
    fn pre_vote_is_refused_while_the_leader_lease_is_live() {
        // A removed or rejoining node with an up-to-date log must not be able
        // to depose a healthy leader: the follower refuses until it has not
        // heard from the leader for a full election timeout.
        let mut n = Node::new(cfg(1, 3));
        let heartbeat = Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![],
            commit: 0,
        };
        n.step(msg(2, 1, 1, heartbeat));
        assert_eq!((n.role(), n.term()), (Role::Follower, 1));
        let pre_vote = || {
            msg(
                3,
                1,
                2,
                Body::PreVote {
                    last_index: 0,
                    last_term: 0,
                },
            )
        };
        let granted = |out: &Output| match out.messages.as_slice() {
            [m] => match m.body {
                Body::PreVoteResp { granted } => granted,
                ref b => panic!("unexpected reply {b:?}"),
            },
            other => panic!("expected one reply, got {other:?}"),
        };
        assert!(!granted(&n.step(pre_vote())), "leader lease is live");
        // Stay inside the lease: still refused just before it expires.
        for _ in 0..n.cfg.election_ticks - 1 {
            n.step(Input::Tick);
        }
        assert_eq!(n.role(), Role::Follower);
        assert!(!granted(&n.step(pre_vote())), "lease has one tick left");
        // One more silent tick completes the lease: the same pre-vote is granted.
        n.step(Input::Tick);
        let out = n.step(pre_vote());
        let resp = out
            .messages
            .iter()
            .find(|m| m.to == 3)
            .expect("reply to the candidate");
        assert_eq!(resp.body, Body::PreVoteResp { granted: true });
        assert_eq!(resp.term, 2, "granted pre-vote carries the proposed term");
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
        let mut n = restore(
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
        let mut n = restore(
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

    /// A follower whose commit is 1 but whose log holds an unverified,
    /// divergent term-1 suffix at indexes 2..=4.
    fn follower_with_divergent_suffix() -> Node {
        let mut f = restore(
            cfg(2, 3),
            HardState {
                term: 1,
                voted_for: None,
            },
            vec![e(1, 1), e(1, 2), e(1, 3), e(1, 4)],
        );
        let append = Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![e(1, 1)],
            commit: 1,
        };
        f.step(msg(1, 2, 1, append));
        assert_eq!((f.commit(), f.last_index()), (1, 4));
        f
    }

    #[test]
    fn append_below_commit_replies_with_commit_not_last_index() {
        let mut f = follower_with_divergent_suffix();
        let stale = Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![],
            commit: 0,
        };
        let out = f.step(msg(1, 2, 3, stale));
        assert_eq!(
            out.messages[0].body,
            Body::AppendResp {
                success: true,
                index: 1
            },
            "must report the commit index, never the unverified last index"
        );
    }

    #[test]
    fn append_below_commit_reply_never_lets_leader_commit_unverified_entries() {
        // Leader 1 has [t1 i1, t2 i2, t2 i3] and wins term 3 with a no-op at 4.
        let mut l = restore(
            cfg(1, 3),
            HardState {
                term: 2,
                voted_for: None,
            },
            vec![e(1, 1), e(2, 2), e(2, 3)],
        );
        while l.role() != Role::PreCandidate {
            l.step(Input::Tick);
        }
        l.step(msg(3, 1, 3, Body::PreVoteResp { granted: true }));
        l.step(msg(3, 1, 3, Body::VoteResp { granted: true }));
        assert_eq!((l.role(), l.term(), l.last_index()), (Role::Leader, 3, 4));
        // A reordered Append from this leader reaches follower 2 with
        // prev_index below the follower's commit; feed its reply back.
        let mut f = follower_with_divergent_suffix();
        let stale = Body::Append {
            prev_index: 0,
            prev_term: 0,
            entries: vec![],
            commit: 0,
        };
        let reply = f.step(msg(1, 2, 3, stale)).messages.remove(0);
        l.step(Input::Message(reply));
        // Follower 2 holds a different index 4 (term 1); counting it as a
        // match would commit the leader's term-3 no-op on a false majority.
        assert_eq!(l.commit(), 0);
    }

    #[test]
    fn heartbeat_does_not_commit_unverified_suffix() {
        // Index 2 and 3 are stale; the leader's commit 3 refers to its own entries.
        let mut n = restore(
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
        let mut n = restore(cfg(1, 3), HardState::default(), vec![e(1, 1)]);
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
        let mut n = restore(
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

    /// Make node 1 of a 3-node cluster leader of the next term, with 2's votes.
    fn elect(n: &mut Node) {
        while n.role() != Role::PreCandidate {
            n.step(Input::Tick);
        }
        let t = n.term() + 1;
        n.step(msg(2, 1, t, Body::PreVoteResp { granted: true }));
        n.step(msg(2, 1, t, Body::VoteResp { granted: true }));
        assert_eq!(n.role(), Role::Leader);
    }

    fn ack(n: &mut Node, from: NodeId, index: Index) -> Output {
        let body = Body::AppendResp {
            success: true,
            index,
        };
        n.step(msg(from, n.id(), n.term(), body))
    }

    fn voters(ids: &[NodeId]) -> BTreeSet<NodeId> {
        ids.iter().copied().collect()
    }

    /// The single chunk carrying a whole (small) snapshot.
    fn chunk_body(snap: &Snapshot) -> Body {
        Body::SnapshotChunk(SnapshotChunk {
            index: snap.index,
            term: snap.term,
            membership: snap.membership.clone(),
            offset: 0,
            total: snap.data.len() as u64,
            data: snap.data.clone(),
        })
    }

    #[test]
    fn compaction_and_install_snapshot() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        for _ in 0..3 {
            l.step(Input::Propose(b"x".to_vec()));
        }
        assert_eq!(ack(&mut l, 2, 4).apply.len(), 4);
        let compact = |index| Input::Compact {
            index,
            data: b"img".to_vec(),
        };
        assert_eq!(l.step(compact(9)).snapshot, None, "beyond applied");
        let snap = l.step(compact(3)).snapshot.expect("snapshot");
        assert_eq!((snap.index, snap.term), (3, 1));
        assert_eq!(snap.membership.voters, voters(&[1, 2, 3]));
        assert_eq!((l.entry(3), l.log().len()), (None, 1));
        assert_eq!(l.step(compact(2)).snapshot, None, "already compacted");

        // Follower 3 needs index 1, which is gone: the heartbeat carries the
        // snapshot instead.
        l.step(Input::Tick);
        let out = l.step(Input::Tick);
        let to3: Vec<_> = out.messages.iter().filter(|m| m.to == 3).collect();
        assert_eq!(to3[0].body, chunk_body(&snap.clone()));

        let mut f = Node::new(cfg(3, 3));
        let out = f.step(msg(1, 3, 1, chunk_body(&snap.clone())));
        assert_eq!(out.snapshot, Some(snap.clone()));
        assert!(out.apply.is_empty(), "state comes from the snapshot");
        assert_eq!((f.commit(), f.last_index(), f.leader()), (3, 3, Some(1)));
        let resp = out.messages[0].body.clone();
        assert_eq!(
            resp,
            Body::SnapshotResp {
                index: 3,
                term: 1,
                received: 3,
                gap: false,
                done: true
            }
        );

        // The leader continues with plain Append after the snapshot.
        let out = l.step(msg(3, 1, 1, resp));
        match &out.messages[0].body {
            Body::Append {
                prev_index,
                entries,
                ..
            } => assert_eq!((*prev_index, entries.len()), (3, 1)),
            b => panic!("expected Append, got {b:?}"),
        }

        // A restart from the snapshot resumes after it.
        let f2 = Node::restore(cfg(3, 3), f.hard_state(), f.snapshot().cloned(), vec![]);
        assert_eq!((f2.commit(), f2.last_index()), (3, 3));
    }

    /// Leader 1 of 3 with entries 1..=4 committed (2 acked), compacted to a
    /// snapshot at index 3. Follower 3 has acked nothing, so it needs the
    /// snapshot; no heartbeat has been sent since compaction.
    fn leader_with_snapshot() -> (Node, Snapshot) {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        for _ in 0..3 {
            l.step(Input::Propose(b"x".to_vec()));
        }
        ack(&mut l, 2, 4);
        let snap = l
            .step(Input::Compact {
                index: 3,
                data: b"img".to_vec(),
            })
            .snapshot
            .expect("snapshot");
        (l, snap)
    }

    /// Tick one heartbeat interval (2 ticks in `cfg`) and return the bodies
    /// sent to `to` across it.
    fn heartbeat_bodies(l: &mut Node, to: NodeId) -> Vec<Body> {
        let mut bodies = Vec::new();
        for _ in 0..2 {
            bodies.extend(
                l.step(Input::Tick)
                    .messages
                    .into_iter()
                    .filter(|m| m.to == to)
                    .map(|m| m.body),
            );
        }
        bodies
    }

    #[test]
    fn snapshot_is_not_resent_on_every_heartbeat() {
        let (mut l, snap) = leader_with_snapshot();
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap)]);
        // Three more heartbeats (6 ticks, inside the 10-tick resend
        // interval): nothing at all goes to the lagging follower.
        for _ in 0..3 {
            assert_eq!(heartbeat_bodies(&mut l, 3), vec![]);
        }
    }

    #[test]
    fn dropped_snapshot_is_resent_after_the_resend_interval() {
        let (mut l, snap) = leader_with_snapshot();
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap.clone())]);
        // The snapshot is dropped (no ack). Heartbeats at +2/+4/+6/+8
        // ticks stay silent; the one at +10 ticks (one election timeout,
        // the resend interval) sends it again, so liveness does not
        // depend on the first copy arriving.
        for _ in 0..4 {
            assert_eq!(heartbeat_bodies(&mut l, 3), vec![]);
        }
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap)]);
    }

    #[test]
    fn snapshot_ack_resumes_append_and_stops_snapshots() {
        let (mut l, snap) = leader_with_snapshot();
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap)]);
        // Follower 3 installs it and acks index 3: the leader immediately
        // continues with the entries after the snapshot.
        let out = ack(&mut l, 3, 3);
        match &out.messages[0].body {
            Body::Append {
                prev_index,
                entries,
                ..
            } => assert_eq!((*prev_index, entries.len()), (3, 1)),
            b => panic!("expected Append, got {b:?}"),
        }
        // Later heartbeats are plain Appends, never another Snapshot.
        for _ in 0..6 {
            for body in heartbeat_bodies(&mut l, 3) {
                assert!(matches!(body, Body::Append { .. }), "got {body:?}");
            }
        }
    }

    #[test]
    fn advanced_snapshot_is_sent_without_waiting_for_the_interval() {
        let (mut l, snap) = leader_with_snapshot();
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap)]);
        // Compact further (index 4 is committed and applied) well inside
        // the resend interval: the newer snapshot goes out at once instead
        // of waiting for the interval of the superseded one.
        let newer = l
            .step(Input::Compact {
                index: 4,
                data: b"img2".to_vec(),
            })
            .snapshot
            .expect("newer snapshot");
        assert_eq!(newer.index, 4);
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&newer)]);
    }

    #[test]
    fn removed_peer_gets_a_fresh_snapshot_when_it_rejoins() {
        let (mut l, snap) = leader_with_snapshot();
        assert_eq!(heartbeat_bodies(&mut l, 3), vec![chunk_body(&snap.clone())]);
        // Remove 3 (conf entry 5, committed by 2's ack), then re-add it as
        // a learner (conf entry 6). Removal must clear the outstanding
        // snapshot state for 3.
        assert!(l
            .step(Input::ProposeConf(ConfChange::Remove(3)))
            .proposed
            .is_some());
        ack(&mut l, 2, 5);
        assert!(l
            .step(Input::ProposeConf(ConfChange::AddLearner(3)))
            .proposed
            .is_some());
        // The rejoined learner reports it matches nothing, so its next
        // index drops into the compacted region: a snapshot is sent
        // immediately, not suppressed by the pre-removal send.
        let body = Body::AppendResp {
            success: false,
            index: 0,
        };
        let out = l.step(msg(3, 1, l.term(), body));
        let bodies: Vec<_> = out.messages.into_iter().map(|m| m.body).collect();
        assert_eq!(bodies, vec![chunk_body(&snap)]);
    }

    /// Leader 1 of 3 compacted to a snapshot at index 3 whose payload is
    /// `len` patterned bytes; follower 3 has acked nothing.
    fn leader_with_large_snapshot(len: usize) -> (Node, Snapshot) {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        for _ in 0..3 {
            l.step(Input::Propose(b"x".to_vec()));
        }
        ack(&mut l, 2, 4);
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let snap = l
            .step(Input::Compact { index: 3, data })
            .snapshot
            .expect("snapshot");
        (l, snap)
    }

    fn chunks_of(bodies: &[Body]) -> Vec<SnapshotChunk> {
        bodies
            .iter()
            .map(|b| match b {
                Body::SnapshotChunk(c) => c.clone(),
                b => panic!("expected SnapshotChunk, got {b:?}"),
            })
            .collect()
    }

    #[test]
    fn snapshot_transfer_is_chunked_flow_controlled_and_resumes() {
        let total = SNAPSHOT_CHUNK_BYTES * 6 + 123;
        let (mut l, snap) = leader_with_large_snapshot(total);
        let mut f = Node::new(cfg(3, 3));
        let mut sent_offsets: Vec<u64> = Vec::new();

        // First heartbeat: exactly one window of chunks, each within the
        // bound — a single whole-snapshot message fails both assertions.
        let first = chunks_of(&heartbeat_bodies(&mut l, 3));
        assert_eq!(first.len(), SNAPSHOT_WINDOW_CHUNKS);
        for (i, c) in first.iter().enumerate() {
            assert!(c.data.len() <= SNAPSHOT_CHUNK_BYTES, "chunk {i} oversized");
            assert_eq!(c.offset, (i * SNAPSHOT_CHUNK_BYTES) as u64);
            assert_eq!(c.total, total as u64);
        }
        sent_offsets.extend(first.iter().map(|c| c.offset));

        // Deliver chunk 0: partial progress is acked, nothing installs.
        let out = f.step(msg(1, 3, 1, Body::SnapshotChunk(first[0].clone())));
        assert_eq!(
            (f.snapshot(), f.commit()),
            (None, 0),
            "partial is invisible"
        );
        let resp = out.messages[0].body.clone();
        assert_eq!(
            resp,
            Body::SnapshotResp {
                index: 3,
                term: 1,
                received: SNAPSHOT_CHUNK_BYTES as u64,
                gap: false,
                done: false
            }
        );
        // The ack refills the window with exactly one new chunk; the
        // in-flight chunks are not resent.
        let out = l.step(msg(3, 1, 1, resp));
        let refill = chunks_of(
            &out.messages
                .iter()
                .filter(|m| m.to == 3)
                .map(|m| m.body.clone())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            refill.iter().map(|c| c.offset).collect::<Vec<_>>(),
            vec![(SNAPSHOT_WINDOW_CHUNKS * SNAPSHOT_CHUNK_BYTES) as u64]
        );
        sent_offsets.extend(refill.iter().map(|c| c.offset));

        // Chunk 2 arrives before chunk 1 (reorder; chunk 1 is dropped
        // for now): the follower buffers it, acks the contiguous prefix
        // with `gap`, and still installs nothing.
        let out = f.step(msg(1, 3, 1, Body::SnapshotChunk(first[2].clone())));
        assert_eq!((f.snapshot(), f.commit()), (None, 0));
        let resp = out.messages[0].body.clone();
        assert_eq!(
            resp,
            Body::SnapshotResp {
                index: 3,
                term: 1,
                received: SNAPSHOT_CHUNK_BYTES as u64,
                gap: true,
                done: false
            }
        );
        // The gap ack resumes from the acknowledged prefix: chunk 0 is
        // never resent, the missing chunk 1 goes out again.
        let out = l.step(msg(3, 1, 1, resp));
        let resumed = chunks_of(
            &out.messages
                .iter()
                .filter(|m| m.to == 3)
                .map(|m| m.body.clone())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            resumed.first().map(|c| c.offset),
            Some(SNAPSHOT_CHUNK_BYTES as u64)
        );
        assert!(resumed
            .iter()
            .all(|c| c.offset >= SNAPSHOT_CHUNK_BYTES as u64));
        sent_offsets.extend(resumed.iter().map(|c| c.offset));

        // Pump the rest with faults: batches reversed (reorder) and the
        // chunk at offset 5 chunks dropped on its first delivery. The
        // transfer must still complete with the exact payload.
        let mut to_follower: Vec<Body> = resumed.into_iter().map(Body::SnapshotChunk).collect();
        to_follower.extend(refill.into_iter().map(Body::SnapshotChunk));
        to_follower.extend(first[1..].iter().cloned().map(Body::SnapshotChunk));
        let drop_offset = (5 * SNAPSHOT_CHUNK_BYTES) as u64;
        let mut dropped = false;
        for _ in 0..100 {
            if f.snapshot().is_some() {
                break;
            }
            to_follower.reverse();
            let mut to_leader = Vec::new();
            for body in to_follower.drain(..) {
                if let Body::SnapshotChunk(c) = &body {
                    assert!(c.data.len() <= SNAPSHOT_CHUNK_BYTES);
                    if c.offset == drop_offset && !dropped {
                        dropped = true;
                        continue;
                    }
                }
                let out = f.step(msg(1, 3, 1, body));
                to_leader.extend(out.messages.into_iter().map(|m| m.body));
            }
            for body in to_leader {
                let out = l.step(msg(3, 1, 1, body));
                for m in out.messages.into_iter().filter(|m| m.to == 3) {
                    if let Body::SnapshotChunk(c) = &m.body {
                        sent_offsets.push(c.offset);
                    }
                    to_follower.push(m.body);
                }
            }
            // Heartbeats also drive the resend interval if an ack was
            // the thing dropped.
            for body in heartbeat_bodies(&mut l, 3) {
                if let Body::SnapshotChunk(c) = &body {
                    sent_offsets.push(c.offset);
                }
                to_follower.push(body);
            }
        }
        assert!(dropped, "the drop fault never fired");
        assert_eq!(f.snapshot(), Some(&snap));
        assert_eq!(f.commit(), 3);
        assert!(
            sent_offsets.len() > 7,
            "transfer was not chunked: {sent_offsets:?}"
        );
    }

    #[test]
    fn newer_snapshot_supersedes_a_partial_and_delayed_chunks_are_ignored() {
        let membership = Membership {
            voters: voters(&[1, 2, 3]),
            learners: BTreeSet::new(),
            new_voters: None,
        };
        let chunk = |index: Index, offset: u64, total: u64, byte: u8| {
            Body::SnapshotChunk(SnapshotChunk {
                index,
                term: 1,
                membership: membership.clone(),
                offset,
                total,
                data: vec![byte; SNAPSHOT_CHUNK_BYTES],
            })
        };
        let mut f = Node::new(cfg(3, 3));
        // First half of the snapshot at index 3, then the first half of a
        // newer one at index 4 from the same leader: the partial is
        // replaced, not merged.
        f.step(msg(
            1,
            3,
            1,
            chunk(3, 0, (2 * SNAPSHOT_CHUNK_BYTES) as u64, 3),
        ));
        f.step(msg(
            1,
            3,
            1,
            chunk(4, 0, (2 * SNAPSHOT_CHUNK_BYTES) as u64, 4),
        ));
        // A delayed second half of the older snapshot must not complete
        // (or corrupt) the newer partial.
        let out = f.step(msg(
            1,
            3,
            1,
            chunk(
                3,
                SNAPSHOT_CHUNK_BYTES as u64,
                (2 * SNAPSHOT_CHUNK_BYTES) as u64,
                3,
            ),
        ));
        assert_eq!((f.snapshot(), f.commit()), (None, 0));
        assert_eq!(
            out.messages[0].body,
            Body::SnapshotResp {
                index: 4,
                term: 1,
                received: SNAPSHOT_CHUNK_BYTES as u64,
                gap: false,
                done: false
            }
        );
        // The newer snapshot's second half installs exactly its payload.
        let out = f.step(msg(
            1,
            3,
            1,
            chunk(
                4,
                SNAPSHOT_CHUNK_BYTES as u64,
                (2 * SNAPSHOT_CHUNK_BYTES) as u64,
                4,
            ),
        ));
        let installed = out.snapshot.expect("installed");
        assert_eq!(installed.index, 4);
        assert!(installed.data.iter().all(|&b| b == 4));
    }

    #[test]
    fn delayed_covered_chunk_does_not_clear_a_newer_partial() {
        let membership = Membership {
            voters: voters(&[1, 2, 3]),
            learners: BTreeSet::new(),
            new_voters: None,
        };
        let chunk = |index: Index, offset: u64, total: u64, byte: u8| {
            Body::SnapshotChunk(SnapshotChunk {
                index,
                term: 1,
                membership: membership.clone(),
                offset,
                total,
                data: vec![byte; SNAPSHOT_CHUNK_BYTES],
            })
        };
        let mut f = Node::new(cfg(3, 3));
        // Install the snapshot at index 3, then receive the first half
        // of a newer one at index 4.
        f.step(msg(1, 3, 1, chunk(3, 0, SNAPSHOT_CHUNK_BYTES as u64, 3)));
        assert_eq!(f.commit(), 3);
        f.step(msg(
            1,
            3,
            1,
            chunk(4, 0, (2 * SNAPSHOT_CHUNK_BYTES) as u64, 4),
        ));
        // A delayed chunk of the already-covered index 3 snapshot
        // (reorder) is answered done but must not clear the newer
        // partial.
        let out = f.step(msg(1, 3, 1, chunk(3, 0, SNAPSHOT_CHUNK_BYTES as u64, 3)));
        assert_eq!(
            out.messages[0].body,
            Body::SnapshotResp {
                index: 3,
                term: 1,
                received: SNAPSHOT_CHUNK_BYTES as u64,
                gap: false,
                done: true
            }
        );
        // The newer snapshot's second half still installs exactly its
        // payload.
        let out = f.step(msg(
            1,
            3,
            1,
            chunk(
                4,
                SNAPSHOT_CHUNK_BYTES as u64,
                (2 * SNAPSHOT_CHUNK_BYTES) as u64,
                4,
            ),
        ));
        let installed = out.snapshot.expect("installed");
        assert_eq!(installed.index, 4);
        assert!(installed.data.iter().all(|&b| b == 4));
    }

    #[test]
    fn transfer_recovers_when_the_follower_restarts_mid_transfer() {
        let total = SNAPSHOT_CHUNK_BYTES * 6 + 123;
        let (mut l, snap) = leader_with_large_snapshot(total);
        let mut f = Node::new(cfg(3, 3));

        // Chunk 0 is delivered and acknowledged, so the leader's acked
        // prefix advances past it.
        let first = chunks_of(&heartbeat_bodies(&mut l, 3));
        let out = f.step(msg(1, 3, 1, Body::SnapshotChunk(first[0].clone())));
        let resp = out.messages[0].body.clone();
        let out = l.step(msg(3, 1, 1, resp));
        let mut to_follower: Vec<Body> = first[1..]
            .iter()
            .cloned()
            .map(Body::SnapshotChunk)
            .collect();
        to_follower.extend(
            out.messages
                .into_iter()
                .filter(|m| m.to == 3)
                .map(|m| m.body),
        );

        // The follower restarts: its volatile partial is gone, so every
        // later chunk is answered with a gap ack reporting received=0,
        // below the leader's acked prefix. The leader must rewind and
        // resend from there instead of stalling forever.
        let mut f = Node::new(cfg(3, 3));
        let mut resent_offsets: Vec<u64> = Vec::new();
        for _ in 0..100 {
            if f.snapshot().is_some() {
                break;
            }
            let mut to_leader = Vec::new();
            for body in to_follower.drain(..) {
                let out = f.step(msg(1, 3, 1, body));
                to_leader.extend(out.messages.into_iter().map(|m| m.body));
            }
            for body in to_leader {
                let out = l.step(msg(3, 1, 1, body));
                for m in out.messages.into_iter().filter(|m| m.to == 3) {
                    if let Body::SnapshotChunk(c) = &m.body {
                        resent_offsets.push(c.offset);
                    }
                    to_follower.push(m.body);
                }
            }
            for body in heartbeat_bodies(&mut l, 3) {
                if let Body::SnapshotChunk(c) = &body {
                    resent_offsets.push(c.offset);
                }
                to_follower.push(body);
            }
        }
        assert!(
            resent_offsets.contains(&0),
            "chunk 0 was never resent after the restart: {resent_offsets:?}"
        );
        assert_eq!(f.snapshot(), Some(&snap));
        assert_eq!(f.commit(), 3);
    }

    #[test]
    fn malformed_snapshot_chunks_are_rejected() {
        let membership = Membership {
            voters: voters(&[1, 2, 3]),
            learners: BTreeSet::new(),
            new_voters: None,
        };
        let base = SnapshotChunk {
            index: 3,
            term: 1,
            membership: membership.clone(),
            offset: 0,
            total: 10,
            data: vec![1; 10],
        };
        let cases: Vec<(&str, SnapshotChunk)> = vec![
            (
                "index 0",
                SnapshotChunk {
                    index: 0,
                    ..base.clone()
                },
            ),
            (
                "term 0",
                SnapshotChunk {
                    term: 0,
                    ..base.clone()
                },
            ),
            (
                "term above message term",
                SnapshotChunk {
                    term: 9,
                    ..base.clone()
                },
            ),
            (
                "past the total",
                SnapshotChunk {
                    offset: 5,
                    ..base.clone()
                },
            ),
            (
                "offset overflow",
                SnapshotChunk {
                    offset: u64::MAX,
                    ..base.clone()
                },
            ),
            (
                "empty chunk of a non-empty snapshot",
                SnapshotChunk {
                    data: vec![],
                    ..base.clone()
                },
            ),
            (
                "oversized non-complete chunk",
                SnapshotChunk {
                    total: (2 * SNAPSHOT_CHUNK_BYTES) as u64,
                    data: vec![1; SNAPSHOT_CHUNK_BYTES + 1],
                    ..base.clone()
                },
            ),
            (
                "invalid membership",
                SnapshotChunk {
                    membership: Membership::default(),
                    ..base.clone()
                },
            ),
        ];
        for (name, c) in cases {
            let mut f = Node::new(cfg(3, 3));
            let out = f.step(msg(1, 3, 1, Body::SnapshotChunk(c)));
            assert_eq!(out.rejected, 1, "{name}");
            assert!(out.messages.is_empty() && out.snapshot.is_none(), "{name}");
            assert_eq!((f.term(), f.commit()), (0, 0), "{name}");
        }
    }

    #[test]
    fn install_snapshot_keeps_only_a_matching_suffix() {
        let log = vec![e(1, 1), e(1, 2), e(1, 3)];
        let snap = |term| Snapshot {
            index: 2,
            term,
            membership: Membership {
                voters: voters(&[1, 2, 3]),
                learners: BTreeSet::new(),
                new_voters: None,
            },
            data: vec![],
        };
        let mut n = restore(cfg(1, 3), HardState::default(), log.clone());
        n.step(msg(2, 1, 1, chunk_body(&snap(1))));
        assert_eq!((n.log(), n.commit()), (&[e(1, 3)][..], 2));

        let mut n = restore(cfg(1, 3), HardState::default(), log.clone());
        n.step(msg(2, 1, 2, chunk_body(&snap(2))));
        assert_eq!((n.log().len(), n.last_index(), n.commit()), (0, 2, 2));

        // A snapshot at or below the commit index changes nothing.
        let mut n = restore(cfg(1, 3), HardState::default(), log);
        let append = Body::Append {
            prev_index: 3,
            prev_term: 1,
            entries: vec![],
            commit: 3,
        };
        n.step(msg(2, 1, 1, append));
        let out = n.step(msg(2, 1, 1, chunk_body(&snap(1))));
        assert_eq!((out.snapshot, n.log().len()), (None, 3));
        assert_eq!(
            out.messages[0].body,
            Body::SnapshotResp {
                index: 2,
                term: 1,
                received: 0,
                gap: false,
                done: true
            }
        );
    }

    #[test]
    fn check_quorum_steps_down_without_contact() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        for _ in 0..50 {
            l.step(Input::Tick);
            ack(&mut l, 2, 1);
        }
        assert_eq!(l.role(), Role::Leader, "one follower is a quorum of 3");
        // The last ack still counts for the period that is running.
        for _ in 0..19 {
            l.step(Input::Tick);
        }
        assert_eq!(l.role(), Role::Leader, "period not over yet");
        l.step(Input::Tick);
        assert_eq!((l.role(), l.leader()), (Role::Follower, None));
    }

    #[test]
    fn check_quorum_ignores_contact_from_learners() {
        // 3 voters and 2 learners, restored from a snapshot that carries the
        // membership.
        let snap = Snapshot {
            index: 1,
            term: 1,
            membership: Membership {
                voters: voters(&[1, 2, 3]),
                learners: voters(&[4, 5]),
                new_voters: None,
            },
            data: vec![],
        };
        let hs = HardState {
            term: 1,
            voted_for: None,
        };
        let mut l = Node::restore(cfg(1, 3), hs, Some(snap), vec![]);
        elect(&mut l);
        let last = l.last_index();
        // Learners answer every period, voters stay silent.
        for _ in 0..10 {
            ack(&mut l, 4, last);
            ack(&mut l, 5, last);
            l.step(Input::Tick);
        }
        assert_eq!(
            (l.role(), l.leader()),
            (Role::Follower, None),
            "learner contact alone is not a quorum"
        );
    }

    #[test]
    fn read_index_needs_current_term_commit_and_quorum() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        let rs = |ctx, index| vec![ReadState { ctx, index }];
        assert_eq!(l.step(Input::ReadIndex(7)).reads, rs(7, None));
        ack(&mut l, 2, 1);
        let out = l.step(Input::ReadIndex(8));
        assert!(out.reads.is_empty(), "not confirmed yet");
        let probes: Vec<_> = out.messages.iter().map(|m| (m.to, &m.body)).collect();
        let probe = Body::ReadProbe { seq: 1 };
        assert_eq!(probes, vec![(2, &probe), (3, &probe)]);

        let mut f = Node::new(cfg(3, 3));
        let out = f.step(msg(1, 3, 1, probe));
        assert_eq!(out.messages[0].body, Body::ReadProbeResp { seq: 1 });
        assert_eq!(f.leader(), Some(1));

        let out = l.step(msg(3, 1, 1, Body::ReadProbeResp { seq: 1 }));
        assert_eq!(out.reads, rs(8, Some(1)));

        // A pending read fails when leadership is lost.
        l.step(Input::ReadIndex(9));
        let out = l.step(msg(2, 1, 5, Body::VoteResp { granted: false }));
        assert_eq!(out.reads, rs(9, None));
        assert_eq!(l.step(Input::ReadIndex(10)).reads, rs(10, None));
    }

    #[test]
    fn membership_change_one_at_a_time() {
        let mut l = Node::new(cfg(1, 1));
        while l.role() != Role::Leader {
            l.step(Input::Tick);
        }
        let out = l.step(Input::ProposeConf(ConfChange::AddLearner(2)));
        assert_eq!(out.proposed, Some(2));
        assert_eq!(l.commit(), 2, "learners do not count towards the quorum");
        assert_eq!(l.membership().learners, voters(&[2]));
        assert!(out.messages.iter().any(|m| m.to == 2));

        // The learner replicates but never campaigns.
        let mut learner = Node::new(Config {
            voters: vec![1],
            ..cfg(2, 1)
        });
        for _ in 0..100 {
            assert!(learner.step(Input::Tick).messages.is_empty());
        }

        let out = l.step(Input::ProposeConf(ConfChange::Promote(2)));
        assert_eq!(out.proposed, Some(3));
        assert_eq!(l.membership().voters, voters(&[1, 2]));
        assert_eq!(l.commit(), 2, "needs the new voter's ack");
        let busy = l.step(Input::ProposeConf(ConfChange::AddLearner(3)));
        assert_eq!(busy.proposed, None, "previous change is uncommitted");
        ack(&mut l, 2, 3);
        assert_eq!(l.commit(), 3);

        // The leader removes itself and steps down once that commits.
        let out = l.step(Input::ProposeConf(ConfChange::Remove(1)));
        assert_eq!(out.proposed, Some(4));
        assert_eq!(l.role(), Role::Leader);
        ack(&mut l, 2, 4);
        assert_eq!((l.commit(), l.role()), (4, Role::Follower));
        for _ in 0..100 {
            assert!(l.step(Input::Tick).messages.is_empty(), "not a voter");
        }
    }

    #[test]
    fn membership_apply_rejects_invalid_changes() {
        let m = Membership {
            voters: voters(&[1]),
            learners: voters(&[2]),
            new_voters: None,
        };
        assert_eq!(m.apply(ConfChange::AddLearner(1)), None);
        assert_eq!(m.apply(ConfChange::AddLearner(2)), None);
        assert_eq!(m.apply(ConfChange::Promote(1)), None);
        assert_eq!(m.apply(ConfChange::Remove(3)), None);
        assert_eq!(m.apply(ConfChange::Remove(1)), None, "last voter");
        assert_eq!(m.apply(ConfChange::Remove(2)).unwrap().learners.len(), 0);
    }

    #[test]
    fn membership_joint_enter_and_finalize() {
        let m = Membership {
            voters: voters(&[1, 2, 3]),
            learners: voters(&[9]),
            new_voters: None,
        };
        assert!(!m.is_joint());
        assert_eq!(m.apply(ConfChange::FinalizeJoint), None, "not joint");
        // Empty, unchanged, and learner-containing new sets do not apply.
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[]))), None);
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[1, 2, 3]))), None);
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[3, 9]))), None);

        let joint = m
            .apply(ConfChange::EnterJoint(voters(&[3, 4, 5])))
            .expect("enter joint");
        assert!(joint.is_joint());
        assert_eq!(joint.voters, voters(&[1, 2, 3]), "old set kept");
        assert_eq!(joint.new_voters, Some(voters(&[3, 4, 5])));
        assert_eq!(joint.learners, voters(&[9]), "learners unchanged");
        assert_eq!(joint.all_voters(), voters(&[1, 2, 3, 4, 5]));
        assert!(joint.contains(4) && joint.contains(9) && !joint.contains(6));

        // While joint: no re-entering, no ambiguous single-server edits, and
        // a new-set voter cannot be re-added as a learner.
        assert_eq!(joint.apply(ConfChange::EnterJoint(voters(&[1]))), None);
        assert_eq!(joint.apply(ConfChange::Promote(9)), None);
        assert_eq!(joint.apply(ConfChange::Remove(1)), None);
        assert_eq!(joint.apply(ConfChange::AddLearner(4)), None);
        let joint = joint
            .apply(ConfChange::AddLearner(6))
            .expect("learner of neither set");
        assert_eq!(joint.learners, voters(&[6, 9]));

        let done = joint.apply(ConfChange::FinalizeJoint).expect("finalize");
        assert!(!done.is_joint());
        assert_eq!(done.voters, voters(&[3, 4, 5]));
        assert_eq!(done.learners, voters(&[6, 9]));
        // Single-server changes work again after finalizing.
        assert_eq!(
            done.apply(ConfChange::Promote(9)).unwrap().voters,
            voters(&[3, 4, 5, 9])
        );
    }

    #[test]
    fn guard_one_uncommitted_conf_change() {
        // While the EnterJoint entry is uncommitted, no second change of any
        // kind is proposed; the same holds while FinalizeJoint is
        // uncommitted. Each refusal leaves the membership untouched.
        let mut l = Node::new(cfg(1, 1));
        while l.role() != Role::Leader {
            l.step(Input::Tick);
        }
        let out = l.step(Input::ProposeConf(ConfChange::EnterJoint(voters(&[1, 2]))));
        assert_eq!(out.proposed, Some(2));
        assert_eq!(l.commit(), 1, "joint entry uncommitted");
        for cc in [
            ConfChange::FinalizeJoint,
            ConfChange::AddLearner(3),
            ConfChange::EnterJoint(voters(&[1])),
            ConfChange::Remove(1),
        ] {
            let out = l.step(Input::ProposeConf(cc));
            assert_eq!(out.proposed, None, "one uncommitted change at a time");
            assert!(l.membership().is_joint());
            assert_eq!(l.last_index(), 2, "refusal appends nothing");
        }
        ack(&mut l, 2, 2);
        assert_eq!(l.commit(), 2);
        let out = l.step(Input::ProposeConf(ConfChange::FinalizeJoint));
        assert_eq!(out.proposed, Some(3));
        assert_eq!(l.commit(), 2, "finalize entry uncommitted");
        for cc in [
            ConfChange::EnterJoint(voters(&[1])),
            ConfChange::AddLearner(3),
            ConfChange::Promote(3),
        ] {
            let out = l.step(Input::ProposeConf(cc));
            assert_eq!(out.proposed, None, "one uncommitted change at a time");
            assert_eq!(l.membership().voters, voters(&[1, 2]));
            assert_eq!(l.last_index(), 3, "refusal appends nothing");
        }
        ack(&mut l, 2, 3);
        assert_eq!(l.commit(), 3);
        let out = l.step(Input::ProposeConf(ConfChange::AddLearner(3)));
        assert_eq!(out.proposed, Some(4), "changes resume after commit");
    }

    #[test]
    fn guard_no_entering_joint_from_joint() {
        let m = Membership {
            voters: voters(&[1, 2, 3]),
            learners: voters(&[9]),
            new_voters: None,
        };
        let joint = m
            .apply(ConfChange::EnterJoint(voters(&[3, 4, 5])))
            .expect("enter joint");
        // Neither a different new set nor the same one re-enters.
        assert_eq!(
            joint.apply(ConfChange::EnterJoint(voters(&[4, 5, 6]))),
            None
        );
        assert_eq!(
            joint.apply(ConfChange::EnterJoint(voters(&[3, 4, 5]))),
            None
        );
        assert_eq!(
            joint.apply(ConfChange::EnterJoint(voters(&[1, 2, 3]))),
            None
        );
        // After finalizing, entering joint again is fine.
        let done = joint.apply(ConfChange::FinalizeJoint).expect("finalize");
        assert!(done
            .apply(ConfChange::EnterJoint(voters(&[5, 6])))
            .expect("re-enter after finalize")
            .is_joint());
    }

    #[test]
    fn guard_empty_and_duplicate_sets_rejected() {
        let m = Membership {
            voters: voters(&[1, 2, 3]),
            learners: voters(&[9]),
            new_voters: None,
        };
        assert!(m.is_valid());
        // Empty new set, unchanged set (a duplicate of the old set), and a
        // new set duplicating a learner as a voter do not apply.
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[]))), None);
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[1, 2, 3]))), None);
        assert_eq!(m.apply(ConfChange::EnterJoint(voters(&[9]))), None);
        // Entering joint from an empty voter set does not apply.
        let empty = Membership::default();
        assert!(!empty.is_valid());
        assert_eq!(empty.apply(ConfChange::EnterJoint(voters(&[1]))), None);
        // Finalizing a joint configuration whose new set is empty would
        // leave no voters; it is refused instead.
        let hollow = Membership {
            voters: voters(&[1]),
            learners: BTreeSet::new(),
            new_voters: Some(BTreeSet::new()),
        };
        assert!(!hollow.is_valid());
        assert_eq!(hollow.apply(ConfChange::FinalizeJoint), None);
        // is_valid names every overlap the wire decoder must reject.
        for bad in [
            Membership {
                voters: voters(&[1]),
                learners: voters(&[1]),
                new_voters: None,
            },
            Membership {
                voters: voters(&[1]),
                learners: voters(&[2]),
                new_voters: Some(voters(&[2, 3])),
            },
            Membership {
                voters: voters(&[1, 2]),
                learners: BTreeSet::new(),
                new_voters: Some(voters(&[1, 2])),
            },
        ] {
            assert!(!bad.is_valid(), "{bad:?}");
        }
    }

    #[test]
    fn guard_learner_changes_while_joint() {
        let m = Membership {
            voters: voters(&[1, 2, 3]),
            learners: voters(&[9]),
            new_voters: None,
        };
        let joint = m
            .apply(ConfChange::EnterJoint(voters(&[3, 4, 5])))
            .expect("enter joint");
        // Promotion and removal are refused while joint, whichever set the
        // target belongs to: learner, old-only voter, new-only voter, and
        // the voter present in both sets.
        assert_eq!(joint.apply(ConfChange::Promote(9)), None);
        assert_eq!(joint.apply(ConfChange::Remove(9)), None);
        assert_eq!(joint.apply(ConfChange::Remove(1)), None);
        assert_eq!(joint.apply(ConfChange::Remove(4)), None);
        assert_eq!(joint.apply(ConfChange::Remove(3)), None);
        // Nobody already in the configuration can be re-added as a learner.
        for id in [1, 3, 4, 9] {
            assert_eq!(joint.apply(ConfChange::AddLearner(id)), None, "id {id}");
        }
        // A fresh learner joins, survives finalizing, and can then be
        // promoted or removed as usual.
        let joint = joint
            .apply(ConfChange::AddLearner(6))
            .expect("fresh learner while joint");
        assert_eq!(joint.learners, voters(&[6, 9]));
        let done = joint.apply(ConfChange::FinalizeJoint).expect("finalize");
        assert_eq!(done.learners, voters(&[6, 9]));
        assert_eq!(
            done.apply(ConfChange::Promote(6)).unwrap().voters,
            voters(&[3, 4, 5, 6])
        );
        assert_eq!(
            done.apply(ConfChange::Remove(9)).unwrap().learners,
            voters(&[6])
        );
    }

    #[test]
    fn joint_change_proposes_and_replicates_to_new_voters() {
        // One old voter enters a joint configuration adding voter 2, then
        // finalizes once 2 has acked the joint entry. The new set {1, 2}
        // needs both members for a majority, so the joint entry does not
        // commit on the leader alone.
        let mut l = Node::new(cfg(1, 1));
        while l.role() != Role::Leader {
            l.step(Input::Tick);
        }
        let out = l.step(Input::ProposeConf(ConfChange::EnterJoint(voters(&[1, 2]))));
        assert_eq!(out.proposed, Some(2));
        assert!(l.membership().is_joint());
        assert!(
            out.messages.iter().any(|m| m.to == 2),
            "new voter receives the log while joint"
        );
        assert_eq!(l.commit(), 1, "joint entry needs a new-set majority too");
        ack(&mut l, 2, 2);
        assert_eq!(l.commit(), 2);
        let out = l.step(Input::ProposeConf(ConfChange::FinalizeJoint));
        assert_eq!(out.proposed, Some(3));
        assert_eq!(l.membership().voters, voters(&[1, 2]));
        assert!(!l.membership().is_joint());
        ack(&mut l, 2, 3);
        assert_eq!(l.commit(), 3);
    }

    /// Leader 1 of old voters {1, 2, 3}, joint with `new`, joint entry
    /// committed. The no-op is index 1 and the joint entry index 2.
    fn joint_leader(new: &[NodeId]) -> Node {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        ack(&mut l, 2, 1);
        let out = l.step(Input::ProposeConf(ConfChange::EnterJoint(voters(new))));
        assert_eq!(out.proposed, Some(2));
        for &v in new {
            if v != 1 {
                ack(&mut l, v, 2);
            }
        }
        ack(&mut l, 2, 2);
        assert_eq!(l.commit(), 2, "joint entry committed");
        assert!(l.membership().is_joint());
        l
    }

    #[test]
    fn joint_commit_needs_majority_of_both_sets() {
        // Old {1, 2, 3} -> new {3, 4, 5}: neither set's majority alone
        // commits, in either direction.
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        ack(&mut l, 2, 1);
        l.step(Input::ProposeConf(ConfChange::EnterJoint(voters(&[
            3, 4, 5,
        ]))));
        ack(&mut l, 2, 2);
        assert_eq!(l.commit(), 1, "old majority only (1, 2)");
        ack(&mut l, 3, 2);
        assert_eq!(l.commit(), 1, "old majority, one of three new voters");
        ack(&mut l, 4, 2);
        assert_eq!(l.commit(), 2, "majorities of both sets");

        // A plain entry while joint is held to the same rule, including
        // when the new set answers first.
        l.step(Input::Propose(b"x".to_vec()));
        ack(&mut l, 4, 3);
        ack(&mut l, 5, 3);
        assert_eq!(l.commit(), 2, "new majority only (4, 5)");
        ack(&mut l, 2, 3);
        assert_eq!(l.commit(), 3, "leader + 2 is an old majority too");
    }

    #[test]
    fn joint_election_needs_majority_of_both_sets() {
        // A node whose snapshot carries joint old {1, 2, 3} / new {4, 5, 6}.
        // The sets are disjoint, so each direction can be isolated: an
        // old-set candidate with only old votes and a new-set candidate
        // with only new votes both stay unelected (election safety while
        // joint), and either wins once both majorities vote for it.
        let joint_node = |id: NodeId| {
            let snap = Snapshot {
                index: 1,
                term: 1,
                membership: Membership {
                    voters: voters(&[1, 2, 3]),
                    learners: BTreeSet::new(),
                    new_voters: Some(voters(&[4, 5, 6])),
                },
                data: vec![],
            };
            Node::restore(cfg(id, 3), HardState::default(), Some(snap), vec![])
        };

        let mut n = joint_node(1);
        while n.role() != Role::PreCandidate {
            n.step(Input::Tick);
        }
        n.step(msg(2, 1, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::PreCandidate, "old majority only");
        n.step(msg(4, 1, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::PreCandidate, "one of three new voters");
        n.step(msg(5, 1, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::Candidate, "majorities of both sets");
        n.step(msg(2, 1, 1, Body::VoteResp { granted: true }));
        n.step(msg(4, 1, 1, Body::VoteResp { granted: true }));
        assert_eq!(n.role(), Role::Candidate, "real votes need both too");
        n.step(msg(6, 1, 1, Body::VoteResp { granted: true }));
        assert_eq!(n.role(), Role::Leader);

        // A new-set-only voter may campaign while joint, but the new set
        // alone cannot elect it either.
        let mut n = joint_node(4);
        while n.role() != Role::PreCandidate {
            n.step(Input::Tick);
        }
        n.step(msg(5, 4, 1, Body::PreVoteResp { granted: true }));
        n.step(msg(6, 4, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::PreCandidate, "new majority only");
        n.step(msg(1, 4, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::PreCandidate, "one of three old voters");
        n.step(msg(2, 4, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::Candidate);
    }

    #[test]
    fn joint_leader_removal_completes_and_steps_down() {
        // Old {1, 2, 3} -> new {2, 3, 4}: leader 1 is not in the new set.
        // It keeps leading while joint (it is still an old-set voter),
        // finalizes, and steps down once the finalize entry commits on a
        // new-set majority; afterwards it never campaigns again.
        let mut l = joint_leader(&[2, 3, 4]);
        assert_eq!(l.role(), Role::Leader, "old-set voter still leads");
        let out = l.step(Input::ProposeConf(ConfChange::FinalizeJoint));
        assert_eq!(out.proposed, Some(3));
        ack(&mut l, 2, 3);
        assert_eq!(l.commit(), 2, "one of three new voters");
        assert_eq!(l.role(), Role::Leader);
        ack(&mut l, 3, 3);
        assert_eq!(l.commit(), 3, "new-set majority commits the finalize");
        assert_eq!(l.role(), Role::Follower, "removed leader steps down");
        assert_eq!(l.membership().voters, voters(&[2, 3, 4]));
        for _ in 0..100 {
            assert!(l.step(Input::Tick).messages.is_empty(), "not a voter");
        }
    }

    #[test]
    fn joint_check_quorum_and_read_index_need_both_sets() {
        // Old {1, 2, 3} -> new {1, 4, 5}. Contact from the old set alone
        // neither confirms leadership for a read nor keeps the leader in
        // office under check-quorum.
        let mut l = joint_leader(&[1, 4, 5]);
        let out = l.step(Input::ReadIndex(7));
        assert!(out.reads.is_empty());
        let out = l.step(msg(2, 1, 1, Body::ReadProbeResp { seq: 1 }));
        assert!(out.reads.is_empty(), "old majority only");
        let out = l.step(msg(4, 1, 1, Body::ReadProbeResp { seq: 1 }));
        assert_eq!(
            out.reads,
            vec![ReadState {
                ctx: 7,
                index: Some(2)
            }],
            "majorities of both sets confirm the read"
        );

        // Old-set contact alone is not a joint quorum, so check-quorum
        // deposes the leader within a period or two (it may campaign
        // again afterwards; it is a voter of both sets here).
        let mut stepped_down = false;
        for _ in 0..50 {
            l.step(Input::Tick);
            if l.role() != Role::Leader {
                stepped_down = true;
                break;
            }
            ack(&mut l, 2, 2);
        }
        assert!(stepped_down, "check-quorum steps the leader down");
    }

    #[test]
    fn lagging_node_votes_for_unknown_voter_but_ignores_its_acks() {
        // Node 1 has not seen the entry that made 4 a voter; it must still vote,
        // or a cluster whose majority lags behind a membership change deadlocks.
        let mut n = Node::new(cfg(1, 3));
        let vote = Body::Vote {
            last_index: 9,
            last_term: 9,
        };
        let out = n.step(msg(4, 1, 9, vote));
        assert_eq!(out.messages[0].body, Body::VoteResp { granted: true });
        let mut n = Node::new(cfg(1, 3));
        elect(&mut n);
        let out = ack(&mut n, 4, 1);
        assert!(out.messages.is_empty());
        assert_eq!(n.commit(), 0);
    }

    #[test]
    fn leader_rejects_conf_change_before_committing_in_its_term() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        let out = l.step(Input::ProposeConf(ConfChange::AddLearner(4)));
        assert_eq!(out.proposed, None);
        ack(&mut l, 2, 1);
        let out = l.step(Input::ProposeConf(ConfChange::AddLearner(4)));
        assert_eq!(out.proposed, Some(2));
    }

    #[test]
    fn votes_from_non_voters_do_not_count() {
        let mut n = Node::new(cfg(1, 3));
        while n.role() != Role::PreCandidate {
            n.step(Input::Tick);
        }
        n.step(msg(4, 1, 1, Body::PreVoteResp { granted: true }));
        assert_eq!(n.role(), Role::PreCandidate, "4 is not a voter");
        n.step(msg(2, 1, 1, Body::PreVoteResp { granted: true }));
        n.step(msg(4, 1, 1, Body::VoteResp { granted: true }));
        assert_eq!(n.role(), Role::Candidate, "4 is not a voter");
        n.step(msg(3, 1, 1, Body::VoteResp { granted: true }));
        assert_eq!(n.role(), Role::Leader);
    }

    #[test]
    fn snapshot_records_membership_at_its_index() {
        let mut l = Node::new(cfg(1, 1));
        while l.role() != Role::Leader {
            l.step(Input::Tick);
        }
        l.step(Input::ProposeConf(ConfChange::AddLearner(2)));
        l.step(Input::Propose(b"x".to_vec()));
        l.step(Input::ProposeConf(ConfChange::AddLearner(3)));
        assert_eq!(l.commit(), 4);
        let snap = l
            .step(Input::Compact {
                index: 3,
                data: vec![],
            })
            .snapshot
            .expect("snapshot");
        assert_eq!(snap.membership.learners, voters(&[2]));
        assert_eq!(l.membership().learners, voters(&[2, 3]));

        // Restoring from snapshot + log yields the latest membership again.
        let r = Node::restore(cfg(1, 1), l.hard_state(), Some(snap), l.log().to_vec());
        assert_eq!(r.membership(), l.membership());
        let r = Node::restore(cfg(1, 1), l.hard_state(), l.snapshot().cloned(), vec![]);
        assert_eq!(r.membership().learners, voters(&[2]));
    }

    #[test]
    fn truncated_conf_entry_reverts_membership() {
        // Membership is tracked incrementally, so truncating the latest
        // configuration entry must revert to the previous configuration,
        // and truncating the last one must revert to the snapshot
        // membership (here the bootstrap voters at index 0).
        let conf = |term, index, learners: &[NodeId]| Entry {
            term,
            index,
            data: vec![],
            conf: Some(Membership {
                voters: voters(&[1, 2, 3]),
                learners: voters(learners),
                new_voters: None,
            }),
        };
        let append = |prev_index, prev_term, entries| Body::Append {
            prev_index,
            prev_term,
            entries,
            commit: 0,
        };
        let mut n = Node::new(cfg(1, 3));
        n.step(msg(
            2,
            1,
            1,
            append(0, 0, vec![conf(1, 1, &[4]), e(1, 2), conf(1, 3, &[4, 5])]),
        ));
        assert_eq!(n.membership().learners, voters(&[4, 5]));
        assert_eq!(n.conf_index, 3);

        // A conflicting entry at index 3 truncates the second configuration.
        n.step(msg(2, 1, 2, append(2, 1, vec![e(2, 3)])));
        assert_eq!(n.membership().learners, voters(&[4]));
        assert_eq!(n.conf_index, 1);

        // Truncating the remaining configuration reverts to the snapshot
        // (bootstrap) membership at the snapshot index.
        n.step(msg(2, 1, 3, append(0, 0, vec![e(3, 1)])));
        assert_eq!(n.membership().voters, voters(&[1, 2, 3]));
        assert!(n.membership().learners.is_empty());
        assert_eq!(n.conf_index, 0);

        // Same fallback against a real snapshot: a configuration entry after
        // the snapshot is truncated away, leaving the snapshot membership
        // and its index.
        let snap = Snapshot {
            index: 2,
            term: 1,
            membership: Membership {
                voters: voters(&[1, 2, 3]),
                learners: voters(&[4]),
                new_voters: None,
            },
            data: vec![],
        };
        let mut n = Node::restore(
            cfg(1, 3),
            HardState {
                term: 1,
                voted_for: None,
            },
            Some(snap),
            vec![conf(1, 3, &[4, 5])],
        );
        assert_eq!(n.membership().learners, voters(&[4, 5]));
        assert_eq!(n.conf_index, 3);
        n.step(msg(2, 1, 2, append(2, 1, vec![e(2, 3)])));
        assert_eq!(n.membership().learners, voters(&[4]));
        assert_eq!(n.conf_index, 2, "snapshot index, not the truncated entry");

        // Compacting past the latest configuration keeps the membership and
        // advances conf_index to the snapshot index.
        let mut l = Node::new(cfg(1, 1));
        while l.role() != Role::Leader {
            l.step(Input::Tick);
        }
        l.step(Input::ProposeConf(ConfChange::AddLearner(2)));
        l.step(Input::Propose(b"x".to_vec()));
        assert_eq!(l.conf_index, 2);
        l.step(Input::Compact {
            index: 3,
            data: vec![],
        });
        assert_eq!(l.membership().learners, voters(&[2]));
        assert_eq!(l.conf_index, 3);
    }

    #[test]
    fn malformed_append_is_dropped_without_touching_the_follower() {
        let log = vec![e(1, 1), e(2, 2), e(2, 3)];
        let hs = HardState {
            term: 3,
            voted_for: None,
        };
        let append = |prev_index, prev_term, entries| Body::Append {
            prev_index,
            prev_term,
            entries,
            commit: 3,
        };
        let cases = [
            ("prev_term without prev_index", append(0, 2, vec![e(1, 1)])),
            ("prev_index without prev_term", append(1, 0, vec![e(1, 2)])),
            ("first entry not at prev + 1", append(1, 1, vec![e(2, 1)])),
            ("gap", append(3, 2, vec![e(3, 5)])),
            ("repeated index", append(1, 1, vec![e(2, 2), e(2, 2)])),
            ("term below prev_term", append(3, 2, vec![e(1, 4)])),
            ("decreasing terms", append(1, 1, vec![e(3, 2), e(2, 3)])),
            ("term above message term", append(3, 2, vec![e(6, 4)])),
            ("term 0 entry", append(0, 0, vec![e(0, 1)])),
            ("index overflow", append(Index::MAX, 1, vec![e(1, 0)])),
        ];
        for (name, body) in cases {
            // At the current term and at a newer one: neither may move the term.
            for term in [3, 5] {
                let mut n = restore(cfg(1, 3), hs, log.clone());
                let out = n.step(msg(2, 1, term, body.clone()));
                assert_eq!(out.rejected, 1, "{name} at term {term}");
                assert_eq!(n.log(), &log[..], "{name} at term {term}");
                assert_eq!((n.term(), n.commit()), (3, 0), "{name} at term {term}");
                assert!(out.messages.is_empty() && out.persist.is_empty(), "{name}");
            }
        }
        // The same node still accepts a well-formed append.
        let mut n = restore(cfg(1, 3), hs, log.clone());
        let out = n.step(msg(2, 1, 3, append(3, 2, vec![e(3, 4)])));
        assert_eq!((out.rejected, n.last_index()), (0, 4));
    }

    #[test]
    fn malformed_second_leader_is_dropped_by_the_leader() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        let (term, log) = (l.term(), l.log().to_vec());
        let snap = Snapshot {
            index: 5,
            term,
            membership: l.membership().clone(),
            data: vec![],
        };
        let bodies = [
            Body::Append {
                prev_index: 1,
                prev_term: term,
                entries: vec![e(term, 2)],
                commit: 2,
            },
            chunk_body(&snap),
            Body::ReadProbe { seq: 1 },
        ];
        for body in bodies {
            let out = l.step(msg(2, 1, term, body.clone()));
            assert_eq!(out.rejected, 1, "{body:?}");
            assert!(out.messages.is_empty(), "{body:?}");
            assert_eq!((l.role(), l.term()), (Role::Leader, term));
            assert_eq!((l.log(), l.commit()), (&log[..], 0));
        }
    }

    #[test]
    fn malformed_append_resp_is_dropped_by_the_leader() {
        let mut l = Node::new(cfg(1, 3));
        elect(&mut l);
        let log = l.log().to_vec();
        // Success beyond our log would commit or send entries we do not have.
        let out = ack(&mut l, 2, 7);
        assert_eq!(out.rejected, 1);
        assert!(out.messages.is_empty() && out.apply.is_empty());
        assert_eq!((l.log(), l.commit()), (&log[..], 0));
        // A failure hint at the top of the index range must not overflow.
        let body = Body::AppendResp {
            success: false,
            index: Index::MAX,
        };
        let out = l.step(msg(2, 1, l.term(), body));
        assert_eq!(out.rejected, 0);
        assert_eq!(l.role(), Role::Leader);
        // The follower can still catch up normally afterwards.
        assert_eq!(ack(&mut l, 2, 1).apply.len(), 1);
    }

    #[test]
    fn seeds_give_distinct_first_election_timeouts() {
        // A wide timeout range, so that distinct states collide only with
        // negligible probability (the default range has 10 values for 16 seeds).
        let first: Vec<u32> = (1..=16u64)
            .map(|seed| {
                let mut n = Node::new(Config {
                    election_ticks: 1 << 30,
                    seed,
                    ..cfg(1, 3)
                });
                n.reset_timer();
                n.timeout
            })
            .collect();
        for i in 0..first.len() {
            for j in i + 1..first.len() {
                assert_ne!(first[i], first[j], "seeds {} and {} collide", i + 1, j + 1);
            }
        }
    }

    #[test]
    fn seeds_zero_still_runs_the_prng() {
        let mut n = Node::new(Config {
            seed: 0,
            ..cfg(1, 3)
        });
        assert_ne!(n.rng, 0);
        n.reset_timer();
        assert_ne!(n.rng, 0);
    }
}
