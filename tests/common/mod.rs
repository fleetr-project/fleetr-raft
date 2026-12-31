//! Shared Raft simulation harness glue for the test crates that drive a
//! cluster on `fleetr-sim`: `tests/sim.rs` (safety properties under chaos)
//! and `tests/wire.rs` (the same traffic through the wire encoding).
//!
//! A [`Host`] is one Raft node plus what its host persists; every host
//! reports to a shared [`Checker`] while it handles an input, so safety
//! violations are detected in the exact order they happen. [`Cluster`]
//! wraps the harness with the driving helpers both crates use. Test-only
//! extras (the random workload, convergence) stay in `tests/sim.rs`.

use fleetr_raft::{
    Body, ConfChange, Config, Entry, HardState, Index, Input, Membership, Message, Node, NodeId,
    Output, Role, Snapshot, Term, TransferOutcome,
};
use fleetr_sim as sim;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// The body kind of a message, for traffic coverage counts.
pub fn message_kind(m: &Message) -> &'static str {
    match &m.body {
        Body::PreVote { .. } => "prevote",
        Body::PreVoteResp { .. } => "prevote_resp",
        Body::Vote { .. } => "vote",
        Body::VoteResp { .. } => "vote_resp",
        Body::Append { entries, .. } if entries.iter().any(|e| e.conf.is_some()) => "append_conf",
        Body::Append { entries, .. } if !entries.is_empty() => "append",
        Body::Append { .. } => "heartbeat",
        Body::AppendResp { .. } => "append_resp",
        Body::SnapshotChunk(_) => "snapshot",
        Body::SnapshotResp { .. } => "snapshot_resp",
        Body::ReadProbe { .. } => "read_probe",
        Body::ReadProbeResp { .. } => "read_probe_resp",
        Body::TimeoutNow => "timeout_now",
    }
}

/// What a run exercised, to guard against vacuous passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub committed: usize,
    pub snapshots_installed: usize,
    pub reads_served: usize,
    pub conf_changes: usize,
    pub torn_crashes: usize,
    pub transfers_sent: usize,
}

/// Global view shared by all hosts of one run.
#[derive(Default)]
pub struct Checker {
    /// Each node's state machine (by harness index): every entry it applied,
    /// rebuilt from a snapshot image after restart or install.
    pub applied: Vec<Vec<Entry>>,
    /// Snapshot images; a snapshot's `data` is an index into this table.
    pub images: Vec<Vec<Entry>>,
    /// First entry ever applied at each index, by any node.
    pub committed: Vec<Entry>,
    pub leaders: BTreeMap<Term, NodeId>,
    /// Pending reads: ctx -> number of entries committed when issued.
    pub reads: BTreeMap<u64, usize>,
    pub stats: Stats,
    /// First violation seen.
    pub error: Option<String>,
    /// Messages each host sent, by body kind.
    pub sent: BTreeMap<&'static str, u64>,
    /// Sent messages passed through the wire encoding, by body kind; only
    /// counted for hosts in a wire cluster (see `Cluster::with_pool_wire`).
    pub encoded: BTreeMap<&'static str, u64>,
    /// Messages delivered to a host (after harness faults).
    pub delivered: u64,
}

impl Checker {
    pub fn image(&self, s: &Snapshot) -> Vec<Entry> {
        let i = u64::from_be_bytes(s.data[..].try_into().expect("image id"));
        self.images[i as usize].clone()
    }
    pub fn fail(&mut self, e: String) {
        self.error.get_or_insert(e);
    }
}

#[derive(Clone, Default)]
pub struct Disk {
    pub hs: HardState,
    pub snap: Option<Snapshot>,
    /// Entries after `snap`.
    pub log: Vec<Entry>,
}

impl Disk {
    pub fn base(&self) -> Index {
        self.snap.as_ref().map_or(0, |s| s.index)
    }
    pub fn get(&self, i: Index) -> Option<&Entry> {
        let k = i.checked_sub(self.base() + 1)?;
        self.log.get(k as usize)
    }
}

/// One record of a persist batch, in the order `process` applies them.
#[derive(Clone)]
pub enum PersistRecord {
    Snapshot(Snapshot),
    HardState(HardState),
    Entry(Entry),
}

impl PersistRecord {
    /// Framed on-disk size; only relative sizes matter, since the harness
    /// draws the surviving byte prefix uniformly over the batch.
    pub fn len(&self) -> usize {
        fn membership_len(m: &Membership) -> usize {
            8 * (m.voters.len() + m.learners.len() + m.new_voters.as_ref().map_or(0, |v| v.len()))
        }
        match self {
            PersistRecord::Snapshot(s) => 24 + membership_len(&s.membership) + s.data.len(),
            PersistRecord::HardState(_) => 16,
            PersistRecord::Entry(e) => {
                24 + e.data.len() + e.conf.as_ref().map_or(0, membership_len)
            }
        }
    }

    pub fn apply(&self, disk: &mut Disk) {
        match self {
            PersistRecord::Snapshot(s) => {
                if disk.get(s.index).map(|e| e.term) == Some(s.term) {
                    let keep = (s.index - disk.base()) as usize;
                    disk.log.drain(..keep);
                } else {
                    disk.log.clear();
                }
                disk.snap = Some(s.clone());
            }
            PersistRecord::HardState(hs) => disk.hs = *hs,
            PersistRecord::Entry(e) => {
                disk.log.truncate((e.index - disk.base() - 1) as usize);
                disk.log.push(e.clone());
            }
        }
    }
}

#[derive(Debug)]
pub enum Cmd {
    Propose(u64),
    /// Snapshot the state machine at its applied index.
    Compact,
    ReadIndex(u64),
    Conf(ConfChange),
    /// Ask the leader to hand leadership to this voter.
    Transfer(NodeId),
}

/// One Raft node plus what its host persists.
pub struct Host {
    pub raft: Node,
    pub disk: Disk,
    /// Disk before the last handled input's persist batch, and that batch:
    /// a torn-write crash replays only a prefix of the batch onto it.
    pub pre_batch: Disk,
    pub last_batch: Vec<PersistRecord>,
    /// Harness index; the Raft id is `idx + 1`.
    pub idx: usize,
    pub voters: Vec<NodeId>,
    pub seed: u64,
    /// Restarts so far; varies the Raft PRNG seed per life.
    pub lives: u64,
    pub chk: Rc<RefCell<Checker>>,
    /// Pass every sent message through the wire encoding before the
    /// harness sees it, asserting the round trip is exact.
    wire: bool,
}

pub fn raft_id(idx: usize) -> NodeId {
    idx as NodeId + 1
}

impl Host {
    pub fn start(
        idx: usize,
        voters: Vec<NodeId>,
        seed: u64,
        lives: u64,
        disk: Disk,
        chk: Rc<RefCell<Checker>>,
        wire: bool,
    ) -> Self {
        let cfg = Config {
            id: raft_id(idx),
            voters: voters.clone(),
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: sim::Rng::new(seed ^ ((idx as u64) << 32) ^ (lives << 48)).next_u64(),
        };
        let raft = Node::restore(cfg, disk.hs, disk.snap.clone(), disk.log.clone());
        {
            let mut c = chk.borrow_mut();
            let sm = disk.snap.as_ref().map_or_else(Vec::new, |s| c.image(s));
            if c.applied.len() <= idx {
                c.applied.resize(idx + 1, Vec::new());
            }
            c.applied[idx] = sm;
        }
        Host {
            raft,
            pre_batch: disk.clone(),
            last_batch: Vec::new(),
            disk,
            idx,
            voters,
            seed,
            lives,
            chk,
            wire,
        }
    }

    fn on_new_leader(&self, c: &mut Checker) {
        let (id, term) = (self.raft.id(), self.raft.term());
        if let Some(&other) = c.leaders.get(&term) {
            if other != id {
                c.fail(format!(
                    "election safety: {other} and {id} lead term {term}"
                ));
            }
        }
        c.leaders.insert(term, id);
        let base = self.raft.snapshot().map_or(0, |s| s.index);
        for e in c.committed.iter().filter(|e| e.index > base) {
            if self.raft.entry(e.index) != Some(e) {
                let msg =
                    format!("leader completeness: leader {id} (term {term}) lacks committed {e:?}");
                c.fail(msg);
                return;
            }
        }
    }

    /// Follows the host contract in `fleetr_raft`'s crate docs and checks the
    /// output against the global view.
    pub fn process(&mut self, out: Output, c: &mut Checker) -> Vec<Message> {
        let id = self.raft.id();
        if out.rejected > 0 {
            c.fail(format!(
                "validation: node {id} rejected {} message(s) from correct peers",
                out.rejected
            ));
        }
        self.pre_batch = self.disk.clone();
        let mut batch = Vec::new();
        if let Some(s) = out.snapshot {
            let image = c.image(&s);
            if image.len() as Index != s.index || image[..] != c.committed[..image.len()] {
                c.fail(format!(
                    "state machine safety: node {id} got a snapshot at {} that is not a prefix of the applied entries",
                    s.index
                ));
            }
            batch.push(PersistRecord::Snapshot(s));
            batch.last().expect("just pushed").apply(&mut self.disk);
            if image.len() > c.applied[self.idx].len() {
                c.applied[self.idx] = image;
                c.stats.snapshots_installed += 1;
            }
        }
        if let Some(hs) = out.hard_state {
            batch.push(PersistRecord::HardState(hs));
            batch.last().expect("just pushed").apply(&mut self.disk);
        }
        for e in out.persist {
            batch.push(PersistRecord::Entry(e));
            batch.last().expect("just pushed").apply(&mut self.disk);
        }
        self.last_batch = batch;
        for e in out.apply {
            if e.index != c.applied[self.idx].len() as Index + 1 {
                c.fail(format!("node {id} applied {} out of order", e.index));
            }
            match c.committed.get(e.index as usize - 1) {
                Some(prev) if *prev != e => {
                    let msg = format!(
                        "state machine safety: node {id} applied {e:?}, another applied {prev:?}"
                    );
                    c.fail(msg);
                }
                Some(_) => {}
                None => {
                    c.stats.conf_changes += e.conf.is_some() as usize;
                    c.committed.push(e.clone());
                }
            }
            c.applied[self.idx].push(e);
        }
        for r in out.reads {
            let floor = c.reads.remove(&r.ctx).expect("read was issued");
            if let Some(index) = r.index {
                if (index as usize) < floor {
                    c.fail(format!(
                        "linearizability: node {id} served read {} at index {index}, but {floor} entries were committed before it was issued",
                        r.ctx
                    ));
                }
                c.stats.reads_served += 1;
            }
        }
        if out.transfer == Some(TransferOutcome::Sent) {
            c.stats.transfers_sent += 1;
        }
        out.messages
    }
}

impl sim::Node for Host {
    type Msg = Message;
    type Cmd = Cmd;

    fn handle(
        &mut self,
        _now: sim::Time,
        input: sim::Input<Message, Cmd>,
    ) -> Vec<(usize, Message)> {
        let chk = self.chk.clone();
        let mut c = chk.borrow_mut();
        let input = match input {
            sim::Input::Tick => Input::Tick,
            sim::Input::Message { msg, .. } => {
                c.delivered += 1;
                Input::Message(msg)
            }
            sim::Input::Command(Cmd::Propose(n)) => Input::Propose(n.to_be_bytes().to_vec()),
            sim::Input::Command(Cmd::Compact) => {
                let sm = c.applied[self.idx].clone();
                let index = sm.len() as Index;
                let data = (c.images.len() as u64).to_be_bytes().to_vec();
                c.images.push(sm);
                Input::Compact { index, data }
            }
            sim::Input::Command(Cmd::ReadIndex(ctx)) => {
                let floor = c.committed.len();
                c.reads.insert(ctx, floor);
                Input::ReadIndex(ctx)
            }
            sim::Input::Command(Cmd::Conf(cc)) => Input::ProposeConf(cc),
            sim::Input::Command(Cmd::Transfer(to)) => Input::TransferLeadership { to },
        };
        let was_leader = self.raft.role() == Role::Leader;
        let out = self.raft.step(input);
        let msgs = self.process(out, &mut c);
        if self.raft.role() == Role::Leader && !was_leader {
            self.on_new_leader(&mut c);
        }
        msgs.into_iter()
            .map(|m| {
                let kind = message_kind(&m);
                *c.sent.entry(kind).or_default() += 1;
                let m = if self.wire {
                    let back = Message::decode(&m.encode()).expect("decode sent message");
                    assert_eq!(back, m, "wire round trip changed a {kind} message");
                    *c.encoded.entry(kind).or_default() += 1;
                    back
                } else {
                    m
                };
                ((m.to - 1) as usize, m)
            })
            .collect()
    }

    fn recover(&self) -> Self {
        Host::start(
            self.idx,
            self.voters.clone(),
            self.seed,
            self.lives + 1,
            self.disk.clone(),
            self.chk.clone(),
            self.wire,
        )
    }

    fn last_persist_record_lens(&self) -> Vec<usize> {
        self.last_batch.iter().map(PersistRecord::len).collect()
    }

    fn recover_torn(&self, tear: sim::TornWrite) -> Self {
        // Only the whole records of the surviving prefix replay onto the
        // pre-batch disk; the partial tail record is discarded, as length
        // framing with a checksum would discard it on a real disk.
        let mut disk = self.pre_batch.clone();
        let keep = tear.keep_records.min(self.last_batch.len());
        for record in &self.last_batch[..keep] {
            record.apply(&mut disk);
        }
        Host::start(
            self.idx,
            self.voters.clone(),
            self.seed,
            self.lives + 1,
            disk,
            self.chk.clone(),
            self.wire,
        )
    }
}

/// A Raft cluster on the harness plus the run's global checks and workload.
pub struct Cluster {
    pub sim: sim::Sim<Host>,
    pub chk: Rc<RefCell<Checker>>,
    pub next_data: u64,
    pub seq: u64,
    /// Random proposals, compactions, reads and conf changes each step.
    pub workload: bool,
}

impl Cluster {
    /// `voters` initial voters plus two spare nodes that membership changes
    /// can add.
    pub fn new(voters: u64, seed: u64, faults: sim::Faults) -> Self {
        Self::with_pool(voters, voters + 2, seed, faults)
    }

    /// `voters` initial voters (`1..=voters`) in a pool of `pool` hosts; the
    /// rest start as non-members a membership change can bring in.
    pub fn with_pool(voters: u64, pool: u64, seed: u64, faults: sim::Faults) -> Self {
        Self::with_pool_wire(voters, pool, seed, faults, false)
    }

    /// Like `with_pool`, but every message a host sends first passes
    /// through the wire encoding (`Message::encode`/`decode`, asserted
    /// exact), so traffic runs over the bytes a real transport would carry.
    pub fn with_pool_wire(
        voters: u64,
        pool: u64,
        seed: u64,
        faults: sim::Faults,
        wire: bool,
    ) -> Self {
        let chk = Rc::new(RefCell::new(Checker::default()));
        let initial: Vec<NodeId> = (1..=voters).collect();
        let hosts = (0..pool as usize)
            .map(|idx| {
                Host::start(
                    idx,
                    initial.clone(),
                    seed,
                    0,
                    Disk::default(),
                    chk.clone(),
                    wire,
                )
            })
            .collect();
        Cluster {
            sim: sim::Sim::new(hosts, seed, faults),
            chk,
            next_data: 0,
            seq: 0,
            workload: true,
        }
    }

    pub fn check(&self) -> Result<(), String> {
        match &self.chk.borrow().error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    pub fn stats(&self) -> Stats {
        self.chk.borrow().stats
    }

    /// Messages sent with body kind `kind` so far (see `message_kind`).
    pub fn sent(&self, kind: &str) -> u64 {
        self.chk.borrow().sent.get(kind).copied().unwrap_or(0)
    }

    /// Sent messages of body kind `kind` that passed through the wire
    /// encoding; equals `sent(kind)` in a wire cluster.
    pub fn encoded(&self, kind: &str) -> u64 {
        self.chk.borrow().encoded.get(kind).copied().unwrap_or(0)
    }

    /// Messages delivered to a host so far, after harness faults.
    pub fn delivered(&self) -> u64 {
        self.chk.borrow().delivered
    }

    pub fn committed(&self) -> Vec<Entry> {
        self.chk.borrow().committed.clone()
    }

    /// The live Raft node with id `id`, or `None` while it is down.
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        let idx = (id - 1) as usize;
        self.sim.is_up(idx).then(|| &self.sim.node(idx).raft)
    }

    pub fn live(&self) -> impl Iterator<Item = &Node> {
        (1..=self.sim.nodes().len() as NodeId).filter_map(|id| self.node(id))
    }

    /// The live leader with the highest term.
    pub fn leader(&self) -> Option<NodeId> {
        self.live()
            .filter(|n| n.role() == Role::Leader)
            .max_by_key(|n| n.term())
            .map(|n| n.id())
    }

    /// Cut `id` off from every other node, or heal.
    pub fn isolate(&mut self, id: NodeId, isolated: bool) {
        match isolated {
            true => self.sim.partition(&[(id - 1) as usize]),
            false => self.sim.heal(),
        }
    }

    pub fn command(&mut self, id: NodeId, cmd: Cmd) -> Result<(), String> {
        self.sim.command((id - 1) as usize, cmd);
        self.check()
    }

    /// Propose a unique payload at `id`.
    pub fn propose(&mut self, id: NodeId) -> Result<(), String> {
        self.next_data += 1;
        self.command(id, Cmd::Propose(self.next_data))
    }

    pub fn read(&mut self, id: NodeId) -> Result<(), String> {
        self.seq += 1;
        self.command(id, Cmd::ReadIndex(self.seq))
    }

    /// One harness step plus the global checks, with no random workload:
    /// scripted tests drive commands by hand between ticks.
    pub fn tick(&mut self) -> Result<(), String> {
        self.sim_step()?;
        self.check_log_matching()
    }

    /// The harness step alone (faults and delivery, then the checker), so
    /// a caller can run its own workload before the log matching check.
    pub fn sim_step(&mut self) -> Result<(), String> {
        self.sim.step();
        self.check()
    }

    pub fn check_log_matching(&self) -> Result<(), String> {
        let disks: Vec<&Disk> = self.sim.nodes().iter().map(|h| &h.disk).collect();
        for (i, da) in disks.iter().enumerate() {
            for (j, db) in disks.iter().enumerate().skip(i + 1) {
                let lo = da.base().max(db.base()) + 1;
                let hi = (da.base() + da.log.len() as Index).min(db.base() + db.log.len() as Index);
                let Some(k) = (lo..=hi)
                    .rev()
                    .find(|&k| da.get(k).map(|e| e.term) == db.get(k).map(|e| e.term))
                else {
                    continue;
                };
                if (lo..=k).any(|x| da.get(x) != db.get(x)) {
                    return Err(format!(
                        "log matching: nodes {} and {} agree on index {k} but differ before it",
                        raft_id(i),
                        raft_id(j)
                    ));
                }
            }
        }
        Ok(())
    }

    /// Entries `id` has applied, per the checker.
    pub fn applied(&self, id: NodeId) -> Vec<Entry> {
        self.chk.borrow().applied[(id - 1) as usize].clone()
    }

    /// Membership of the latest committed conf entry, if any.
    pub fn committed_membership(&self) -> Option<Membership> {
        self.chk
            .borrow()
            .committed
            .iter()
            .rev()
            .find_map(|e| e.conf.clone())
    }

    /// True once a conf entry satisfying `pred` has committed at an index
    /// past `after` (a committed length captured before the change was
    /// proposed, so an identical earlier change cannot satisfy this) and
    /// at least one later entry has committed after it, so the
    /// configuration is not merely the last thing the old quorum managed
    /// to commit.
    pub fn committed_conf_then_more(
        &self,
        after: usize,
        pred: impl Fn(&Membership) -> bool,
    ) -> bool {
        let c = self.chk.borrow();
        c.committed
            .iter()
            .enumerate()
            .skip(after)
            .rposition(|(_, e)| e.conf.as_ref().is_some_and(&pred))
            .is_some_and(|i| after + i + 1 < c.committed.len())
    }

    /// Step until `done`, re-running `act` (propose data, retry a conf
    /// change at whoever currently leads) every 25 steps. A conf proposal
    /// can be refused (uncommitted change pending, leader has not committed
    /// in its term, leader deposed) or lost with its leader, so scripted
    /// scenarios retry instead of assuming one proposal lands.
    pub fn drive_until(
        &mut self,
        max_steps: u64,
        what: &str,
        mut act: impl FnMut(&mut Self) -> Result<(), String>,
        done: impl Fn(&Self) -> bool,
    ) -> Result<(), String> {
        for step in 0..max_steps {
            if done(self) {
                return Ok(());
            }
            if step % 25 == 0 {
                act(self)?;
            }
            self.tick()?;
        }
        match done(self) {
            true => Ok(()),
            false => Err(format!(
                "liveness: {what} not reached in {max_steps} steps \
                 (committed={}, applied={:?}, leader={:?}, membership={:?})",
                self.committed().len(),
                (1..=self.sim.nodes().len() as NodeId)
                    .map(|id| self.applied(id).len())
                    .collect::<Vec<_>>(),
                self.leader(),
                self.committed_membership(),
            )),
        }
    }

    /// Propose `cc` at the current leader, if there is one.
    pub fn propose_conf(&mut self, cc: ConfChange) -> Result<(), String> {
        match self.leader() {
            Some(l) => self.command(l, Cmd::Conf(cc)),
            None => Ok(()),
        }
    }

    /// Propose one data entry at the current leader, if there is one.
    pub fn propose_at_leader(&mut self) -> Result<(), String> {
        match self.leader() {
            Some(l) => self.propose(l),
            None => Ok(()),
        }
    }
}
