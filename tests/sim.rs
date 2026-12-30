//! Raft safety properties over many seeded fault-injection runs on the shared
//! `fleetr-sim` harness.
//!
//! The harness supplies the virtual clock, the seeded PRNG and the faulty
//! network (drop, duplicate, delay/reorder, partition, crash/restart). This
//! file adds a Raft host per node ([`Host`]: persisted disk, state machine)
//! and a shared [`Checker`] that every host reports to while it handles an
//! input, so violations are detected in the exact order they happen:
//! - election safety: at most one leader per term;
//! - log matching: if two logs hold an entry with the same index and term, the
//!   logs are identical up to that index (checked after every step);
//! - leader completeness: a new leader's log holds every entry applied so far
//!   (entries it compacted are covered by state machine safety);
//! - state machine safety: no two nodes (or two lives of one node) apply
//!   different entries at the same index, and every installed snapshot is a
//!   prefix of what was applied;
//! - linearizable reads: a read index covers every entry applied anywhere
//!   before the read was issued.
//!
//! Durability of committed entries across crashes follows from state machine
//! safety plus [`Cluster::converge`], which heals all faults and requires every
//! member to apply every entry that was ever applied anywhere.
//!
//! The workload mixes proposals, log compaction, leadership transfers,
//! ReadIndex reads (also at stale leaders) and single-server membership changes over a pool of two more
//! nodes than the initial voters. A separate seeded scenario
//! (`joint_churn_holds_across_seeds`) drives joint-consensus changes:
//! replacing all three voters with three different hosts mid-partition and
//! shrinking/growing by more than one voter at a time.
//!
//! Crashes include torn writes: half of them land mid-persist, so only a
//! prefix of the last [`Output`]'s persist batch (snapshot, hard state,
//! entries, in host-contract order) reaches the disk and the partial tail
//! record is discarded on recovery. Earlier batches are durable. This is
//! the harness's `torn` fault; [`Host`] opts in by remembering its last
//! batch and the disk as it was before it.

use fleetr_raft::{
    ConfChange, Config, Entry, HardState, Index, Input, Membership, Message, Node, NodeId, Output,
    Role, Snapshot, Term, TransferOutcome,
};
use fleetr_sim as sim;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// Workload rates in permille per step (`COMPACT` per live node per step).
const PROPOSE: u32 = 300;
const COMPACT: u32 = 10;
const READ: u32 = 100;
const CONF: u32 = 10;
const TRANSFER: u32 = 10;

/// What a run exercised, to guard against vacuous passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stats {
    committed: usize,
    snapshots_installed: usize,
    reads_served: usize,
    conf_changes: usize,
    torn_crashes: usize,
    transfers_sent: usize,
}

/// Global view shared by all hosts of one run.
#[derive(Default)]
struct Checker {
    /// Each node's state machine (by harness index): every entry it applied,
    /// rebuilt from a snapshot image after restart or install.
    applied: Vec<Vec<Entry>>,
    /// Snapshot images; a snapshot's `data` is an index into this table.
    images: Vec<Vec<Entry>>,
    /// First entry ever applied at each index, by any node.
    committed: Vec<Entry>,
    leaders: BTreeMap<Term, NodeId>,
    /// Pending reads: ctx -> number of entries committed when issued.
    reads: BTreeMap<u64, usize>,
    stats: Stats,
    /// First violation seen.
    error: Option<String>,
}

impl Checker {
    fn image(&self, s: &Snapshot) -> Vec<Entry> {
        let i = u64::from_be_bytes(s.data[..].try_into().expect("image id"));
        self.images[i as usize].clone()
    }
    fn fail(&mut self, e: String) {
        self.error.get_or_insert(e);
    }
}

#[derive(Clone, Default)]
struct Disk {
    hs: HardState,
    snap: Option<Snapshot>,
    /// Entries after `snap`.
    log: Vec<Entry>,
}

impl Disk {
    fn base(&self) -> Index {
        self.snap.as_ref().map_or(0, |s| s.index)
    }
    fn get(&self, i: Index) -> Option<&Entry> {
        let k = i.checked_sub(self.base() + 1)?;
        self.log.get(k as usize)
    }
}

/// One record of a persist batch, in the order `process` applies them.
#[derive(Clone)]
enum PersistRecord {
    Snapshot(Snapshot),
    HardState(HardState),
    Entry(Entry),
}

impl PersistRecord {
    /// Framed on-disk size; only relative sizes matter, since the harness
    /// draws the surviving byte prefix uniformly over the batch.
    fn len(&self) -> usize {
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

    fn apply(&self, disk: &mut Disk) {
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
enum Cmd {
    Propose(u64),
    /// Snapshot the state machine at its applied index.
    Compact,
    ReadIndex(u64),
    Conf(ConfChange),
    /// Ask the leader to hand leadership to this voter.
    Transfer(NodeId),
}

/// One Raft node plus what its host persists.
struct Host {
    raft: Node,
    disk: Disk,
    /// Disk before the last handled input's persist batch, and that batch:
    /// a torn-write crash replays only a prefix of the batch onto it.
    pre_batch: Disk,
    last_batch: Vec<PersistRecord>,
    /// Harness index; the Raft id is `idx + 1`.
    idx: usize,
    voters: Vec<NodeId>,
    seed: u64,
    /// Restarts so far; varies the Raft PRNG seed per life.
    lives: u64,
    chk: Rc<RefCell<Checker>>,
}

fn raft_id(idx: usize) -> NodeId {
    idx as NodeId + 1
}

impl Host {
    fn start(
        idx: usize,
        voters: Vec<NodeId>,
        seed: u64,
        lives: u64,
        disk: Disk,
        chk: Rc<RefCell<Checker>>,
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
    fn process(&mut self, out: Output, c: &mut Checker) -> Vec<Message> {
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
            sim::Input::Message { msg, .. } => Input::Message(msg),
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
        msgs.into_iter().map(|m| ((m.to - 1) as usize, m)).collect()
    }

    fn recover(&self) -> Self {
        Host::start(
            self.idx,
            self.voters.clone(),
            self.seed,
            self.lives + 1,
            self.disk.clone(),
            self.chk.clone(),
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
        )
    }
}

/// A Raft cluster on the harness plus the run's global checks and workload.
struct Cluster {
    sim: sim::Sim<Host>,
    chk: Rc<RefCell<Checker>>,
    next_data: u64,
    seq: u64,
    /// Random proposals, compactions, reads and conf changes each step.
    workload: bool,
}

impl Cluster {
    /// `voters` initial voters plus two spare nodes that membership changes
    /// can add.
    fn new(voters: u64, seed: u64, faults: sim::Faults) -> Self {
        Self::with_pool(voters, voters + 2, seed, faults)
    }

    /// `voters` initial voters (`1..=voters`) in a pool of `pool` hosts; the
    /// rest start as non-members a membership change can bring in.
    fn with_pool(voters: u64, pool: u64, seed: u64, faults: sim::Faults) -> Self {
        let chk = Rc::new(RefCell::new(Checker::default()));
        let initial: Vec<NodeId> = (1..=voters).collect();
        let hosts = (0..pool as usize)
            .map(|idx| Host::start(idx, initial.clone(), seed, 0, Disk::default(), chk.clone()))
            .collect();
        Cluster {
            sim: sim::Sim::new(hosts, seed, faults),
            chk,
            next_data: 0,
            seq: 0,
            workload: true,
        }
    }

    /// No faults and no random workload: tests drive it by hand.
    fn quiet(voters: u64, seed: u64) -> Self {
        let mut c = Cluster::new(voters, seed, sim::Faults::NONE);
        c.workload = false;
        c
    }

    /// Fault rates for a cluster of `voters` initial voters: the harness'
    /// chaos, with crashes capped at a minority of the node pool and restarts
    /// frequent enough that a down node returns within about 20 steps.
    fn chaos(voters: u64) -> sim::Faults {
        sim::Faults {
            restart: 250,
            // Half of crashes land mid-persist (see the module docs).
            torn: 500,
            max_down: (voters as usize + 2) / 2,
            ..sim::Faults::CHAOS
        }
    }

    fn check(&self) -> Result<(), String> {
        match &self.chk.borrow().error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    fn stats(&self) -> Stats {
        self.chk.borrow().stats
    }

    fn committed(&self) -> Vec<Entry> {
        self.chk.borrow().committed.clone()
    }

    /// The live Raft node with id `id`, or `None` while it is down.
    fn node(&self, id: NodeId) -> Option<&Node> {
        let idx = (id - 1) as usize;
        self.sim.is_up(idx).then(|| &self.sim.node(idx).raft)
    }

    fn live(&self) -> impl Iterator<Item = &Node> {
        (1..=self.sim.nodes().len() as NodeId).filter_map(|id| self.node(id))
    }

    /// The live leader with the highest term.
    fn leader(&self) -> Option<NodeId> {
        self.live()
            .filter(|n| n.role() == Role::Leader)
            .max_by_key(|n| n.term())
            .map(|n| n.id())
    }

    /// Cut `id` off from every other node, or heal.
    fn isolate(&mut self, id: NodeId, isolated: bool) {
        match isolated {
            true => self.sim.partition(&[(id - 1) as usize]),
            false => self.sim.heal(),
        }
    }

    fn command(&mut self, id: NodeId, cmd: Cmd) -> Result<(), String> {
        self.sim.command((id - 1) as usize, cmd);
        self.check()
    }

    /// Propose a unique payload at `id`.
    fn propose(&mut self, id: NodeId) -> Result<(), String> {
        self.next_data += 1;
        self.command(id, Cmd::Propose(self.next_data))
    }

    fn read(&mut self, id: NodeId) -> Result<(), String> {
        self.seq += 1;
        self.command(id, Cmd::ReadIndex(self.seq))
    }

    /// One tick: harness faults and delivery, then the random workload, then
    /// the log matching check.
    fn step(&mut self) -> Result<(), String> {
        self.sim.step();
        self.check()?;
        if self.workload {
            self.workload()?;
        }
        self.check_log_matching()
    }

    fn workload(&mut self) -> Result<(), String> {
        if self.sim.rng().chance(PROPOSE) {
            if let Some(l) = self.leader() {
                self.propose(l)?;
            }
        }
        for id in 1..=self.sim.nodes().len() as NodeId {
            if self.node(id).is_some() && self.sim.rng().chance(COMPACT) {
                self.command(id, Cmd::Compact)?;
            }
        }
        if self.sim.rng().chance(READ) {
            // Any node that believes it leads, including a deposed one.
            let leaders: Vec<NodeId> = self
                .live()
                .filter(|n| n.role() == Role::Leader)
                .map(|n| n.id())
                .collect();
            if !leaders.is_empty() {
                let l = leaders[self.sim.rng().below(leaders.len() as u64) as usize];
                self.read(l)?;
            }
        }
        if self.sim.rng().chance(CONF) {
            if let Some(l) = self.leader() {
                let cc = self.random_conf_change(l);
                self.command(l, Cmd::Conf(cc))?;
            }
        }
        if self.sim.rng().chance(TRANSFER) {
            if let Some(l) = self.leader() {
                // Hand leadership to a random other voter; the core
                // refuses if it is not one, and waits for it to catch up
                // if it is behind.
                let voters: Vec<NodeId> = self
                    .node(l)
                    .expect("live")
                    .membership()
                    .voters
                    .iter()
                    .copied()
                    .filter(|&id| id != l)
                    .collect();
                if !voters.is_empty() {
                    let to = voters[self.sim.rng().below(voters.len() as u64) as usize];
                    self.command(l, Cmd::Transfer(to))?;
                }
            }
        }
        Ok(())
    }

    /// Pick a change for a random node; keeps at least 3 voters.
    fn random_conf_change(&mut self, leader: NodeId) -> ConfChange {
        let n = self.sim.nodes().len() as u64;
        let id = self.sim.rng().below(n) + 1;
        let m = self.node(leader).expect("live").membership().clone();
        if m.learners.contains(&id) {
            match self.sim.rng().chance(700) {
                true => ConfChange::Promote(id),
                false => ConfChange::Remove(id),
            }
        } else if m.voters.contains(&id) && m.voters.len() > 3 {
            ConfChange::Remove(id)
        } else {
            ConfChange::AddLearner(id)
        }
    }

    fn check_log_matching(&self) -> Result<(), String> {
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
    fn applied(&self, id: NodeId) -> Vec<Entry> {
        self.chk.borrow().applied[(id - 1) as usize].clone()
    }

    /// Membership of the latest committed conf entry, if any.
    fn committed_membership(&self) -> Option<Membership> {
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
    fn committed_conf_then_more(&self, after: usize, pred: impl Fn(&Membership) -> bool) -> bool {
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
    fn drive_until(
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
            self.step()?;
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
    fn propose_conf(&mut self, cc: ConfChange) -> Result<(), String> {
        match self.leader() {
            Some(l) => self.command(l, Cmd::Conf(cc)),
            None => Ok(()),
        }
    }

    /// Propose one data entry at the current leader, if there is one.
    fn propose_at_leader(&mut self) -> Result<(), String> {
        match self.leader() {
            Some(l) => self.propose(l),
            None => Ok(()),
        }
    }

    /// Heal every fault, then require the cluster to commit one more entry and
    /// every current member to apply exactly the entries ever applied anywhere.
    fn converge(&mut self, max_steps: u64) -> Result<(), String> {
        self.sim.faults = sim::Faults {
            max_delay: self.sim.faults.max_delay,
            ..sim::Faults::NONE
        };
        self.workload = false;
        self.sim.heal();
        for idx in 0..self.sim.nodes().len() {
            self.sim.restart(idx);
        }
        // Markers are payloads proposed after healing; a leader may lose one,
        // so re-propose periodically until one commits.
        let first_marker = self.next_data + 1;
        let is_marker = |e: &Entry| {
            e.data.len() == 8 && u64::from_be_bytes(e.data[..].try_into().unwrap()) >= first_marker
        };
        for step in 0..max_steps {
            self.step()?;
            if step % 50 == 0 {
                if let Some(l) = self.leader() {
                    self.propose(l)?;
                }
            }
            let Some(l) = self.leader() else { continue };
            let m = self.node(l).expect("live").membership().clone();
            let c = self.chk.borrow();
            let done = c.committed.iter().any(is_marker)
                && (1..=self.sim.nodes().len() as NodeId)
                    .filter(|&id| m.contains(id))
                    .all(|id| c.applied[(id - 1) as usize] == c.committed);
            if done {
                return Ok(());
            }
        }
        Err(format!(
            "liveness: no convergence within {max_steps} steps after healing"
        ))
    }
}

/// Run one randomized scenario: 3 or 5 initial voters (plus 2 spare nodes),
/// `steps` ticks of chaos and workload, then convergence.
fn run_seed(seed: u64, steps: u64) -> Result<Stats, String> {
    let voters = if seed.is_multiple_of(2) { 3 } else { 5 };
    let mut c = Cluster::new(voters, seed, Cluster::chaos(voters));
    for _ in 0..steps {
        c.step()?;
    }
    c.converge(2000)?;
    let mut stats = c.stats();
    stats.committed = c.chk.borrow().committed.len();
    stats.torn_crashes = c.sim.stats().torn_crashes as usize;
    Ok(stats)
}

fn run_seeds(seeds: std::ops::Range<u64>, steps: u64) {
    let mut t = Stats::default();
    for seed in seeds.clone() {
        match run_seed(seed, steps) {
            Ok(s) => {
                t.committed += s.committed;
                t.snapshots_installed += s.snapshots_installed;
                t.reads_served += s.reads_served;
                t.conf_changes += s.conf_changes;
                t.torn_crashes += s.torn_crashes;
                t.transfers_sent += s.transfers_sent;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    // Guard against a vacuous pass where faults prevent any progress or a
    // feature is never exercised.
    let n = (seeds.end - seeds.start) as usize;
    assert!(t.committed > n * 10, "too little progress: {t:?}");
    assert!(
        t.snapshots_installed > n,
        "too few snapshot installs: {t:?}"
    );
    assert!(t.reads_served > n * 10, "too few reads: {t:?}");
    assert!(t.conf_changes > n, "too few membership changes: {t:?}");
    assert!(t.torn_crashes > 0, "no torn-write crash happened: {t:?}");
    assert!(t.transfers_sent > 0, "no leadership transfer sent: {t:?}");
}

/// One joint-consensus churn scenario on a pool of 6 hosts, under message
/// drop/duplicate/reorder and crash/restart (partitions are scripted, so
/// the harness' random partition/heal is off):
///
/// 1. Replace voters {1,2,3} with {4,5,6}: enter the joint configuration
///    while {5,6} are partitioned away, so only a minority of the new set
///    is reachable and the joint entry must not commit; heal and require
///    it to commit with data after it.
/// 2. Finalize mid-partition, with one old and one new voter cut off but a
///    majority of both sets reachable: the finalize must commit there and
///    the cut-off pair must lag the committed log.
/// 3. Shrink {4,5,6} to {4} and grow back to {4,5,6}, each by more than
///    one voter in a single joint change.
///
/// Election safety and committed-entry durability are asserted by the
/// checker throughout; this also asserts the committed prefix never
/// changes across a change and that every phase's membership is the one
/// that committed.
fn run_churn_seed(seed: u64) -> Result<Stats, String> {
    let faults = sim::Faults {
        restart: 250,
        torn: 500,
        max_down: 1,
        partition: 0,
        heal: 0,
        ..sim::Faults::CHAOS
    };
    let mut c = Cluster::with_pool(3, 6, seed, faults);
    c.workload = false;
    let voters = |ids: &[NodeId]| ids.iter().copied().collect::<BTreeSet<_>>();
    // Enter `new` jointly, then finalize, requiring each step to commit
    // with a data entry after it.
    fn joint_replace(c: &mut Cluster, new: BTreeSet<NodeId>) -> Result<(), String> {
        let base = c.committed().len();
        let joint = new.clone();
        c.drive_until(
            3000,
            "joint entry committed",
            |c| {
                c.propose_conf(ConfChange::EnterJoint(new.clone()))?;
                c.propose_at_leader()
            },
            |c| {
                c.committed_conf_then_more(base, |m| {
                    m.is_joint() && m.new_voters.as_ref() == Some(&joint)
                })
            },
        )?;
        let base = c.committed().len();
        let done = new.clone();
        c.drive_until(
            3000,
            "finalize committed",
            |c| {
                c.propose_conf(ConfChange::FinalizeJoint)?;
                c.propose_at_leader()
            },
            |c| c.committed_conf_then_more(base, |m| !m.is_joint() && m.voters == done),
        )
    }

    // Commit some data under the initial voters first.
    c.drive_until(
        1000,
        "initial entries committed",
        |c| c.propose_at_leader(),
        |c| c.committed().len() >= 6,
    )?;
    let before = c.committed();

    // Phase 1: enter joint {1,2,3}+{4,5,6} with {5,6} partitioned away.
    // A majority of the old set and node 4 can hold the joint entry, but
    // that is a minority of the new set, so nothing may commit past it.
    c.sim.partition(&[4, 5]); // harness indices of nodes 5 and 6
    for step in 0..200 {
        if step % 25 == 0 {
            c.propose_conf(ConfChange::EnterJoint(voters(&[4, 5, 6])))?;
            c.propose_at_leader()?;
        }
        c.step()?;
    }
    if !c.live().any(|n| n.membership().is_joint()) {
        return Err("vacuous: joint entry never reached a live node's log".into());
    }
    if c.committed_membership().is_some_and(|m| m.is_joint()) {
        return Err("joint entry committed without a majority of the new set".into());
    }
    // Entries may still commit in the joint entry's place: it has not
    // committed, so a leader whose log lacks it may overwrite it and
    // commit data instead. What must not happen is the joint entry
    // itself committing (checked above) or the committed prefix
    // changing.
    if !c.committed().starts_with(&before) {
        return Err("committed prefix lost while joint entry uncommittable".into());
    }
    c.sim.heal();
    c.drive_until(
        3000,
        "joint entry committed after heal",
        |c| {
            c.propose_conf(ConfChange::EnterJoint(voters(&[4, 5, 6])))?;
            c.propose_at_leader()
        },
        |c| {
            c.committed_conf_then_more(before.len(), |m| {
                m.is_joint() && m.new_voters.as_ref() == Some(&voters(&[4, 5, 6]))
            })
        },
    )?;
    if !c.committed().starts_with(&before) {
        return Err("committed prefix lost across joint entry".into());
    }

    // Phase 2: finalize with one old and one new voter (neither the
    // leader) partitioned away; a majority of both sets stays reachable.
    let leader = c.leader().ok_or("no leader while joint")?;
    let cut_old = [1, 2, 3].into_iter().find(|&id| id != leader).unwrap();
    let cut_new = [4, 5, 6].into_iter().find(|&id| id != leader).unwrap();
    let base = c.committed().len();
    c.sim
        .partition(&[(cut_old - 1) as usize, (cut_new - 1) as usize]);
    c.drive_until(
        3000,
        "finalize committed mid-partition",
        |c| {
            c.propose_conf(ConfChange::FinalizeJoint)?;
            c.propose_at_leader()
        },
        |c| c.committed_conf_then_more(base, |m| !m.is_joint() && m.voters == voters(&[4, 5, 6])),
    )?;
    for cut in [cut_old, cut_new] {
        if c.applied(cut).len() >= c.committed().len() {
            return Err(format!(
                "vacuous: partitioned node {cut} applied the whole committed log"
            ));
        }
    }
    c.sim.heal();
    if !c.committed().starts_with(&before) {
        return Err("committed prefix lost across finalize".into());
    }

    // Phase 3: shrink by two voters, then grow by two, in single joint
    // changes each.
    joint_replace(&mut c, voters(&[4]))?;
    joint_replace(&mut c, voters(&[4, 5, 6]))?;

    // Every current member applies exactly what was ever committed.
    c.drive_until(
        3000,
        "all members caught up",
        |c| c.propose_at_leader(),
        |c| [4, 5, 6].iter().all(|&id| c.applied(id) == c.committed()),
    )?;
    if !c.committed().starts_with(&before) {
        return Err("committed prefix lost across shrink/grow".into());
    }
    let m = c.committed_membership().ok_or("no committed membership")?;
    if m.is_joint() || m.voters != voters(&[4, 5, 6]) {
        return Err(format!("final membership is {m:?}, want voters {{4,5,6}}"));
    }
    let mut stats = c.stats();
    stats.committed = c.committed().len();
    // Three joint replaces (enter + finalize each) must have committed.
    if stats.conf_changes < 6 {
        return Err(format!("too few committed conf changes: {stats:?}"));
    }
    Ok(stats)
}

#[test]
fn joint_churn_holds_across_seeds() {
    const SEEDS: u64 = 300;
    let mut t = Stats::default();
    for seed in 0..SEEDS {
        match run_churn_seed(seed) {
            Ok(s) => {
                t.committed += s.committed;
                t.conf_changes += s.conf_changes;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    assert!(
        t.committed > SEEDS as usize * 10,
        "too little progress: {t:?}"
    );
    assert!(
        t.conf_changes >= SEEDS as usize * 6,
        "churn not exercised: {t:?}"
    );
}

#[test]
fn safety_holds_across_1000_seeds() {
    run_seeds(0..1000, 1000);
}

/// Longer and wider sweep; run with `cargo test --release -- --include-ignored`.
#[test]
#[ignore]
fn safety_holds_across_3000_long_seeds() {
    run_seeds(1000..4000, 3000);
}

#[test]
fn chaos_exercises_every_harness_fault() {
    let mut c = Cluster::new(3, 11, Cluster::chaos(3));
    for _ in 0..3000 {
        c.step().unwrap();
    }
    let st = c.sim.stats();
    assert!(
        st.dropped > 0
            && st.duplicated > 0
            && st.reordered > 0
            && st.partitions > 0
            && st.crashes > 0
            && st.torn_crashes > 0
            && st.restarts > 0,
        "{st:?}"
    );
}

#[test]
fn same_seed_same_history() {
    let run = |seed| {
        let mut c = Cluster::new(5, seed, Cluster::chaos(5));
        for _ in 0..500 {
            c.step().unwrap();
        }
        (c.committed(), c.sim.trace().to_vec())
    };
    assert_eq!(run(42), run(42));
    assert_ne!(run(42).0, run(43).0);
}

#[test]
fn checker_catches_divergent_apply_and_stale_read() {
    // The checks must be able to fail on a wrong Raft output.
    let chk = Rc::new(RefCell::new(Checker::default()));
    let entry = |data: &[u8]| Entry {
        term: 1,
        index: 1,
        data: data.to_vec(),
        conf: None,
    };
    chk.borrow_mut().committed = vec![entry(b"a")];
    chk.borrow_mut().reads.insert(9, 1);
    let mut h = Host::start(0, vec![1, 2, 3], 0, 0, Disk::default(), chk.clone());
    let out = Output {
        apply: vec![entry(b"forged")],
        ..Output::default()
    };
    h.process(out, &mut chk.borrow_mut());
    let err = chk.borrow_mut().error.take().unwrap_or_default();
    assert!(err.starts_with("state machine safety"), "{err}");

    let out = Output {
        reads: vec![fleetr_raft::ReadState {
            ctx: 9,
            index: Some(0),
        }],
        ..Output::default()
    };
    h.process(out, &mut chk.borrow_mut());
    let err = chk.borrow_mut().error.take().unwrap_or_default();
    assert!(err.starts_with("linearizability"), "{err}");
}

#[test]
fn fault_free_cluster_elects_once_and_replicates() {
    let mut c = Cluster::quiet(3, 7);
    for _ in 0..100 {
        c.step().unwrap();
    }
    let leader = c.leader().expect("leader elected");
    let term = c.node(leader).unwrap().term();
    assert_eq!(term, 1, "no faults: first election wins");
    for _ in 0..10 {
        c.propose(leader).unwrap();
    }
    for _ in 0..20 {
        c.step().unwrap();
    }
    // Leader no-op plus 10 proposals, identical on every node.
    assert_eq!(c.committed().len(), 11);
    for id in 1..=3 {
        assert_eq!(c.node(id).unwrap().log(), c.committed());
    }
}

#[test]
fn deposed_leader_steps_down_and_serves_no_stale_read() {
    // Isolate the leader at different points of its check-quorum period.
    let mut stale_reads = 0;
    for warmup in 100..120 {
        let mut c = Cluster::quiet(3, 1);
        for _ in 0..warmup {
            c.step().unwrap();
        }
        let old = c.leader().expect("leader");
        c.read(old).unwrap();
        c.step().unwrap();
        c.step().unwrap();
        assert_eq!(c.stats().reads_served, 1, "healthy leader serves reads");

        c.isolate(old, true);
        let mut stepped_down = None;
        for t in 0..100 {
            c.step().unwrap();
            if let Some(new) = c.leader().filter(|&l| l != old) {
                c.propose(new).unwrap();
                // The old leader has not noticed yet: a read served there would
                // be stale, and the checker fails if one is served below the
                // commit index at issue time.
                if c.node(old).unwrap().role() == Role::Leader {
                    c.read(old).unwrap();
                    stale_reads += 1;
                }
            }
            if stepped_down.is_none() && c.node(old).unwrap().role() != Role::Leader {
                stepped_down = Some(t);
            }
        }
        assert_eq!(c.stats().reads_served, 1, "no read served while isolated");
        let t = stepped_down.expect("check-quorum stepped the old leader down");
        assert!(
            t < 20,
            "stepped down after {t} ticks; check-quorum period is 10"
        );
    }
    assert!(stale_reads > 0, "scenario never produced two leaders");
}

#[test]
fn torn_recovery_replays_only_the_surviving_prefix() {
    use sim::Node as _;
    let chk = Rc::new(RefCell::new(Checker::default()));
    chk.borrow_mut().images.push(Vec::new());
    let mut h = Host::start(0, vec![1, 2, 3], 0, 0, Disk::default(), chk.clone());
    let entry = |index| Entry {
        term: 1,
        index,
        data: vec![index as u8],
        conf: None,
    };
    let out = Output {
        snapshot: Some(Snapshot {
            index: 0,
            term: 0,
            membership: Membership::default(),
            data: 0u64.to_be_bytes().to_vec(),
        }),
        hard_state: Some(HardState {
            term: 1,
            voted_for: Some(2),
        }),
        persist: vec![entry(1), entry(2)],
        ..Output::default()
    };
    h.process(out, &mut chk.borrow_mut());
    // Snapshot, hard state, then entries: host-contract order.
    assert_eq!(h.last_persist_record_lens().len(), 4);
    assert!(h.last_persist_record_lens().iter().all(|&len| len > 0));

    // Nothing survived: the pre-batch disk comes back untouched.
    let torn = h.recover_torn(sim::TornWrite {
        keep_records: 0,
        partial_bytes: 3,
    });
    assert!(torn.disk.snap.is_none());
    assert_eq!(torn.disk.hs, HardState::default());
    assert!(torn.disk.log.is_empty());

    // Snapshot and hard state survived; the first entry is the partial
    // tail and is discarded, so no entry is on disk.
    let torn = h.recover_torn(sim::TornWrite {
        keep_records: 2,
        partial_bytes: 3,
    });
    assert_eq!(torn.disk.snap.as_ref().map(|s| s.index), Some(0));
    assert_eq!(torn.disk.hs.voted_for, Some(2));
    assert!(torn.disk.log.is_empty());

    // One entry survived whole; the second is discarded.
    let torn = h.recover_torn(sim::TornWrite {
        keep_records: 3,
        partial_bytes: 3,
    });
    assert_eq!(torn.disk.log, vec![entry(1)]);

    // The whole batch survived: same disk as a clean crash.
    let torn = h.recover_torn(sim::TornWrite {
        keep_records: 4,
        partial_bytes: 0,
    });
    assert_eq!(torn.disk.log, vec![entry(1), entry(2)]);
    assert_eq!(torn.disk.hs, h.disk.hs);
}
