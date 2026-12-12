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
//! The workload mixes proposals, log compaction, ReadIndex reads (also at
//! stale leaders) and single-server membership changes over a pool of two more
//! nodes than the initial voters.
//!
//! shortcut: the harness crashes a node only between handled inputs, so an
//! [`Output`] is persisted atomically; torn writes are not modeled. Revisit
//! with on-disk persistence.

use fleetr_raft::{
    ConfChange, Config, Entry, HardState, Index, Input, Message, Node, NodeId, Output, Role,
    Snapshot, Term,
};
use fleetr_sim as sim;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// Workload rates in permille per step (`COMPACT` per live node per step).
const PROPOSE: u32 = 300;
const COMPACT: u32 = 10;
const READ: u32 = 100;
const CONF: u32 = 10;

/// What a run exercised, to guard against vacuous passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stats {
    committed: usize,
    snapshots_installed: usize,
    reads_served: usize,
    conf_changes: usize,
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

#[derive(Debug)]
enum Cmd {
    Propose(u64),
    /// Snapshot the state machine at its applied index.
    Compact,
    ReadIndex(u64),
    Conf(ConfChange),
}

/// One Raft node plus what its host persists.
struct Host {
    raft: Node,
    disk: Disk,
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
        if let Some(s) = out.snapshot {
            let image = c.image(&s);
            if image.len() as Index != s.index || image[..] != c.committed[..image.len()] {
                c.fail(format!(
                    "state machine safety: node {id} got a snapshot at {} that is not a prefix of the applied entries",
                    s.index
                ));
            }
            let disk = &mut self.disk;
            if disk.get(s.index).map(|e| e.term) == Some(s.term) {
                let keep = (s.index - disk.base()) as usize;
                disk.log.drain(..keep);
            } else {
                disk.log.clear();
            }
            disk.snap = Some(s);
            if image.len() > c.applied[self.idx].len() {
                c.applied[self.idx] = image;
                c.stats.snapshots_installed += 1;
            }
        }
        if let Some(hs) = out.hard_state {
            self.disk.hs = hs;
        }
        for e in out.persist {
            let disk = &mut self.disk;
            disk.log.truncate((e.index - disk.base() - 1) as usize);
            disk.log.push(e);
        }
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
        let chk = Rc::new(RefCell::new(Checker::default()));
        let initial: Vec<NodeId> = (1..=voters).collect();
        let hosts = (0..voters as usize + 2)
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
