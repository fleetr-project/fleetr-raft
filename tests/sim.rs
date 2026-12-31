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

#[allow(dead_code)]
mod common;

use common::{Checker, Cluster, Cmd, Disk, Host, Stats};
use fleetr_raft::{ConfChange, Entry, HardState, Membership, NodeId, Output, Role, Snapshot};
use fleetr_sim as sim;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

/// Workload rates in permille per step (`COMPACT` per live node per step).
const PROPOSE: u32 = 300;
const COMPACT: u32 = 10;
const READ: u32 = 100;
const CONF: u32 = 10;
const TRANSFER: u32 = 10;

/// The random workload and convergence helpers only this crate uses,
/// layered on the shared [`Cluster`] driving helpers.
trait SimWorkload {
    fn quiet(voters: u64, seed: u64) -> Cluster;
    fn chaos(voters: u64) -> sim::Faults;
    fn step(&mut self) -> Result<(), String>;
    fn workload(&mut self) -> Result<(), String>;
    fn random_conf_change(&mut self, leader: NodeId) -> ConfChange;
    fn converge(&mut self, max_steps: u64) -> Result<(), String>;
}

impl SimWorkload for Cluster {
    /// No faults and no random workload: tests drive it by hand.
    fn quiet(voters: u64, seed: u64) -> Cluster {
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

    /// One tick: harness faults and delivery, then the random workload, then
    /// the log matching check.
    fn step(&mut self) -> Result<(), String> {
        self.sim_step()?;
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
    let mut h = Host::start(0, vec![1, 2, 3], 0, 0, Disk::default(), chk.clone(), false);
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
    let mut h = Host::start(0, vec![1, 2, 3], 0, 0, Disk::default(), chk.clone(), false);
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
