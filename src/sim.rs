//! Deterministic cluster simulator with fault injection.
//!
//! Everything is driven by one seeded PRNG and a virtual clock (one tick per
//! [`Sim::step`]), so a seed reproduces a run exactly. Faults: message drop,
//! random delay (which also reorders), network partitions, and crash/restart
//! from the persisted hard state and log.
//!
//! The simulator checks Raft's safety properties after every step and returns
//! the first violation as an `Err`:
//! - election safety: at most one leader per term;
//! - log matching: if two logs hold an entry with the same index and term, the
//!   logs are identical up to that index;
//! - leader completeness: a new leader's log holds every entry applied so far;
//! - state machine safety: no two nodes (or two lives of one node) apply
//!   different entries at the same index.
//!
//! Durability of committed entries across crashes follows from state machine
//! safety plus [`Sim::converge`], which heals all faults and requires every node
//! to apply every entry that was ever applied anywhere.
//!
//! shortcut: a crash happens only between steps, so an [`Output`] is persisted
//! atomically; torn writes are not modeled. Revisit with on-disk persistence.

use crate::{Config, Entry, HardState, Index, Input, Message, Node, NodeId, Output, Role, Term};
use std::collections::{BTreeMap, BTreeSet};

/// splitmix64: small, seedable, good enough for fault scheduling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    /// True with probability `permille / 1000`.
    pub fn chance(&mut self, permille: u32) -> bool {
        self.below(1000) < permille as u64
    }
}

/// Fault and workload rates. Probabilities are per mille per step, except
/// `drop` which is per message.
#[derive(Clone, Copy, Debug)]
pub struct Faults {
    pub drop: u32,
    /// Messages are delivered after `0..=max_delay` ticks.
    pub max_delay: u64,
    pub partition: u32,
    pub crash: u32,
    pub restart: u32,
    pub propose: u32,
}

impl Faults {
    pub const NONE: Faults = Faults {
        drop: 0,
        max_delay: 0,
        partition: 0,
        crash: 0,
        restart: 0,
        propose: 0,
    };
    pub const CHAOS: Faults = Faults {
        drop: 100,
        max_delay: 4,
        partition: 10,
        crash: 5,
        restart: 50,
        propose: 300,
    };
}

#[derive(Default)]
struct Disk {
    hs: HardState,
    log: Vec<Entry>,
}

pub struct Sim {
    rng: Rng,
    pub faults: Faults,
    now: u64,
    seq: u64,
    ids: Vec<NodeId>,
    /// `None` while crashed.
    nodes: BTreeMap<NodeId, Option<Node>>,
    disks: BTreeMap<NodeId, Disk>,
    /// Keyed by (delivery time, send sequence).
    in_flight: BTreeMap<(u64, u64), Message>,
    /// Directed links that drop messages.
    cut: BTreeSet<(NodeId, NodeId)>,
    /// Entries applied by each node since its last restart.
    applied: BTreeMap<NodeId, Vec<Entry>>,
    /// First entry ever applied at each index, by any node.
    committed: Vec<Entry>,
    leaders: BTreeMap<Term, NodeId>,
    next_data: u64,
}

impl Sim {
    pub fn new(nodes: u64, seed: u64, faults: Faults) -> Self {
        let ids: Vec<NodeId> = (1..=nodes).collect();
        let mut sim = Sim {
            rng: Rng::new(seed),
            faults,
            now: 0,
            seq: 0,
            ids: ids.clone(),
            nodes: BTreeMap::new(),
            disks: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            cut: BTreeSet::new(),
            applied: BTreeMap::new(),
            committed: Vec::new(),
            leaders: BTreeMap::new(),
            next_data: 0,
        };
        for id in ids {
            sim.disks.insert(id, Disk::default());
            sim.start(id);
        }
        sim
    }

    fn config(&mut self, id: NodeId) -> Config {
        Config {
            id,
            voters: self.ids.clone(),
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: self.rng.next_u64(),
        }
    }

    fn start(&mut self, id: NodeId) {
        let cfg = self.config(id);
        let d = &self.disks[&id];
        let node = Node::restore(cfg, d.hs, d.log.clone());
        self.nodes.insert(id, Some(node));
        self.applied.insert(id, Vec::new());
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes[&id].as_ref()
    }

    /// Entries applied by at least one node, in index order.
    pub fn committed(&self) -> &[Entry] {
        &self.committed
    }

    pub fn leader(&self) -> Option<NodeId> {
        self.nodes
            .values()
            .flatten()
            .filter(|n| n.role() == Role::Leader)
            .max_by_key(|n| n.term())
            .map(|n| n.id())
    }

    /// Feed one input to a live node and process its output.
    pub fn input(&mut self, id: NodeId, input: Input) -> Result<Option<Index>, String> {
        let Some(node) = self.nodes.get_mut(&id).and_then(Option::as_mut) else {
            return Ok(None);
        };
        let was_leader = node.role() == Role::Leader;
        let out = node.step(input);
        let proposed = out.proposed;
        self.handle(id, out)?;
        let node = self.nodes[&id].as_ref().expect("live");
        if node.role() == Role::Leader && !was_leader {
            self.on_new_leader(id)?;
        }
        Ok(proposed)
    }

    fn on_new_leader(&mut self, id: NodeId) -> Result<(), String> {
        let node = self.nodes[&id].as_ref().expect("live");
        let term = node.term();
        if let Some(&other) = self.leaders.get(&term) {
            if other != id {
                return Err(format!(
                    "election safety: {other} and {id} lead term {term}"
                ));
            }
        }
        self.leaders.insert(term, id);
        for c in &self.committed {
            if node.log().get(c.index as usize - 1) != Some(c) {
                return Err(format!(
                    "leader completeness: leader {id} (term {term}) lacks committed {c:?}"
                ));
            }
        }
        Ok(())
    }

    fn handle(&mut self, id: NodeId, out: Output) -> Result<(), String> {
        let disk = self.disks.get_mut(&id).expect("disk");
        if let Some(hs) = out.hard_state {
            disk.hs = hs;
        }
        for e in out.persist {
            disk.log.truncate(e.index as usize - 1);
            disk.log.push(e);
        }
        for m in out.messages {
            if self.rng.chance(self.faults.drop) {
                continue;
            }
            let at = self.now + self.rng.below(self.faults.max_delay + 1);
            self.seq += 1;
            self.in_flight.insert((at, self.seq), m);
        }
        let applied = self.applied.get_mut(&id).expect("applied");
        for e in out.apply {
            if e.index != applied.len() as Index + 1 {
                return Err(format!("node {id} applied {} out of order", e.index));
            }
            match self.committed.get(e.index as usize - 1) {
                Some(c) if *c != e => {
                    return Err(format!(
                        "state machine safety: node {id} applied {e:?}, another applied {c:?}"
                    ))
                }
                Some(_) => {}
                None => self.committed.push(e.clone()),
            }
            applied.push(e);
        }
        Ok(())
    }

    /// Advance the virtual clock by one tick: inject faults, deliver due
    /// messages, tick every live node, then check invariants.
    pub fn step(&mut self) -> Result<(), String> {
        self.now += 1;
        self.inject_faults()?;
        while let Some(entry) = self.in_flight.first_entry() {
            if entry.key().0 > self.now {
                break;
            }
            let m = entry.remove();
            if !self.cut.contains(&(m.from, m.to)) {
                self.input(m.to, Input::Message(m))?;
            }
        }
        for id in self.ids.clone() {
            self.input(id, Input::Tick)?;
        }
        self.check_log_matching()
    }

    fn inject_faults(&mut self) -> Result<(), String> {
        let f = self.faults;
        if self.rng.chance(f.partition) {
            self.cut.clear();
            if self.rng.chance(500) {
                let side: BTreeMap<NodeId, bool> = self
                    .ids
                    .iter()
                    .map(|&i| (i, self.rng.chance(500)))
                    .collect();
                for &a in &self.ids {
                    for &b in &self.ids {
                        if side[&a] != side[&b] {
                            self.cut.insert((a, b));
                        }
                    }
                }
            }
        }
        if self.rng.chance(f.crash) {
            let id = self.ids[self.rng.below(self.ids.len() as u64) as usize];
            self.nodes.insert(id, None);
        }
        for id in self.ids.clone() {
            if self.nodes[&id].is_none() && self.rng.chance(f.restart) {
                self.start(id);
            }
        }
        if self.rng.chance(f.propose) {
            if let Some(l) = self.leader() {
                self.propose(l)?;
            }
        }
        Ok(())
    }

    /// Propose a unique payload at `id`; returns its index if `id` is leader.
    pub fn propose(&mut self, id: NodeId) -> Result<Option<Index>, String> {
        self.next_data += 1;
        let data = self.next_data.to_be_bytes().to_vec();
        self.input(id, Input::Propose(data))
    }

    fn check_log_matching(&self) -> Result<(), String> {
        let logs: Vec<(NodeId, &[Entry])> = self
            .disks
            .iter()
            .map(|(&id, d)| (id, d.log.as_slice()))
            .collect();
        for (i, &(a, la)) in logs.iter().enumerate() {
            for &(b, lb) in &logs[i + 1..] {
                let shared = la.len().min(lb.len());
                if let Some(k) = (0..shared).rev().find(|&k| la[k].term == lb[k].term) {
                    if la[..=k] != lb[..=k] {
                        return Err(format!(
                            "log matching: nodes {a} and {b} agree on index {} but differ before it",
                            k + 1
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Heal every fault, then require the cluster to commit one more entry and
    /// every node to apply exactly the entries ever applied anywhere.
    pub fn converge(&mut self, max_steps: u64) -> Result<(), String> {
        self.faults = Faults {
            max_delay: self.faults.max_delay,
            ..Faults::NONE
        };
        self.cut.clear();
        for id in self.ids.clone() {
            if self.nodes[&id].is_none() {
                self.start(id);
            }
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
            let done = self.committed.iter().any(is_marker)
                && self.applied.values().all(|a| *a == self.committed);
            if done {
                return Ok(());
            }
        }
        Err(format!(
            "liveness: no convergence within {max_steps} steps after healing"
        ))
    }
}

/// Run one randomized scenario: 3 or 5 nodes, `steps` ticks of chaos, then
/// convergence. Returns the number of committed entries.
pub fn run_seed(seed: u64, steps: u64) -> Result<usize, String> {
    let nodes = if seed.is_multiple_of(2) { 3 } else { 5 };
    let mut sim = Sim::new(nodes, seed, Faults::CHAOS);
    for _ in 0..steps {
        sim.step()?;
    }
    sim.converge(2000)?;
    Ok(sim.committed().len())
}
