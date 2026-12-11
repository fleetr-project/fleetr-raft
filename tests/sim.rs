//! Safety properties over many seeded fault-injection runs.

use fleetr_raft::sim::{run_seed, Faults, Sim, Stats};
use fleetr_raft::Role;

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
fn same_seed_same_history() {
    let run = |seed| {
        let mut sim = Sim::new(5, seed, Faults::CHAOS);
        for _ in 0..500 {
            sim.step().unwrap();
        }
        sim.committed().to_vec()
    };
    assert_eq!(run(42), run(42));
    assert_ne!(run(42), run(43));
}

#[test]
fn fault_free_cluster_elects_once_and_replicates() {
    let mut sim = Sim::new(3, 7, Faults::NONE);
    for _ in 0..100 {
        sim.step().unwrap();
    }
    let leader = sim.leader().expect("leader elected");
    let term = sim.node(leader).unwrap().term();
    assert_eq!(term, 1, "no faults: first election wins");
    for _ in 0..10 {
        sim.propose(leader).unwrap();
    }
    for _ in 0..20 {
        sim.step().unwrap();
    }
    // Leader no-op plus 10 proposals, identical on every node.
    assert_eq!(sim.committed().len(), 11);
    for id in 1..=3 {
        assert_eq!(sim.node(id).unwrap().log(), sim.committed());
    }
}

#[test]
fn deposed_leader_steps_down_and_serves_no_stale_read() {
    // Isolate the leader at different points of its check-quorum period.
    let mut stale_reads = 0;
    for warmup in 100..120 {
        let mut sim = Sim::new(3, 1, Faults::NONE);
        for _ in 0..warmup {
            sim.step().unwrap();
        }
        let old = sim.leader().expect("leader");
        sim.read(old).unwrap();
        sim.step().unwrap();
        assert_eq!(sim.stats.reads_served, 1, "healthy leader serves reads");

        sim.isolate(old, true);
        let mut stepped_down = None;
        for t in 0..100 {
            sim.step().unwrap();
            if let Some(new) = sim.leader().filter(|&l| l != old) {
                sim.propose(new).unwrap();
                // The old leader has not noticed yet: a read served there would
                // be stale, and the simulator fails the step if one is served
                // below the commit index at issue time.
                if sim.node(old).unwrap().role() == Role::Leader {
                    sim.read(old).unwrap();
                    stale_reads += 1;
                }
            }
            if stepped_down.is_none() && sim.node(old).unwrap().role() != Role::Leader {
                stepped_down = Some(t);
            }
        }
        assert_eq!(sim.stats.reads_served, 1, "no read served while isolated");
        let t = stepped_down.expect("check-quorum stepped the old leader down");
        assert!(
            t < 20,
            "stepped down after {t} ticks; check-quorum period is 10"
        );
    }
    assert!(stale_reads > 0, "scenario never produced two leaders");
}
