//! Safety properties over many seeded fault-injection runs.

use fleetr_raft::sim::{run_seed, Faults, Sim};

fn run_seeds(seeds: std::ops::Range<u64>, steps: u64) {
    let mut committed = 0;
    for seed in seeds.clone() {
        match run_seed(seed, steps) {
            Ok(n) => committed += n,
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    // Guard against a vacuous pass where faults prevent any progress.
    assert!(
        committed as u64 > (seeds.end - seeds.start) * 10,
        "too little progress: {committed} entries"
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
