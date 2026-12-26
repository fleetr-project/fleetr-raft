# fleetr-raft

Sans-IO Raft consensus (pre-vote, check-quorum, ReadIndex, learner, single-server and joint membership change representation) with a deterministic simulator.

Part of [fleetr](https://github.com/fleetr-project/fleetr). Goals, rules and the task queue live in the integration repo:
[GOAL.md](https://github.com/fleetr-project/fleetr/blob/main/GOAL.md), [RULES.md](https://github.com/fleetr-project/fleetr/blob/main/RULES.md), [Issues](https://github.com/fleetr-project/fleetr/issues).

Run the quality gate with `bash scripts/check.sh`.

## Status
- `Node::step(Input) -> Output`: leader election with pre-vote and check-quorum, log replication, snapshots (`Input::Compact`, InstallSnapshot), ReadIndex reads (`Input::ReadIndex`), learners and membership change (`Input::ProposeConf`: single-server changes, plus entering/finalizing a joint old+new voter configuration; joint quorum rules are fleetr-project/fleetr-raft#17, so joint changes are not for live clusters yet). The host contract (snapshot, persist, send, apply, read order) is in the crate docs.
- `tests/sim.rs`: Raft hosts on the shared `fleetr-sim` harness (dev-dependency: virtual clock, seeded PRNG, drop/duplicate/delay/reorder/partition, crash/restart from persisted state) plus a workload of compaction, reads at possibly deposed leaders and random membership changes over a pool of spare nodes. A shared checker verifies election safety, log matching, leader completeness, state machine safety (including snapshot images) and read linearizability as outputs happen, then faults heal and every member must converge. `src/sim.rs` keeps only the old `Rng` for fleetr-store and fleetr-api tests (`shortcut:`).
- Tests: `cargo test` runs 1000 seeds; `cargo test --release -- --include-ignored` adds 3000 longer seeds. The sweeps also assert that snapshots, reads and membership changes were actually exercised.
- Not yet: joint quorum rules (fleetr-project/fleetr-raft#17), leadership transfer, chunked snapshot transfer (see the `shortcut:` comments).

Hypothesis: random fault injection alone rarely produces the Raft paper's Figure 8 scenario (committing an old-term entry), a heartbeat committing an unverified suffix, counting votes from non-voters, a snapshot recording a later membership, or a conf change proposed before the leader committed in its term; mutating those checks did not fail the 1000-seed sweep. Each is covered by a targeted unit test instead. Verify by re-running the mutations against `tests/sim.rs` after simulator changes.
