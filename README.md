# fleetr-raft

Sans-IO Raft consensus (pre-vote, check-quorum, ReadIndex, learner, single-server membership change) with a deterministic simulator.

Part of [fleetr](https://github.com/fleetr-project/fleetr). Goals, rules and the task queue live in the integration repo:
[GOAL.md](https://github.com/fleetr-project/fleetr/blob/main/GOAL.md), [RULES.md](https://github.com/fleetr-project/fleetr/blob/main/RULES.md), [Issues](https://github.com/fleetr-project/fleetr/issues).

Run the quality gate with `bash scripts/check.sh`.

## Status
- `Node::step(Input) -> Output`: leader election with pre-vote and log replication. The host contract (persist, send, apply order) is in the crate docs.
- `sim`: seeded deterministic simulator (virtual clock, drop/delay/reorder/partition, crash/restart from persisted state) that checks election safety, log matching, leader completeness and state machine safety after every step, then heals faults and requires convergence.
- Tests: `cargo test` runs 1000 seeds; `cargo test --release -- --include-ignored` adds 3000 longer seeds.
- Not yet: snapshots, check-quorum, ReadIndex, learners, membership change (fleetr-raft#2).

Hypothesis: random fault injection alone rarely produces the Raft paper's Figure 8 scenario (committing an old-term entry) or a heartbeat committing an unverified suffix; mutating those checks did not fail the 1000-seed sweep. Both are covered by targeted unit tests instead. Verify by re-running the mutation (remove the term check in `maybe_commit`) against `tests/sim.rs` after simulator changes.
