//! Self-healing decision core (fleetr-raft#24): one test per safety rule
//! in `src/heal.rs`, plus scripted observation sequences asserting the
//! exact action sequence. Each rule test is written so removing that
//! rule from the monitor makes it fail.

use std::collections::BTreeSet;

use fleetr_raft::heal::{HealAction, HealConfig, HealthMonitor, MemberHealth, Observation};
use fleetr_raft::{ConfChange, Membership, NodeId};

fn config() -> HealConfig {
    HealConfig {
        failure_threshold: 3,
        cooldown_ticks: 5,
        min_voters: 2,
        max_latency_ticks: 10,
        missed_heartbeat_limit: 1,
    }
}

fn membership(voters: &[NodeId], learners: &[NodeId]) -> Membership {
    Membership {
        voters: voters.iter().copied().collect(),
        learners: learners.iter().copied().collect(),
        new_voters: None,
    }
}

fn healthy(id: NodeId, match_index: u64) -> MemberHealth {
    MemberHealth {
        id,
        latency_ticks: Some(1),
        missed_heartbeats: 0,
        disk_error: false,
        snapshot_inconsistent: false,
        match_index,
    }
}

fn failing(id: NodeId, match_index: u64) -> MemberHealth {
    MemberHealth {
        disk_error: true,
        ..healthy(id, match_index)
    }
}

fn obs(
    now: u64,
    leader: NodeId,
    leader_commit: u64,
    membership: Membership,
    members: Vec<MemberHealth>,
) -> Observation {
    Observation {
        now,
        leader,
        leader_commit,
        membership,
        members,
    }
}

/// Three voters, leader 1, commit 100; member 3's health is `third`.
fn three_voters(now: u64, third: MemberHealth) -> Observation {
    obs(
        now,
        1,
        100,
        membership(&[1, 2, 3], &[]),
        vec![healthy(1, 100), healthy(2, 100), third],
    )
}

#[test]
fn transient_failures_never_demote_and_healthy_resets_the_count() {
    // Rule (3): threshold is 3 consecutive failures; flapping resets.
    let mut monitor = HealthMonitor::new(config());
    let mut actions = Vec::new();
    // fail, fail, healthy, fail, fail: never 3 in a row.
    for (now, third) in [
        (0, failing(3, 100)),
        (1, failing(3, 100)),
        (2, healthy(3, 100)),
        (3, failing(3, 100)),
        (4, failing(3, 100)),
    ] {
        actions.push(monitor.observe(&three_voters(now, third)));
    }
    assert_eq!(actions, vec![None; 5]);
    // Third consecutive failure demotes.
    assert_eq!(
        monitor.observe(&three_voters(5, failing(3, 100))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn every_failure_signal_counts_and_boundary_latency_is_healthy() {
    let signals = [
        MemberHealth {
            latency_ticks: Some(11),
            ..healthy(3, 100)
        },
        MemberHealth {
            latency_ticks: None,
            missed_heartbeats: 1,
            ..healthy(3, 100)
        },
        MemberHealth {
            snapshot_inconsistent: true,
            ..healthy(3, 100)
        },
        failing(3, 100),
    ];
    for signal in signals {
        let mut monitor = HealthMonitor::new(config());
        assert_eq!(monitor.observe(&three_voters(0, signal)), None);
        assert_eq!(monitor.observe(&three_voters(1, signal)), None);
        assert_eq!(
            monitor.observe(&three_voters(2, signal)),
            Some(HealAction::Demote(3)),
            "signal {signal:?}"
        );
    }
    // Latency exactly at the limit, and silence without missed
    // heartbeats, are healthy.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..5 {
        let third = MemberHealth {
            latency_ticks: if now % 2 == 0 { Some(10) } else { None },
            ..healthy(3, 100)
        };
        assert_eq!(monitor.observe(&three_voters(now, third)), None);
    }
}

#[test]
fn never_demote_below_min_voters() {
    // Rule (1), first half: 2 voters, min_voters = 2.
    let two = |now| {
        obs(
            now,
            1,
            100,
            membership(&[1, 2], &[]),
            vec![healthy(1, 100), failing(2, 100)],
        )
    };
    let mut monitor = HealthMonitor::new(config());
    for now in 0..6 {
        assert_eq!(monitor.observe(&two(now)), None);
    }
    // Same cluster with min_voters = 1 demotes at the threshold.
    let mut monitor = HealthMonitor::new(HealConfig {
        min_voters: 1,
        ..config()
    });
    assert_eq!(monitor.observe(&two(0)), None);
    assert_eq!(monitor.observe(&two(1)), None);
    assert_eq!(monitor.observe(&two(2)), Some(HealAction::Demote(2)));
}

#[test]
fn never_demote_without_a_healthy_majority_left_behind() {
    // Rule (1), second half: 5 voters, 3 failing. Demoting any one
    // leaves 2 healthy of 4 remaining, which is not a majority.
    let mut monitor = HealthMonitor::new(config());
    let round = |now, four: MemberHealth, five: MemberHealth| {
        obs(
            now,
            1,
            100,
            membership(&[1, 2, 3, 4, 5], &[]),
            vec![
                healthy(1, 100),
                healthy(2, 100),
                failing(3, 100),
                four,
                five,
            ],
        )
    };
    for now in 0..6 {
        assert_eq!(
            monitor.observe(&round(now, failing(4, 100), failing(5, 100))),
            None,
            "now {now}"
        );
    }
    // 4 and 5 recover; 3 is still failing and now demotes, leaving a
    // healthy majority of 4.
    assert_eq!(
        monitor.observe(&round(6, healthy(4, 100), healthy(5, 100))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn unreported_member_blocks_demotion_and_keeps_its_count() {
    // Missing data counts as not healthy for rule (1): with 2
    // unreported, demoting 3 leaves healthy {1} of remaining {1, 2}.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..3 {
        let round = obs(
            now,
            1,
            100,
            membership(&[1, 2, 3], &[]),
            vec![healthy(1, 100), failing(3, 100)],
        );
        assert_eq!(monitor.observe(&round), None, "now {now}");
    }
    // 2 reported healthy again: the same failure count now demotes.
    assert_eq!(
        monitor.observe(&three_voters(3, failing(3, 100))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn two_simultaneous_failures_heal_one_at_a_time() {
    // Rule (2) as a scripted sequence: 4 and 5 fail together; only 4 is
    // demoted, 5 waits through 4's whole resync, then demotes.
    let mut monitor = HealthMonitor::new(config());
    let mut actions = Vec::new();
    let voters = membership(&[1, 2, 3, 4, 5], &[]);
    let round = |now, m: Membership, four: MemberHealth, five: MemberHealth| {
        obs(
            now,
            1,
            100,
            m,
            vec![
                healthy(1, 100),
                healthy(2, 100),
                healthy(3, 100),
                four,
                five,
            ],
        )
    };
    // t=0..2: both failing; demote the lower id at the threshold.
    for now in 0..3 {
        actions.push(monitor.observe(&round(now, voters.clone(), failing(4, 90), failing(5, 90))));
    }
    // Host applied the demotion. 4 is a lagging learner, 5 keeps
    // failing: no second demotion while 4 heals.
    let healing = membership(&[1, 2, 3, 5], &[4]);
    for now in 3..8 {
        actions.push(monitor.observe(&round(now, healing.clone(), healthy(4, 90), failing(5, 90))));
    }
    // 4 caught up at t=8; promotion after the 5-tick cooldown, at t=13.
    for now in 8..14 {
        actions.push(monitor.observe(&round(
            now,
            healing.clone(),
            healthy(4, 100),
            failing(5, 90),
        )));
    }
    // Host applied the promotion. The round that observes the completed
    // promotion only clears the healing slot; 5's failure count is long
    // past the threshold, so it demotes on the following round.
    actions.push(monitor.observe(&round(14, voters.clone(), healthy(4, 100), failing(5, 90))));
    actions.push(monitor.observe(&round(15, voters, healthy(4, 100), failing(5, 90))));
    assert_eq!(
        actions,
        vec![
            None,
            None,
            Some(HealAction::Demote(4)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(HealAction::Promote(4)),
            None,
            Some(HealAction::Demote(5)),
        ]
    );
}

#[test]
fn promote_requires_caught_up_and_a_full_healthy_cooldown() {
    // Rule (4). Demote 3, then walk the learner through lagging,
    // caught-up-but-cooling-down, a flap that restarts the cooldown,
    // and finally promotion exactly when the cooldown completes.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..3 {
        monitor.observe(&three_voters(now, failing(3, 90)));
    }
    assert_eq!(monitor.healing(), Some(3));
    let learner = membership(&[1, 2], &[3]);
    let round = |now, third: MemberHealth| {
        obs(
            now,
            1,
            100,
            learner.clone(),
            vec![healthy(1, 100), healthy(2, 100), third],
        )
    };
    // Healthy but one index behind commit: never promotes.
    for now in 3..10 {
        assert_eq!(monitor.observe(&round(now, healthy(3, 99))), None);
    }
    // Caught up (match == commit) at t=10; cooldown ends at t=15, but a
    // failure at t=14 restarts it.
    for now in 10..14 {
        assert_eq!(monitor.observe(&round(now, healthy(3, 100))), None);
    }
    assert_eq!(monitor.observe(&round(14, failing(3, 100))), None);
    for now in 15..20 {
        assert_eq!(monitor.observe(&round(now, healthy(3, 100))), None);
    }
    assert_eq!(
        monitor.observe(&round(20, healthy(3, 100))),
        Some(HealAction::Promote(3))
    );
}

#[test]
fn learner_that_never_catches_up_blocks_healing_until_removed() {
    // Scripted: demoted learner stays behind forever; the monitor emits
    // nothing more and keeps the healing slot until the host removes
    // the member, which frees the slot for the next failure.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..3 {
        monitor.observe(&three_voters(now, failing(3, 90)));
    }
    let learner = membership(&[1, 2], &[3]);
    for now in 3..53 {
        let round = obs(
            now,
            1,
            100,
            learner.clone(),
            vec![healthy(1, 100), healthy(2, 100), healthy(3, 90)],
        );
        assert_eq!(monitor.observe(&round), None, "now {now}");
    }
    assert_eq!(monitor.healing(), Some(3));
    // Host removes 3 entirely; 2 has been failing meanwhile and demotes
    // once the slot frees (the removal round itself only clears state).
    let removed = membership(&[1, 2], &[]);
    let round = |now| {
        obs(
            now,
            1,
            100,
            removed.clone(),
            vec![healthy(1, 100), failing(2, 100)],
        )
    };
    assert_eq!(monitor.observe(&round(53)), None);
    assert_eq!(monitor.healing(), None);
    // 2 reaches the failure threshold, but min_voters = 2 bars demoting
    // it from a 2-voter set (rule 1): the freed slot alone does not
    // force an unsafe demotion.
    for now in 54..58 {
        assert_eq!(monitor.observe(&round(now)), None, "now {now}");
    }
}

#[test]
fn leader_is_never_demoted_until_it_stops_leading() {
    // Rule (5): leader 1 fails persistently and stays; after leadership
    // moves to 2, the ex-leader is an ordinary voter and demotes.
    let mut monitor = HealthMonitor::new(config());
    let round = |now, leader| {
        obs(
            now,
            leader,
            100,
            membership(&[1, 2, 3], &[]),
            vec![failing(1, 100), healthy(2, 100), healthy(3, 100)],
        )
    };
    for now in 0..6 {
        assert_eq!(monitor.observe(&round(now, 1)), None, "now {now}");
    }
    assert_eq!(monitor.observe(&round(6, 2)), Some(HealAction::Demote(1)));
}

#[test]
fn no_action_while_joint() {
    let mut monitor = HealthMonitor::new(config());
    let joint = Membership {
        voters: [1, 2, 3].into_iter().collect(),
        learners: BTreeSet::new(),
        new_voters: Some([1, 2].into_iter().collect()),
    };
    for now in 0..5 {
        let round = obs(
            now,
            1,
            100,
            joint.clone(),
            vec![healthy(1, 100), healthy(2, 100), failing(3, 100)],
        );
        assert_eq!(monitor.observe(&round), None, "now {now}");
    }
    // Finalized back to a plain configuration, the accumulated failure
    // count demotes immediately.
    assert_eq!(
        monitor.observe(&three_voters(5, failing(3, 100))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn unapplied_actions_are_reemitted_after_the_cooldown() {
    let mut monitor = HealthMonitor::new(config());
    for now in 0..2 {
        assert_eq!(monitor.observe(&three_voters(now, failing(3, 90))), None);
    }
    assert_eq!(
        monitor.observe(&three_voters(2, failing(3, 90))),
        Some(HealAction::Demote(3))
    );
    // Host never applies it: no repeat before the cooldown, re-emit at
    // t=7, and still no demotion of anyone else meanwhile.
    for now in 3..7 {
        assert_eq!(monitor.observe(&three_voters(now, failing(3, 90))), None);
    }
    assert_eq!(
        monitor.observe(&three_voters(7, failing(3, 90))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn config_values_are_clamped_to_safe_minimums() {
    // failure_threshold 0 behaves as 1; missed_heartbeat_limit 0 as 1,
    // so a member missing no heartbeats is not "failing".
    let mut monitor = HealthMonitor::new(HealConfig {
        failure_threshold: 0,
        missed_heartbeat_limit: 0,
        min_voters: 0,
        ..config()
    });
    assert_eq!(monitor.observe(&three_voters(0, healthy(3, 100))), None);
    assert_eq!(
        monitor.observe(&three_voters(1, failing(3, 100))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn demote_conf_change_moves_voter_to_learner() {
    let m = membership(&[1, 2, 3], &[]);
    let demoted = m.apply(ConfChange::Demote(3)).expect("demote applies");
    assert_eq!(demoted, membership(&[1, 2], &[3]));
    assert!(demoted.is_valid());
    // Round trip back through Promote.
    assert_eq!(demoted.apply(ConfChange::Promote(3)), Some(m.clone()));
    // Refused: learner, non-member, last voter, and while joint.
    assert_eq!(demoted.apply(ConfChange::Demote(3)), None);
    assert_eq!(m.apply(ConfChange::Demote(9)), None);
    assert_eq!(membership(&[1], &[]).apply(ConfChange::Demote(1)), None);
    let joint = Membership {
        new_voters: Some([1, 2].into_iter().collect()),
        ..m
    };
    assert_eq!(joint.apply(ConfChange::Demote(3)), None);
    // Heal actions map onto the existing proposal path.
    assert_eq!(HealAction::Demote(3).conf_change(), ConfChange::Demote(3));
    assert_eq!(HealAction::Promote(3).conf_change(), ConfChange::Promote(3));
}

#[test]
fn reemit_never_demotes_a_member_who_became_leader() {
    // Rule (5) on the re-emit path: Demote(3) is emitted, the host never
    // applies it, and leadership moves to 3 before the cooldown ends.
    // The re-emit must be withheld while 3 leads, the healing slot must
    // stay held (rule 2), and the demotion is re-emitted once 3 stops
    // leading.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..2 {
        assert_eq!(monitor.observe(&three_voters(now, failing(3, 90))), None);
    }
    assert_eq!(
        monitor.observe(&three_voters(2, failing(3, 90))),
        Some(HealAction::Demote(3))
    );
    let led_by_three = |now| {
        obs(
            now,
            3,
            100,
            membership(&[1, 2, 3], &[]),
            vec![healthy(1, 100), healthy(2, 100), failing(3, 90)],
        )
    };
    // t=7 is the re-emit tick; 3 is leader now, so nothing is emitted.
    for now in 3..9 {
        assert_eq!(monitor.observe(&led_by_three(now)), None, "now {now}");
    }
    assert_eq!(monitor.healing(), Some(3));
    // Leadership back to 1: the withheld demotion is re-emitted at once.
    assert_eq!(
        monitor.observe(&three_voters(9, failing(3, 90))),
        Some(HealAction::Demote(3))
    );
}

#[test]
fn reemit_never_demotes_below_min_voters_after_a_removal() {
    // Rule (1), first half, on the re-emit path: Demote(3) is emitted
    // from {1, 2, 3} with min_voters = 2, the host never applies it,
    // and voter 2 is removed meanwhile. Re-emitting would leave {1},
    // below min_voters, so it is withheld until the voter set grows.
    let mut monitor = HealthMonitor::new(config());
    for now in 0..2 {
        assert_eq!(monitor.observe(&three_voters(now, failing(3, 90))), None);
    }
    assert_eq!(
        monitor.observe(&three_voters(2, failing(3, 90))),
        Some(HealAction::Demote(3))
    );
    let shrunk = |now| {
        obs(
            now,
            1,
            100,
            membership(&[1, 3], &[]),
            vec![healthy(1, 100), failing(3, 90)],
        )
    };
    for now in 3..9 {
        assert_eq!(monitor.observe(&shrunk(now)), None, "now {now}");
    }
    assert_eq!(monitor.healing(), Some(3));
    // A fourth voter joins; demoting 3 now leaves {1, 4}, so the
    // withheld demotion is re-emitted.
    let grown = obs(
        9,
        1,
        100,
        membership(&[1, 3, 4], &[]),
        vec![healthy(1, 100), failing(3, 90), healthy(4, 100)],
    );
    assert_eq!(monitor.observe(&grown), Some(HealAction::Demote(3)));
}

#[test]
fn reemit_never_demotes_without_a_healthy_majority_left_behind() {
    // Rule (1), second half, on the re-emit path: Demote(5) is emitted
    // from five healthy-but-one voters, the host never applies it, and
    // 3 and 4 start failing meanwhile. Re-emitting would leave healthy
    // {1, 2} of remaining {1, 2, 3, 4}, not a majority.
    let mut monitor = HealthMonitor::new(config());
    let round = |now, three: MemberHealth, four: MemberHealth| {
        obs(
            now,
            1,
            100,
            membership(&[1, 2, 3, 4, 5], &[]),
            vec![
                healthy(1, 100),
                healthy(2, 100),
                three,
                four,
                failing(5, 90),
            ],
        )
    };
    for now in 0..2 {
        assert_eq!(
            monitor.observe(&round(now, healthy(3, 100), healthy(4, 100))),
            None
        );
    }
    assert_eq!(
        monitor.observe(&round(2, healthy(3, 100), healthy(4, 100))),
        Some(HealAction::Demote(5))
    );
    for now in 3..9 {
        assert_eq!(
            monitor.observe(&round(now, failing(3, 100), failing(4, 100))),
            None,
            "now {now}"
        );
    }
    assert_eq!(monitor.healing(), Some(5));
    // 3 and 4 recover: the withheld demotion is re-emitted.
    assert_eq!(
        monitor.observe(&round(9, healthy(3, 100), healthy(4, 100))),
        Some(HealAction::Demote(5))
    );
}
