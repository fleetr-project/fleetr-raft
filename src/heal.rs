//! Raft self-healing decision core (Phase 2): a pure, deterministic health
//! monitor that decides *when* to demote a persistently failing voter to
//! learner and when to promote it back after resync.
//!
//! Sans-IO like the rest of this crate: time and per-member health
//! observations are inputs, the monitor never touches the network, disk or
//! the system clock, and it performs no membership change itself. It emits
//! at most one [`HealAction`] per observation; the host maps the action
//! onto [`ConfChange`] (see [`HealAction::conf_change`]) and proposes it
//! with [`Input::ProposeConf`](crate::Input::ProposeConf) on the leader.
//! Wiring the monitor into a server loop is a follow-up; this module is
//! the decision core only.
//!
//! Safety rules (each covered by a test in `tests/heal.rs`):
//! 1. Never demote if the remaining voter set would drop below
//!    [`HealConfig::min_voters`], or if the healthy voters left behind
//!    would not form a majority of the remaining set. A member the host
//!    did not report counts as not healthy for this check, so missing
//!    data can only block a demotion, never enable one.
//! 2. At most one member is in healing at a time: after a demotion is
//!    emitted, no second member is demoted until the first is promoted
//!    back or leaves the membership entirely.
//! 3. A single transient failure never demotes: a voter must fail
//!    [`HealConfig::failure_threshold`] observations in a row, and one
//!    healthy observation resets the count.
//! 4. Promote only once the learner is caught up (match index at or above
//!    the leader commit index in the deciding observation) and has been
//!    continuously healthy and caught up for
//!    [`HealConfig::cooldown_ticks`].
//! 5. The leader is never demoted by this monitor. Demoting the leader
//!    interacts with step-down and election timing, and leadership
//!    transfer is out of scope here; an isolated leader already steps
//!    down via check-quorum, after which the ex-leader is an ordinary
//!    voter this monitor may demote.
//!
//! The monitor only promotes a learner it demoted itself. Learners added
//! through the normal join path are the host's to promote. No action is
//! emitted while the membership is joint: `Promote` and `Demote` are
//! refused by [`Membership::apply`](crate::Membership::apply) until the
//! joint configuration is finalized, so deciding then would be noise.
//!
//! If the host does not apply an emitted action (the proposal is refused
//! or lost), the same action is re-emitted once
//! [`HealConfig::cooldown_ticks`] have passed without the membership
//! reflecting it, so a lost proposal cannot wedge healing forever. A
//! demotion re-emit re-runs the rule 1 and rule 5 checks against the
//! current membership and leadership, which may have changed since the
//! first emission; while either check fails the demotion is withheld
//! (the member stays in healing, so rule 2 still applies) and re-emitted
//! on the first round where it is safe again.

use std::collections::BTreeMap;

use crate::{ConfChange, Index, Membership, NodeId};

/// Thresholds for [`HealthMonitor`].
///
/// Hypothesis: the default values are guesses, not measurements. Verify
/// by sweeping them in fleetr-sim with injected slow / disk-error /
/// snapshot-inconsistent members and recording detection delay against
/// false-demotion rate before trusting them in a live cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HealConfig {
    /// Consecutive failing observations before a voter may be demoted.
    /// Clamped to at least 1.
    pub failure_threshold: u32,
    /// Ticks a demoted learner must stay continuously healthy and caught
    /// up before promotion, and ticks after which an unapplied action is
    /// re-emitted. The host defines what a tick is; it only has to be
    /// monotonic and consistent with [`Observation::now`].
    pub cooldown_ticks: u64,
    /// Smallest voter set a demotion may leave behind. Clamped to at
    /// least 1: a cluster with no voters has no majority and can commit
    /// nothing.
    pub min_voters: usize,
    /// A response slower than this many ticks counts as failing.
    pub max_latency_ticks: u64,
    /// Missed heartbeats in one observation window at or above this
    /// count as failing. Clamped to at least 1.
    pub missed_heartbeat_limit: u32,
}

impl Default for HealConfig {
    fn default() -> Self {
        HealConfig {
            failure_threshold: 3,
            cooldown_ticks: 10,
            min_voters: 1,
            max_latency_ticks: 10,
            missed_heartbeat_limit: 1,
        }
    }
}

/// Health signals for one member in one observation window, as measured
/// by the host (for example from AppendResp timing on the leader).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberHealth {
    pub id: NodeId,
    /// Response latency in ticks, or `None` if the member did not
    /// respond in the window. `None` alone is not a failure; the host
    /// reports silence through `missed_heartbeats`.
    pub latency_ticks: Option<u64>,
    /// Heartbeats the member missed in this window.
    pub missed_heartbeats: u32,
    /// The member reported a disk error.
    pub disk_error: bool,
    /// The member's snapshot state is inconsistent with the leader's.
    pub snapshot_inconsistent: bool,
    /// Highest log index known replicated on the member.
    pub match_index: Index,
}

impl MemberHealth {
    fn failing(&self, config: &HealConfig) -> bool {
        self.disk_error
            || self.snapshot_inconsistent
            || self.missed_heartbeats >= config.missed_heartbeat_limit
            || self
                .latency_ticks
                .is_some_and(|latency| latency > config.max_latency_ticks)
    }
}

/// One round of inputs to [`HealthMonitor::observe`].
#[derive(Clone, Debug)]
pub struct Observation {
    /// Monotonic tick supplied by the host.
    pub now: u64,
    /// Current leader. Never demoted (safety rule 5).
    pub leader: NodeId,
    /// Leader commit index at decision time; a learner is caught up when
    /// its match index reaches this.
    pub leader_commit: Index,
    /// Membership currently in effect.
    pub membership: Membership,
    /// Per-member signals. Members absent from this list keep their
    /// failure count unchanged, cannot be acted on this round, and do
    /// not count as healthy for the majority check.
    pub members: Vec<MemberHealth>,
}

/// A healing decision. The host proposes it on the leader; the monitor
/// itself changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HealAction {
    /// Demote a persistently failing voter to learner.
    Demote(NodeId),
    /// Promote a healed, caught-up learner back to voter.
    Promote(NodeId),
}

impl HealAction {
    /// The membership change expressing this action, for
    /// [`Input::ProposeConf`](crate::Input::ProposeConf).
    pub fn conf_change(&self) -> ConfChange {
        match *self {
            HealAction::Demote(id) => ConfChange::Demote(id),
            HealAction::Promote(id) => ConfChange::Promote(id),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Phase {
    /// Demote emitted at this tick; membership does not reflect it yet.
    DemotePending { since: u64 },
    /// Member is a learner, resyncing. `healthy_since` is the first tick
    /// of the current continuously healthy-and-caught-up stretch.
    Resyncing { healthy_since: Option<u64> },
    /// Promote emitted at this tick; membership does not reflect it yet.
    PromotePending { since: u64 },
}

#[derive(Clone, Copy, Debug)]
struct Healing {
    id: NodeId,
    phase: Phase,
}

/// The self-healing state machine. Feed it one [`Observation`] per
/// health-check round; it returns at most one action.
#[derive(Clone, Debug)]
pub struct HealthMonitor {
    config: HealConfig,
    /// Consecutive failing observations per member.
    failures: BTreeMap<NodeId, u32>,
    healing: Option<Healing>,
}

impl HealthMonitor {
    pub fn new(mut config: HealConfig) -> Self {
        config.failure_threshold = config.failure_threshold.max(1);
        config.min_voters = config.min_voters.max(1);
        config.missed_heartbeat_limit = config.missed_heartbeat_limit.max(1);
        HealthMonitor {
            config,
            failures: BTreeMap::new(),
            healing: None,
        }
    }

    /// The member currently in healing, if any.
    pub fn healing(&self) -> Option<NodeId> {
        self.healing.map(|h| h.id)
    }

    /// Advance the monitor by one observation round.
    pub fn observe(&mut self, obs: &Observation) -> Option<HealAction> {
        self.update_failure_counts(obs);
        if obs.membership.is_joint() {
            // Demote/Promote are refused while joint; decide nothing
            // until the configuration is finalized.
            return None;
        }
        match self.healing {
            Some(healing) => self.advance_healing(healing, obs),
            None => self.maybe_demote(obs),
        }
    }

    fn update_failure_counts(&mut self, obs: &Observation) {
        // Forget members that left the membership so a rejoining id
        // starts from a clean count.
        self.failures.retain(|id, _| obs.membership.contains(*id));
        for member in &obs.members {
            if !obs.membership.contains(member.id) {
                continue;
            }
            if member.failing(&self.config) {
                *self.failures.entry(member.id).or_insert(0) += 1;
            } else {
                self.failures.insert(member.id, 0);
            }
        }
    }

    fn health_of<'a>(&self, obs: &'a Observation, id: NodeId) -> Option<&'a MemberHealth> {
        obs.members.iter().find(|m| m.id == id)
    }

    fn advance_healing(&mut self, healing: Healing, obs: &Observation) -> Option<HealAction> {
        let id = healing.id;
        let membership = &obs.membership;
        if !membership.contains(id) {
            // Removed by the host while healing: healing is over and
            // another member may be demoted from the next round on.
            self.healing = None;
            return None;
        }
        match healing.phase {
            Phase::DemotePending { since } => {
                if membership.learners.contains(&id) {
                    self.healing = Some(Healing {
                        id,
                        phase: Phase::Resyncing {
                            healthy_since: None,
                        },
                    });
                    // Fall through to the resync check in the same round
                    // so a zero cooldown can promote immediately.
                    self.advance_resync(id, None, obs)
                } else if obs.now.saturating_sub(since) >= self.config.cooldown_ticks {
                    // The proposal was lost or refused; re-emit rather
                    // than wedge. Membership and leadership may have
                    // changed since the first emission, so re-run the
                    // rule 1 and rule 5 checks `maybe_demote` applies:
                    // a re-emit must never demote the sitting leader or
                    // leave an unsafe voter set behind. If the re-check
                    // fails, stay in DemotePending with the original
                    // `since`, so the demotion is re-emitted on the
                    // first later round where it is safe again; rule 2
                    // keeps barring any other demotion meanwhile.
                    if id == obs.leader || !self.demote_is_safe(obs, id) {
                        None
                    } else {
                        self.healing = Some(Healing {
                            id,
                            phase: Phase::DemotePending { since: obs.now },
                        });
                        Some(HealAction::Demote(id))
                    }
                } else {
                    None
                }
            }
            Phase::Resyncing { healthy_since } => {
                if membership.voters.contains(&id) {
                    // Promoted by the host outside this monitor.
                    self.healing = None;
                    self.failures.insert(id, 0);
                    None
                } else {
                    self.advance_resync(id, healthy_since, obs)
                }
            }
            Phase::PromotePending { since } => {
                if membership.voters.contains(&id) {
                    self.healing = None;
                    self.failures.insert(id, 0);
                    None
                } else if !self.caught_up_and_healthy(obs, id) {
                    // Fell behind or failed again before the promotion
                    // landed: back to resyncing, cooldown restarts.
                    self.healing = Some(Healing {
                        id,
                        phase: Phase::Resyncing {
                            healthy_since: None,
                        },
                    });
                    None
                } else if obs.now.saturating_sub(since) >= self.config.cooldown_ticks {
                    self.healing = Some(Healing {
                        id,
                        phase: Phase::PromotePending { since: obs.now },
                    });
                    Some(HealAction::Promote(id))
                } else {
                    None
                }
            }
        }
    }

    fn caught_up_and_healthy(&self, obs: &Observation, id: NodeId) -> bool {
        self.health_of(obs, id).is_some_and(|member| {
            !member.failing(&self.config) && member.match_index >= obs.leader_commit
        })
    }

    fn advance_resync(
        &mut self,
        id: NodeId,
        healthy_since: Option<u64>,
        obs: &Observation,
    ) -> Option<HealAction> {
        if !self.caught_up_and_healthy(obs, id) {
            self.healing = Some(Healing {
                id,
                phase: Phase::Resyncing {
                    healthy_since: None,
                },
            });
            return None;
        }
        let since = healthy_since.unwrap_or(obs.now);
        if obs.now.saturating_sub(since) >= self.config.cooldown_ticks {
            self.healing = Some(Healing {
                id,
                phase: Phase::PromotePending { since: obs.now },
            });
            Some(HealAction::Promote(id))
        } else {
            self.healing = Some(Healing {
                id,
                phase: Phase::Resyncing {
                    healthy_since: Some(since),
                },
            });
            None
        }
    }

    fn maybe_demote(&mut self, obs: &Observation) -> Option<HealAction> {
        let voters = &obs.membership.voters;
        // Deterministic choice: most consecutive failures first, then
        // lowest id, so scripted sequences have one exact outcome.
        let candidate = voters
            .iter()
            .copied()
            .filter(|id| *id != obs.leader)
            .filter(|id| {
                self.failures.get(id).copied().unwrap_or(0) >= self.config.failure_threshold
            })
            .filter(|id| self.health_of(obs, *id).is_some())
            .max_by_key(|id| {
                (
                    self.failures.get(id).copied().unwrap_or(0),
                    std::cmp::Reverse(*id),
                )
            })?;
        if !self.demote_is_safe(obs, candidate) {
            return None;
        }
        self.healing = Some(Healing {
            id: candidate,
            phase: Phase::DemotePending { since: obs.now },
        });
        Some(HealAction::Demote(candidate))
    }

    /// Safety rule 1: the voter set left behind keeps at least
    /// `min_voters` members and a healthy majority of itself.
    fn demote_is_safe(&self, obs: &Observation, candidate: NodeId) -> bool {
        let remaining: Vec<NodeId> = obs
            .membership
            .voters
            .iter()
            .copied()
            .filter(|id| *id != candidate)
            .collect();
        if remaining.len() < self.config.min_voters {
            return false;
        }
        let healthy = remaining
            .iter()
            .filter(|id| {
                self.health_of(obs, **id)
                    .is_some_and(|member| !member.failing(&self.config))
            })
            .count();
        healthy * 2 > remaining.len()
    }
}
