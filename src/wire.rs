//! Binary wire encoding of [`Message`].
//!
//! Layout: a version byte, then `from`, `to`, `term` and a body tag, all
//! big-endian. Variable-length parts carry a `u32` length or count prefix.
//!
//! Version 2 adds the joint voter set to the membership encoding (a flag
//! byte after the learners, then the new voter set when the flag is 1).
//! Version 3 chunks snapshot transfer: tag 6 carries one
//! [`SnapshotChunk`](crate::SnapshotChunk) (offset and total after the
//! membership) instead of the whole snapshot, and tag 9 is its
//! acknowledgement. Version 4 adds tag 10, the leadership-transfer
//! TimeoutNow. Encoding always writes version 4. Decoding accepts
//! versions 1 to 3 as well, reading version 1 memberships as non-joint
//! and a version 1/2 whole snapshot as a single complete chunk, so a
//! node can be upgraded before its peers; an older peer rejects version
//! 3 messages with [`DecodeError::BadVersion`] instead of misreading
//! them. Joint configurations must therefore only be proposed once every
//! voter runs a version 2 build, a lagging follower only receives a
//! snapshot once it runs a version 3 build (or the leader runs an older
//! one), and leadership must only be transferred to a voter running a
//! version 4 build.
//! [`Message::decode`] never panics and never allocates more than the input
//! length justifies: every count is checked against the bytes that remain.
//! Decoding is not canonical about ordering: unsorted member ids are
//! accepted. Duplicate ids and memberships that violate the configuration
//! invariants (see [`Membership::is_valid`]: empty voter or new-voter set,
//! learners overlapping a voter set, a joint new set equal to the old set)
//! are rejected with [`DecodeError::BadMembership`].

use crate::{Body, Entry, Index, Membership, Message, NodeId, SnapshotChunk, Term};
use std::collections::BTreeSet;
use std::fmt;

/// Current wire format version, the first byte of every message. Messages
/// are encoded at this version; [`Message::decode`] also accepts
/// versions 1 to 3.
pub const VERSION: u8 = 4;

/// Why [`Message::decode`] refused its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The input ended before the message did.
    Truncated,
    /// The first byte is not [`VERSION`].
    BadVersion(u8),
    /// An unknown body tag, or a flag byte other than 0 or 1.
    BadTag(u8),
    /// Bytes remain after a complete message.
    TrailingBytes,
    /// A membership violates the configuration invariants: a duplicate
    /// member id, an empty voter or joint new-voter set, learners
    /// overlapping a voter set, or a joint new set equal to the old set.
    BadMembership,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Truncated => write!(f, "truncated raft message"),
            DecodeError::BadVersion(v) => write!(f, "unsupported raft wire version {v}"),
            DecodeError::BadTag(t) => write!(f, "unknown tag {t} in raft message"),
            DecodeError::TrailingBytes => write!(f, "trailing bytes after raft message"),
            DecodeError::BadMembership => write!(f, "invalid membership in raft message"),
        }
    }
}

impl std::error::Error for DecodeError {}

const PRE_VOTE: u8 = 0;
const PRE_VOTE_RESP: u8 = 1;
const VOTE: u8 = 2;
const VOTE_RESP: u8 = 3;
const APPEND: u8 = 4;
const APPEND_RESP: u8 = 5;
const SNAPSHOT: u8 = 6;
const SNAPSHOT_RESP: u8 = 9;
const READ_PROBE: u8 = 7;
const READ_PROBE_RESP: u8 = 8;
const TIMEOUT_NOW: u8 = 10;

impl Message {
    /// Encode as `VERSION` followed by the message fields.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.push(VERSION);
        put_u64(&mut w, self.from);
        put_u64(&mut w, self.to);
        put_u64(&mut w, self.term);
        match &self.body {
            Body::PreVote {
                last_index,
                last_term,
            } => {
                w.push(PRE_VOTE);
                put_u64(&mut w, *last_index);
                put_u64(&mut w, *last_term);
            }
            Body::PreVoteResp { granted } => {
                w.push(PRE_VOTE_RESP);
                w.push(*granted as u8);
            }
            Body::Vote {
                last_index,
                last_term,
            } => {
                w.push(VOTE);
                put_u64(&mut w, *last_index);
                put_u64(&mut w, *last_term);
            }
            Body::VoteResp { granted } => {
                w.push(VOTE_RESP);
                w.push(*granted as u8);
            }
            Body::Append {
                prev_index,
                prev_term,
                entries,
                commit,
            } => {
                w.push(APPEND);
                put_u64(&mut w, *prev_index);
                put_u64(&mut w, *prev_term);
                put_u64(&mut w, *commit);
                put_u32(&mut w, entries.len());
                for e in entries {
                    put_entry(&mut w, e);
                }
            }
            Body::AppendResp { success, index } => {
                w.push(APPEND_RESP);
                w.push(*success as u8);
                put_u64(&mut w, *index);
            }
            Body::SnapshotChunk(c) => {
                w.push(SNAPSHOT);
                put_u64(&mut w, c.index);
                put_u64(&mut w, c.term);
                put_membership(&mut w, &c.membership);
                put_u64(&mut w, c.offset);
                put_u64(&mut w, c.total);
                put_bytes(&mut w, &c.data);
            }
            Body::SnapshotResp {
                index,
                term,
                received,
                gap,
                done,
            } => {
                w.push(SNAPSHOT_RESP);
                put_u64(&mut w, *index);
                put_u64(&mut w, *term);
                put_u64(&mut w, *received);
                w.push(*gap as u8);
                w.push(*done as u8);
            }
            Body::ReadProbe { seq } => {
                w.push(READ_PROBE);
                put_u64(&mut w, *seq);
            }
            Body::ReadProbeResp { seq } => {
                w.push(READ_PROBE_RESP);
                put_u64(&mut w, *seq);
            }
            Body::TimeoutNow => {
                w.push(TIMEOUT_NOW);
            }
        }
        w
    }

    /// Decode a message produced by [`Message::encode`]. Malformed input of
    /// any kind returns an error; this function does not panic.
    pub fn decode(bytes: &[u8]) -> Result<Message, DecodeError> {
        let mut r = Reader { bytes, version: 0 };
        let v = r.u8()?;
        if !(1..=VERSION).contains(&v) {
            return Err(DecodeError::BadVersion(v));
        }
        r.version = v;
        let from = r.u64()?;
        let to = r.u64()?;
        let term = r.u64()?;
        let body = match r.u8()? {
            PRE_VOTE => Body::PreVote {
                last_index: r.u64()?,
                last_term: r.u64()?,
            },
            PRE_VOTE_RESP => Body::PreVoteResp { granted: r.flag()? },
            VOTE => Body::Vote {
                last_index: r.u64()?,
                last_term: r.u64()?,
            },
            VOTE_RESP => Body::VoteResp { granted: r.flag()? },
            APPEND => {
                let prev_index = r.u64()?;
                let prev_term = r.u64()?;
                let commit = r.u64()?;
                let n = r.count(ENTRY_MIN)?;
                let mut entries = Vec::with_capacity(n);
                for _ in 0..n {
                    entries.push(r.entry()?);
                }
                Body::Append {
                    prev_index,
                    prev_term,
                    entries,
                    commit,
                }
            }
            APPEND_RESP => Body::AppendResp {
                success: r.flag()?,
                index: r.u64()?,
            },
            SNAPSHOT => {
                let index = r.u64()?;
                let term = r.u64()?;
                let membership = r.membership()?;
                if r.version >= 3 {
                    Body::SnapshotChunk(SnapshotChunk {
                        index,
                        term,
                        membership,
                        offset: r.u64()?,
                        total: r.u64()?,
                        data: r.bytes()?,
                    })
                } else {
                    // Versions 1/2 sent the whole snapshot in one message;
                    // it is a single complete chunk.
                    let data = r.bytes()?;
                    Body::SnapshotChunk(SnapshotChunk {
                        index,
                        term,
                        membership,
                        offset: 0,
                        total: data.len() as u64,
                        data,
                    })
                }
            }
            SNAPSHOT_RESP if r.version >= 3 => Body::SnapshotResp {
                index: r.u64()?,
                term: r.u64()?,
                received: r.u64()?,
                gap: r.flag()?,
                done: r.flag()?,
            },
            TIMEOUT_NOW if r.version >= 4 => Body::TimeoutNow,
            READ_PROBE => Body::ReadProbe { seq: r.u64()? },
            READ_PROBE_RESP => Body::ReadProbeResp { seq: r.u64()? },
            t => return Err(DecodeError::BadTag(t)),
        };
        if !r.bytes.is_empty() {
            return Err(DecodeError::TrailingBytes);
        }
        Ok(Message {
            from,
            to,
            term,
            body,
        })
    }
}

/// Smallest encoded entry: term, index, data length, conf flag.
const ENTRY_MIN: usize = 8 + 8 + 4 + 1;

fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_be_bytes());
}

fn put_u32(w: &mut Vec<u8>, n: usize) {
    // A count above u32::MAX cannot occur for a message that fits in memory
    // on the 64-bit targets we support; fail loudly rather than truncate.
    w.extend_from_slice(&u32::try_from(n).expect("length exceeds u32").to_be_bytes());
}

fn put_bytes(w: &mut Vec<u8>, b: &[u8]) {
    put_u32(w, b.len());
    w.extend_from_slice(b);
}

fn put_set(w: &mut Vec<u8>, s: &BTreeSet<NodeId>) {
    put_u32(w, s.len());
    for id in s {
        put_u64(w, *id);
    }
}

fn put_membership(w: &mut Vec<u8>, m: &Membership) {
    put_set(w, &m.voters);
    put_set(w, &m.learners);
    match &m.new_voters {
        None => w.push(0),
        Some(new) => {
            w.push(1);
            put_set(w, new);
        }
    }
}

fn put_entry(w: &mut Vec<u8>, e: &Entry) {
    put_u64(w, e.term);
    put_u64(w, e.index);
    put_bytes(w, &e.data);
    match &e.conf {
        None => w.push(0),
        Some(m) => {
            w.push(1);
            put_membership(w, m);
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    /// Wire version of the message being decoded (1 to [`VERSION`]).
    version: u8,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], DecodeError> {
        if self.bytes.len() < n {
            return Err(DecodeError::Truncated);
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.take(1)?[0])
    }

    fn flag(&mut self) -> Result<bool, DecodeError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(DecodeError::BadTag(t)),
        }
    }

    fn u32(&mut self) -> Result<u32, DecodeError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, DecodeError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_be_bytes(a))
    }

    /// An element count whose elements take at least `min` bytes each. A count
    /// the remaining input cannot hold is rejected before anything is
    /// allocated.
    fn count(&mut self, min: usize) -> Result<usize, DecodeError> {
        let n = self.u32()? as usize;
        if n.checked_mul(min)
            .is_none_or(|need| need > self.bytes.len())
        {
            return Err(DecodeError::Truncated);
        }
        Ok(n)
    }

    fn bytes(&mut self) -> Result<Vec<u8>, DecodeError> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }

    fn set(&mut self) -> Result<BTreeSet<NodeId>, DecodeError> {
        let n = self.count(8)?;
        let mut s = BTreeSet::new();
        for _ in 0..n {
            if !s.insert(self.u64()?) {
                return Err(DecodeError::BadMembership);
            }
        }
        Ok(s)
    }

    fn membership(&mut self) -> Result<Membership, DecodeError> {
        let voters = self.set()?;
        let learners = self.set()?;
        // Version 1 memberships end here and are never joint.
        let new_voters = if self.version >= 2 && self.flag()? {
            Some(self.set()?)
        } else {
            None
        };
        let m = Membership {
            voters,
            learners,
            new_voters,
        };
        if m.is_valid() {
            Ok(m)
        } else {
            Err(DecodeError::BadMembership)
        }
    }

    fn entry(&mut self) -> Result<Entry, DecodeError> {
        let term: Term = self.u64()?;
        let index: Index = self.u64()?;
        let data = self.bytes()?;
        let conf = if self.flag()? {
            Some(self.membership()?)
        } else {
            None
        };
        Ok(Entry {
            term,
            index,
            data,
            conf,
        })
    }
}
