//! The search tree's nodes, kept in a pool that many threads share without locks.
//!
//! Nodes are addressed by a `u32` index. The pool grows in chunks of 65,536 nodes (2 MB) as the search needs them, up to
//! a fixed number of nodes; after that no more children can be created and the search carries on in the tree it has.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU8, Ordering::*};
use std::sync::OnceLock;

const CHUNK_BITS: u32 = 16;
const CHUNK: usize = 1 << CHUNK_BITS;

/// the fixed-point scale of a node's total score: a playout result of 1 adds `SCALE`
pub(crate) const SCALE: f64 = (1u64 << 20) as f64;

/// `Node::state`
pub(crate) const UNEXPANDED: u8 = 0;
pub(crate) const EXPANDING: u8 = 1;
pub(crate) const EXPANDED: u8 = 2;

/// `Node::priors`: whether the policy network has given this node's children their priors yet
pub(crate) const PRIORS_PENDING: u8 = 0;
pub(crate) const PRIORS_COMPUTING: u8 = 1;
pub(crate) const PRIORS_DONE: u8 = 2;

/// `Node::proven`: the proved value for the player to move in the node
pub(crate) const UNKNOWN: u8 = 0;
const PROVEN_WIN: u8 = 1;
const PROVEN_DRAW: u8 = 2;
const PROVEN_LOSS: u8 = 3;

/// One node: the position after `mv` was played from its parent. 32 bytes.
///
/// Every field is an atomic. The ones that are written once before the node is published (`mv`, `prior`, and the
/// children fields before `state` turns `EXPANDED`) are read with the acquire/release pair on `state` and on the chunk.
#[derive(Default)]
pub(crate) struct Node {
    pub visits: AtomicU32,
    pub virtual_loss: AtomicU32,
    /// the sum of the playout results, from the point of view of the player to move here, times [`SCALE`]
    pub score: AtomicI64,
    pub first_child: AtomicU32,
    /// the policy network's probability for `mv`, as f32 bits (only meaningful when the search has a policy network)
    pub prior: AtomicU32,
    pub mv: AtomicU8,
    pub child_count: AtomicU8,
    pub proven: AtomicU8,
    pub state: AtomicU8,
    /// PRIORS_PENDING (children still on equal priors), PRIORS_COMPUTING or PRIORS_DONE; only with a policy network
    pub priors: AtomicU8,
}

impl Node {
    /// copies every field of `other` into this node; only while no search is running
    pub fn copy_from(&self, other: &Node) {
        self.visits.store(other.visits.load(Relaxed), Relaxed);
        self.virtual_loss.store(other.virtual_loss.load(Relaxed), Relaxed);
        self.score.store(other.score.load(Relaxed), Relaxed);
        self.prior.store(other.prior.load(Relaxed), Relaxed);
        self.mv.store(other.mv.load(Relaxed), Relaxed);
        self.proven.store(other.proven.load(Relaxed), Relaxed);
        let priors = other.priors.load(Relaxed);
        self.priors.store(if priors == PRIORS_DONE { PRIORS_DONE } else { PRIORS_PENDING }, Relaxed);
        // children are wired up by the caller; a node caught half expanded is simply unexpanded
        let state = other.state.load(Relaxed);
        self.state.store(if state == EXPANDED { EXPANDED } else { UNEXPANDED }, Relaxed);
        self.child_count.store(if state == EXPANDED { other.child_count.load(Relaxed) } else { 0 }, Relaxed);
    }

    /// the proved value for the player to move here: 1 won, 0 drawn, -1 lost
    #[inline]
    pub fn proven(&self) -> Option<i8> {
        match self.proven.load(Acquire) {
            PROVEN_WIN => Some(1),
            PROVEN_DRAW => Some(0),
            PROVEN_LOSS => Some(-1),
            _ => None,
        }
    }

    /// records a proved value once; returns true if this call set it. A proof never changes afterwards.
    #[inline]
    pub fn set_proven(&self, value: i8) -> bool {
        let code = match value {
            1 => PROVEN_WIN,
            0 => PROVEN_DRAW,
            -1 => PROVEN_LOSS,
            _ => unreachable!("a proved value is 1, 0 or -1"),
        };
        self.proven.compare_exchange(UNKNOWN, code, AcqRel, Acquire).is_ok()
    }

    #[inline]
    pub fn prior(&self) -> f32 {
        f32::from_bits(self.prior.load(Relaxed))
    }

    /// visits including the playouts other threads are busy with
    #[inline]
    pub fn effective_visits(&self) -> u32 {
        self.visits.load(Relaxed) + self.virtual_loss.load(Relaxed)
    }

    /// the total score including a pretend loss for the player to move here (a win for the parent's opponent, so +1 on
    /// this scale) for every playout in flight; that is what makes busy paths unattractive to other threads
    #[inline]
    pub fn effective_score(&self) -> f64 {
        self.score.load(Relaxed) as f64 / SCALE + f64::from(self.virtual_loss.load(Relaxed))
    }

    #[inline]
    pub fn total_score(&self) -> f64 {
        self.score.load(Relaxed) as f64 / SCALE
    }
}

pub(crate) struct Arena {
    chunks: Box<[OnceLock<Box<[Node]>>]>,
    next: AtomicU32,
    capacity: u32,
    full: AtomicBool,
}

impl Arena {
    /// a pool for up to `max_nodes` nodes (rounded up to whole chunks, at least one chunk, at most 2^32 - 1)
    pub fn new(max_nodes: usize) -> Arena {
        let chunks = max_nodes.clamp(1, u32::MAX as usize).div_ceil(CHUNK).min((u32::MAX as usize) / CHUNK);
        Arena {
            chunks: (0..chunks).map(|_| OnceLock::new()).collect(),
            next: AtomicU32::new(0),
            capacity: (chunks * CHUNK) as u32,
            full: AtomicBool::new(false),
        }
    }

    /// reserves `n` consecutive nodes (all zero), or `None` once the pool is full
    pub fn alloc(&self, n: u32) -> Option<u32> {
        if self.full.load(Relaxed) {
            return None;
        }
        let start = self.next.fetch_add(n, Relaxed);
        if u64::from(start) + u64::from(n) > u64::from(self.capacity) {
            self.full.store(true, Relaxed);
            return None;
        }
        let (first_chunk, last_chunk) = ((start >> CHUNK_BITS) as usize, ((start + n - 1) >> CHUNK_BITS) as usize);
        for chunk in &self.chunks[first_chunk..=last_chunk] {
            chunk.get_or_init(|| (0..CHUNK).map(|_| Node::default()).collect());
        }
        Some(start)
    }

    /// # Panics
    /// if the node was never allocated
    #[inline]
    pub fn get(&self, index: u32) -> &Node {
        let chunk = self.chunks[(index >> CHUNK_BITS) as usize].get().expect("node was allocated");
        &chunk[(index as usize) & (CHUNK - 1)]
    }

    /// how many nodes are in use
    pub fn used(&self) -> usize {
        (self.next.load(Relaxed).min(self.capacity)) as usize
    }

    pub fn capacity(&self) -> usize {
        self.capacity as usize
    }

    pub fn is_full(&self) -> bool {
        self.full.load(Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_is_32_bytes() {
        assert_eq!(std::mem::size_of::<Node>(), 32);
    }

    #[test]
    fn allocations_are_consecutive_and_zeroed_and_may_span_chunks() {
        let arena = Arena::new(3 * CHUNK);
        assert_eq!(arena.capacity(), 3 * CHUNK);
        let a = arena.alloc(10).unwrap();
        assert_eq!(a, 0);
        let b = arena.alloc(CHUNK as u32).unwrap(); // 10 .. CHUNK + 10, crosses into the second chunk
        assert_eq!(b, 10);
        for i in [b, b + CHUNK as u32 - 1] {
            assert_eq!(arena.get(i).visits.load(Relaxed), 0);
            assert_eq!(arena.get(i).proven(), None);
        }
        assert_eq!(arena.used(), CHUNK + 10);
    }

    #[test]
    fn a_full_pool_refuses_and_stays_full() {
        let arena = Arena::new(1);
        assert_eq!(arena.capacity(), CHUNK, "rounded up to a chunk");
        assert!(arena.alloc(CHUNK as u32 - 5).is_some());
        assert!(arena.alloc(10).is_none());
        assert!(arena.is_full());
        assert!(arena.alloc(1).is_none(), "no more allocations once full, even ones that would fit");
        assert_eq!(arena.used(), CHUNK);
    }

    #[test]
    fn a_proof_is_set_once() {
        let node = Node::default();
        assert!(node.set_proven(-1));
        assert!(!node.set_proven(1));
        assert_eq!(node.proven(), Some(-1));
    }

    #[test]
    fn virtual_losses_make_a_node_look_better_for_its_mover() {
        let node = Node::default();
        node.visits.store(4, Relaxed);
        node.score.store((-2.0 * SCALE) as i64, Relaxed);
        assert_eq!(node.effective_score(), -2.0);
        node.virtual_loss.store(2, Relaxed);
        assert_eq!(node.effective_visits(), 6);
        assert_eq!(node.effective_score(), 0.0);
    }

    #[test]
    fn many_threads_allocate_without_overlap() {
        let arena = Arena::new(8 * CHUNK);
        let starts: Vec<u32> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| s.spawn(|| (0..1000).filter_map(|_| arena.alloc(7)).collect::<Vec<u32>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut sorted = starts.clone();
        sorted.sort_unstable();
        assert_eq!(sorted.len(), 8000);
        assert!(sorted.windows(2).all(|w| w[1] - w[0] >= 7), "blocks overlap");
    }
}
