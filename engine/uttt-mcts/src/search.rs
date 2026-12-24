//! The tree search. See the crate documentation for the conventions.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Arc;

use uttt_core::{Board, Move, Outcome, CELLS, INPUT_SIZE};
use uttt_nn::{Network, Scratch};

use crate::arena::{Arena, Node, EXPANDED, EXPANDING, PRIORS_COMPUTING, PRIORS_DONE, PRIORS_PENDING, SCALE, UNEXPANDED};
use crate::rollout::rollout;
use crate::stupidity::{self, MoveStat};
use crate::Rng;

/// how strongly a settled outcome outweighs an estimated one during selection: big enough to beat any average plus
/// exploration bonus, finite so that a node all of whose children are lost still picks one
const PROVEN_SCORE_WEIGHT: f64 = 1e6;

/// The knobs of a search. The defaults are the Java engine's.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchConfig {
    /// the UCB1 exploration constant. Scores run from -1 to 1, so 1.4 is the textbook sqrt(2) on a 0..1 scale.
    pub c: f64,
    /// how strongly a policy network prior pulls the search towards a move (PUCT), only with a policy network
    pub policy_c: f64,
    /// how often a playout takes a win or blocks one instead of playing at random
    pub rollout_heuristic: f64,
    /// the most nodes the tree may hold (32 bytes each); after that the search goes on in the tree it has
    pub max_nodes: usize,
    /// the weakness slider, 0 (full strength) to 100, see [`crate::stupidity`]
    pub stupidity: u32,
    /// where the search threads' random numbers come from; one thread and a fixed seed make a search reproducible
    pub seed: u64,
    /// with a policy network: a node's children start on equal priors and the network is asked only once the node has
    /// this many visits (0: at once, when the node is expanded). Most expanded nodes are hardly visited, so a delay saves
    /// most network calls; the root always gets its priors at once.
    pub prior_delay: u32,
    /// Additional policy exploration per unit of ln(1 + parent visits / 1024).
    /// Zero keeps the policy exploration constant throughout the search.
    pub growing_exploration: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig { c: 1.4, policy_c: 2.5, rollout_heuristic: 0.9, max_nodes: 1 << 24, stupidity: 0, seed: 0x5EED, prior_delay: 32, growing_exploration: 0.0 }
    }
}

/// Why a search could not be set up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchError {
    /// the game is already over, there is nothing to search
    GameOver,
    /// a value network must give 1 number
    ValueNetworkShape(usize),
    /// a policy network must give one number per cell
    PolicyNetworkShape(usize),
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SearchError::GameOver => write!(f, "the game is over, there is nothing to search"),
            SearchError::ValueNetworkShape(n) => write!(f, "the value network returns {n} values but 1 is needed"),
            SearchError::PolicyNetworkShape(n) => write!(f, "the policy network returns {n} values but {CELLS} are needed"),
        }
    }
}

impl std::error::Error for SearchError {}

/// What the search knows about one move of the root.
#[derive(Clone, Debug, PartialEq)]
pub struct ChildStats {
    pub mv: Move,
    pub visits: u32,
    /// the average result for the player making the move, -1 to 1 (0 if never visited)
    pub value: f64,
    /// the proved result for the player making the move: 1 won, 0 drawn, -1 lost
    pub proven: Option<i8>,
    /// the policy network's probability for the move, if there is a policy network
    pub prior: Option<f32>,
}

/// A snapshot of a search, for the UI, the protocol and the tests.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchStats {
    pub iterations: u64,
    /// the deepest a single iteration went below the root
    pub max_depth: u32,
    pub nodes: usize,
    /// the most nodes the tree may hold
    pub node_capacity: usize,
    /// true once the node pool ran out and the tree stopped growing
    pub tree_full: bool,
    pub root_visits: u32,
    /// the average result for the player to move at the root, -1 to 1
    pub root_value: f64,
    /// the proved result for the player to move at the root
    pub proven: Option<i8>,
    /// in move order
    pub children: Vec<ChildStats>,
    /// the line the search expects: the most visited (or proven winning) move at each level
    pub principal_variation: Vec<Move>,
}

/// The per-thread state of a search: random numbers, the path of the current iteration and network buffers. Make one
/// per thread with [`Search::worker`].
pub struct Worker {
    rng: Rng,
    path: Vec<u32>,
    encoded: [f32; INPUT_SIZE],
    policy_scratch: Option<Scratch>,
    value_scratch: Option<Scratch>,
}

impl Worker {
    /// the worker's random numbers, for [`Search::choose_move`]
    pub fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }
}

/// A Monte Carlo tree search of one position, shared by any number of threads.
///
/// Typical use: [`Search::new`], then [`Search::run`] (native; it starts the threads and stops them after the time or
/// iteration budget), then [`Search::choose_move`] or [`Search::best_move`] and [`Search::stats`]. Where threads are made
/// by someone else (WebAssembly workers), give each thread a [`Search::worker`] and call [`Search::run_worker`], and
/// end the search with [`Search::stop`].
pub struct Search {
    arena: Arena,
    /// the node of the position being searched; it moves down the tree when the search is reused for a later position
    root: u32,
    root_board: Board,
    config: SearchConfig,
    policy: Option<Arc<Network>>,
    value: Option<Arc<Network>>,
    iterations: AtomicU64,
    max_depth: AtomicU32,
    stop: AtomicBool,
    workers_made: AtomicU64,
}

impl Search {
    /// prepares a search of `board`. The root is expanded at once, so a move that wins on the spot is known before the
    /// first iteration.
    pub fn new(
        board: Board,
        config: SearchConfig,
        policy: Option<Arc<Network>>,
        value: Option<Arc<Network>>,
    ) -> Result<Search, SearchError> {
        if board.is_over() {
            return Err(SearchError::GameOver);
        }
        if let Some(v) = &value {
            if v.output_size() != 1 {
                return Err(SearchError::ValueNetworkShape(v.output_size()));
            }
        }
        if let Some(p) = &policy {
            if p.output_size() != CELLS {
                return Err(SearchError::PolicyNetworkShape(p.output_size()));
            }
        }
        let arena = Arena::new(config.max_nodes.max(CELLS + 1));
        let root = arena.alloc(1).expect("room for the root");
        let search = Search {
            arena,
            root,
            root_board: board,
            config,
            policy,
            value,
            iterations: AtomicU64::new(0),
            max_depth: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            workers_made: AtomicU64::new(0),
        };
        let mut worker = search.worker();
        search.arena.get(root).state.store(EXPANDING, Relaxed);
        assert!(search.expand(root, &board, &mut worker, true), "room for the root's children");
        search.update_proof(root);
        Ok(search)
    }

    pub fn board(&self) -> &Board {
        &self.root_board
    }

    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    /// the state one thread needs; each worker gets its own random number stream derived from the seed
    pub fn worker(&self) -> Worker {
        let n = self.workers_made.fetch_add(1, Relaxed);
        Worker {
            rng: Rng::new(self.config.seed ^ n.wrapping_mul(0xD1B5_4A32_D192_ED03)),
            path: Vec::with_capacity(96),
            encoded: [0.0; INPUT_SIZE],
            policy_scratch: self.policy.as_ref().map(|p| p.scratch()),
            value_scratch: self.value.as_ref().map(|v| v.scratch()),
        }
    }

    /// true once the outcome of the root is proved; more iterations cannot change anything then
    pub fn is_settled(&self) -> bool {
        self.arena.get(self.root).proven().is_some()
    }

    /// reuses this search for `target`, a position one or two moves after the one searched: the node of that position
    /// becomes the root, with everything the search found below it. Returns false (and changes nothing) if `target` is not
    /// in the tree that close to the root, or the game is over; the caller then starts a new search.
    ///
    /// The iteration count and depth start again from 0, so an iteration limit counts new work; visits and proofs carry
    /// over. Once the node pool is half full the tree is trimmed to the new root's subtree ([`Search::compact`]): what is no
    /// longer reachable gives its memory back.
    pub fn advance_to(&mut self, target: &Board) -> bool {
        if target.is_over() {
            return false;
        }
        if *target == self.root_board {
            self.reset_counters();
            return true;
        }
        let mut frontier = vec![(self.root, self.root_board)];
        for _ in 0..2 {
            let mut next = Vec::new();
            for (index, board) in frontier {
                for child in self.children(index) {
                    let mut after = board;
                    after.play(Move::new(self.arena.get(child).mv.load(Relaxed) as usize));
                    if after == *target {
                        return self.reroot(child, after);
                    }
                    next.push((child, after));
                }
            }
            frontier = next;
        }
        false
    }

    fn reroot(&mut self, index: u32, board: Board) -> bool {
        let node = self.arena.get(index);
        if node.state.load(Acquire) != EXPANDED {
            // a position the search reached but never expanded: expand it now, as a new search expands its root
            if node.state.compare_exchange(UNEXPANDED, EXPANDING, Acquire, Relaxed).is_err() {
                return false;
            }
            let mut worker = self.worker();
            if !self.expand(index, &board, &mut worker, true) {
                return false; // the node pool is full
            }
            self.update_proof(index);
        } else if node.priors.compare_exchange(PRIORS_PENDING, PRIORS_COMPUTING, AcqRel, Relaxed).is_ok() {
            // the new root gets its priors at once, whatever the delay
            let mut worker = self.worker();
            self.compute_priors(index, &board, &mut worker);
        }
        self.root = index;
        self.root_board = board;
        // trim once the dead branches start to matter: the move itself stays instant, and the pool never fills past half
        // with positions that can no longer be reached
        if self.arena.used() > self.arena.capacity() / 2 {
            self.compact();
        }
        self.reset_counters();
        true
    }

    /// trims the tree to the root's subtree: copies it into a fresh node pool (children stay side by side) and drops the old
    /// one, so the positions no longer reachable from the root give their memory back. Costs time in proportion to what is
    /// kept (about 50 ms per million nodes natively); [`Search::advance_to`] calls it once the pool is half full.
    pub fn compact(&mut self) {
        let fresh = Arena::new(self.arena.capacity());
        let new_root = fresh.alloc(1).expect("room for the root");
        fresh.get(new_root).copy_from(self.arena.get(self.root));
        let mut queue = std::collections::VecDeque::from([(self.root, new_root)]);
        while let Some((old, new)) = queue.pop_front() {
            let (old_node, new_node) = (self.arena.get(old), fresh.get(new));
            if new_node.state.load(Relaxed) != EXPANDED {
                continue;
            }
            let count = u32::from(old_node.child_count.load(Relaxed));
            let first_old = old_node.first_child.load(Relaxed);
            let first_new = fresh.alloc(count).expect("the subtree fits: it came from a pool of the same size");
            for i in 0..count {
                fresh.get(first_new + i).copy_from(self.arena.get(first_old + i));
                queue.push_back((first_old + i, first_new + i));
            }
            new_node.first_child.store(first_new, Relaxed);
        }
        self.arena = fresh;
        self.root = new_root;
    }

    fn reset_counters(&mut self) {
        self.iterations.store(0, Relaxed);
        self.max_depth.store(0, Relaxed);
        self.stop.store(false, Relaxed);
    }

    pub fn iterations(&self) -> u64 {
        self.iterations.load(Relaxed)
    }

    /// asks every worker to finish its current iteration and return
    pub fn stop(&self) {
        self.stop.store(true, Relaxed);
    }

    /// runs iterations on the calling thread until [`Search::stop`] is called, the root is settled, or the search as a
    /// whole has done `max_iterations`
    pub fn run_worker(&self, worker: &mut Worker, max_iterations: Option<u64>) {
        while !self.stop.load(Relaxed) {
            if self.is_settled() {
                self.stop();
                break;
            }
            if max_iterations.is_some_and(|max| self.iterations() >= max) {
                break;
            }
            self.iterate(worker);
        }
    }

    /// searches with `threads` threads until `time` has passed, `max_iterations` are done or the root is settled,
    /// whichever comes first. At least one of the two limits must be given.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(&self, threads: usize, time: Option<std::time::Duration>, max_iterations: Option<u64>) {
        use std::time::Instant;
        assert!(time.is_some() || max_iterations.is_some(), "a search needs a time or an iteration limit");
        self.stop.store(false, Relaxed);
        let deadline = time.map(|t| Instant::now() + t);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads.max(1))
                .map(|_| {
                    s.spawn(|| {
                        let mut worker = self.worker();
                        self.run_worker(&mut worker, max_iterations);
                    })
                })
                .collect();
            if let Some(deadline) = deadline {
                loop {
                    let now = Instant::now();
                    if now >= deadline || handles.iter().all(|h| h.is_finished()) {
                        break;
                    }
                    std::thread::sleep((deadline - now).min(std::time::Duration::from_millis(1)));
                }
                self.stop();
            }
        });
    }

    /// one iteration: walk down the tree by UCB1/PUCT, expand the leaf reached (on its second visit), evaluate a position
    /// with a playout or the value network, and book the result on the path with alternating signs.
    pub fn iterate(&self, w: &mut Worker) {
        w.path.clear();
        let mut board = self.root_board;
        let mut index = self.root;
        self.enter(index, &mut w.path);
        loop {
            let node = self.arena.get(index);
            if node.state.load(Acquire) != EXPANDED || node.child_count.load(Relaxed) == 0 {
                break;
            }
            if self.policy.is_some()
                && node.priors.load(Relaxed) == PRIORS_PENDING
                && node.visits.load(Relaxed) >= self.config.prior_delay
                && node.priors.compare_exchange(PRIORS_PENDING, PRIORS_COMPUTING, AcqRel, Relaxed).is_ok()
            {
                // the node has proven worth a network call: its children get their real priors now
                self.compute_priors(index, &board, w);
            }
            index = self.select(node);
            self.enter(index, &mut w.path);
            board.play(Move::new(self.arena.get(index).mv.load(Relaxed) as usize));
        }
        self.max_depth.fetch_max((w.path.len() - 1) as u32, Relaxed);

        let leaf = self.arena.get(index);
        let score = if let Some(p) = leaf.proven() {
            f64::from(p) // settled: playing it out again would only add noise
        } else if board.is_over() {
            // children are created settled, so this only happens to a node nobody settled yet (cannot really occur)
            let v = terminal_value(&board);
            if leaf.set_proven(v) {
                self.propagate(&w.path);
            }
            f64::from(v)
        } else if leaf.visits.load(Relaxed) == 0 {
            self.evaluate(&board, w)
        } else {
            if leaf.state.load(Relaxed) == UNEXPANDED
                && leaf.state.compare_exchange(UNEXPANDED, EXPANDING, Acquire, Relaxed).is_ok()
                && self.expand(index, &board, w, false)
                && self.update_proof(index)
            {
                // expanding settled this node (a child wins on the spot, or every move is settled): tell the ancestors
                // now. The Java engine did not, so its solver never saw two-move combinations.
                self.propagate(&w.path);
            }
            if let Some(p) = leaf.proven() {
                f64::from(p)
            } else if leaf.state.load(Acquire) == EXPANDED && leaf.child_count.load(Relaxed) > 0 {
                // play out a random child rather than the first one, so move order does not bias the search
                let count = leaf.child_count.load(Relaxed) as usize;
                let child_index = leaf.first_child.load(Relaxed) + w.rng.below(count) as u32;
                self.enter(child_index, &mut w.path);
                let child = self.arena.get(child_index);
                match child.proven() {
                    Some(p) => f64::from(p),
                    None => {
                        board.play(Move::new(child.mv.load(Relaxed) as usize));
                        self.evaluate(&board, w)
                    }
                }
            } else {
                // another thread is expanding it, or the tree is full: evaluate the leaf itself
                self.evaluate(&board, w)
            }
        };
        self.back_propagate(&w.path, score);
        self.iterations.fetch_add(1, Relaxed);
    }

    /// puts a node on the path of the current iteration, with a virtual loss so other threads look elsewhere
    #[inline]
    fn enter(&self, index: u32, path: &mut Vec<u32>) {
        self.arena.get(index).virtual_loss.fetch_add(1, Relaxed);
        path.push(index);
    }

    /// the child to walk into: UCB1, or PUCT with the policy network's priors
    fn select(&self, parent: &Node) -> u32 {
        let first = parent.first_child.load(Relaxed);
        let count = u32::from(parent.child_count.load(Relaxed));
        let parent_visits = f64::from(parent.effective_visits().max(1));
        let (log_parent, sqrt_parent) = (parent_visits.ln(), parent_visits.sqrt());
        let with_priors = self.policy.is_some();
        let mut policy_c = self.config.policy_c;
        if with_priors && self.config.growing_exploration != 0.0 {
            policy_c += self.config.growing_exploration * (parent_visits / 1024.0).ln_1p();
        }
        let mut best = (f64::NEG_INFINITY, first);
        for index in first..first + count {
            let child = self.arena.get(index);
            let ucb = if let Some(p) = child.proven() {
                // a proved win for us is the only move worth looking at and a proved loss never is
                -f64::from(p) * PROVEN_SCORE_WEIGHT
            } else {
                let visits = f64::from(child.effective_visits());
                // the child's score is from the opponent's point of view, so it is negated
                if with_priors {
                    let exploitation = if visits > 0.0 { -child.effective_score() / visits } else { 0.0 };
                    exploitation + policy_c * f64::from(child.prior()) * sqrt_parent / (1.0 + visits)
                } else if visits > 0.0 {
                    -child.effective_score() / visits + self.config.c * (log_parent / visits).sqrt()
                } else {
                    f64::INFINITY
                }
            };
            if ucb > best.0 {
                best = (ucb, index);
            }
        }
        best.1
    }

    /// creates the children of a node whose state this thread moved to EXPANDING. Children that end the game are created
    /// settled. With a policy network every child gets its prior (one network call per expansion). Returns false (and
    /// leaves the node unexpanded) when the node pool is full.
    fn expand(&self, index: u32, board: &Board, w: &mut Worker, eager_priors: bool) -> bool {
        let node = self.arena.get(index);
        let moves = board.legal_moves();
        let Some(first) = self.arena.alloc(moves.len() as u32) else {
            node.state.store(UNEXPANDED, Release);
            return false;
        };
        let uniform = (1.0 / moves.len() as f32).to_bits();
        for (i, &m) in moves.iter().enumerate() {
            let child = self.arena.get(first + i as u32);
            child.mv.store(m.cell() as u8, Relaxed);
            child.prior.store(uniform, Relaxed);
            let mut after = *board;
            after.play(m);
            if after.is_over() {
                child.set_proven(terminal_value(&after));
            }
        }
        node.first_child.store(first, Relaxed);
        node.child_count.store(moves.len() as u8, Relaxed);
        if self.policy.is_some() && (eager_priors || self.config.prior_delay == 0) {
            node.priors.store(PRIORS_COMPUTING, Relaxed);
            self.compute_priors_of(first, &moves, board, w);
            node.priors.store(PRIORS_DONE, Release);
        }
        node.state.store(EXPANDED, Release);
        true
    }

    /// asks the policy network about the position of an expanded node and gives its children their priors (the node's
    /// priors state must be PRIORS_COMPUTING, claimed by this thread)
    fn compute_priors(&self, index: u32, board: &Board, w: &mut Worker) {
        let node = self.arena.get(index);
        let moves = board.legal_moves();
        debug_assert_eq!(usize::from(node.child_count.load(Relaxed)), moves.len());
        self.compute_priors_of(node.first_child.load(Relaxed), &moves, board, w);
        node.priors.store(PRIORS_DONE, Release);
    }

    /// the network's probabilities for the moves, renormalised over them, stored on the children starting at `first`
    fn compute_priors_of(&self, first: u32, moves: &uttt_core::MoveList, board: &Board, w: &mut Worker) {
        let (Some(policy), Some(scratch)) = (&self.policy, w.policy_scratch.as_mut()) else { return };
        board.encode_into(&mut w.encoded);
        let out = policy.forward(&w.encoded, scratch);
        let sum: f32 = moves.iter().map(|m| out[m.cell()].max(0.0)).sum();
        for (i, m) in moves.iter().enumerate() {
            // a uniform prior if the network gave nothing usable, so the search still works
            let prior = if sum > 0.0 { out[m.cell()].max(0.0) / sum } else { 1.0 / moves.len() as f32 };
            self.arena.get(first + i as u32).prior.store(prior.to_bits(), Relaxed);
        }
    }

    /// settles a node from its children if they allow it (the MCTS-solver rule): a child lost for its mover makes this a
    /// win; if every child is settled this takes the best of them. Returns true if this call settled the node.
    fn update_proof(&self, index: u32) -> bool {
        let node = self.arena.get(index);
        if node.proven().is_some() || node.state.load(Acquire) != EXPANDED {
            return false;
        }
        let first = node.first_child.load(Relaxed);
        let mut best = i8::MIN;
        let mut all_settled = true;
        for child in first..first + u32::from(node.child_count.load(Relaxed)) {
            match self.arena.get(child).proven() {
                Some(p) => best = best.max(-p),
                None => all_settled = false,
            }
        }
        if best == 1 || (all_settled && best != i8::MIN) {
            node.set_proven(best)
        } else {
            false
        }
    }

    /// carries the settling of the last node of `path` up towards the root, as far as it keeps settling ancestors
    fn propagate(&self, path: &[u32]) {
        for &ancestor in path[..path.len() - 1].iter().rev() {
            if !self.update_proof(ancestor) {
                return;
            }
        }
    }

    /// a position's value for the player to move: the value network if there is one, otherwise a playout
    fn evaluate(&self, board: &Board, w: &mut Worker) -> f64 {
        if let (Some(value), Some(scratch)) = (&self.value, w.value_scratch.as_mut()) {
            board.encode_into(&mut w.encoded);
            f64::from(value.forward(&w.encoded, scratch)[0]).clamp(-1.0, 1.0)
        } else {
            rollout(board, self.config.rollout_heuristic, &mut w.rng)
        }
    }

    /// books a result on every node of the path, flipping its sign at every level (each node keeps its score from the
    /// point of view of its own player to move), and releases the virtual losses
    fn back_propagate(&self, path: &[u32], leaf_score: f64) {
        let mut score = leaf_score;
        for &index in path.iter().rev() {
            let node = self.arena.get(index);
            node.visits.fetch_add(1, Relaxed);
            node.score.fetch_add((score * SCALE).round() as i64, Relaxed);
            node.virtual_loss.fetch_sub(1, Relaxed);
            score = -score;
        }
    }

    fn children(&self, index: u32) -> std::ops::Range<u32> {
        let node = self.arena.get(index);
        if node.state.load(Acquire) != EXPANDED {
            return 0..0;
        }
        let first = node.first_child.load(Relaxed);
        first..first + u32::from(node.child_count.load(Relaxed))
    }

    /// the move the search likes best: a proved win if there is one, otherwise the most visited move (by proved value
    /// first once the whole position is settled, since the search stops early then and visits say little)
    pub fn best_move(&self) -> Move {
        let children = self.children(self.root);
        let mv = |i: u32| Move::new(self.arena.get(i).mv.load(Relaxed) as usize);
        if let Some(win) = children.clone().find(|&i| self.arena.get(i).proven() == Some(-1)) {
            return mv(win);
        }
        let best_proven = if self.is_settled() {
            children.clone().filter_map(|i| self.arena.get(i).proven()).map(|p| -p).max()
        } else {
            None
        };
        let mut best: Option<(u32, f64, u32)> = None; // visits, score, index
        for i in children {
            let child = self.arena.get(i);
            if let Some(bp) = best_proven {
                if child.proven().map(|p| -p) != Some(bp) {
                    continue; // known to be worse than the best move found
                }
            }
            let visits = child.visits.load(Relaxed);
            let score = if visits > 0 { -child.total_score() / f64::from(visits) } else { f64::NEG_INFINITY };
            if best.is_none_or(|(bv, bs, _)| visits > bv || (visits == bv && score > bs)) {
                best = Some((visits, score, i));
            }
        }
        mv(best.expect("the root has moves").2)
    }

    /// the move to play: [`Search::best_move`], or with a stupidity above 0 a weaker one drawn by
    /// [`crate::stupidity::choose`]
    pub fn choose_move(&self, rng: &mut Rng) -> Move {
        if self.config.stupidity > 0 {
            let stats: Vec<MoveStat> = self
                .children(self.root)
                .map(|i| {
                    let child = self.arena.get(i);
                    let visits = child.visits.load(Relaxed);
                    let value = match child.proven() {
                        Some(p) => -f64::from(p),
                        None if visits > 0 => -child.total_score() / f64::from(visits),
                        None => -1.0,
                    };
                    MoveStat {
                        mv: Move::new(child.mv.load(Relaxed) as usize),
                        visits,
                        value,
                        proven_win: child.proven() == Some(-1),
                        proven_loss: child.proven() == Some(1),
                    }
                })
                .collect();
            if let Some(m) = stupidity::choose(&stats, self.config.stupidity, rng) {
                return m;
            }
        }
        self.best_move()
    }

    pub fn stats(&self) -> SearchStats {
        let root = self.arena.get(self.root);
        let root_visits = root.visits.load(Relaxed);
        let children = self
            .children(self.root)
            .map(|i| {
                let child = self.arena.get(i);
                let visits = child.visits.load(Relaxed);
                ChildStats {
                    mv: Move::new(child.mv.load(Relaxed) as usize),
                    visits,
                    value: if visits > 0 { -child.total_score() / f64::from(visits) } else { 0.0 },
                    proven: child.proven().map(|p| -p),
                    prior: self.policy.as_ref().map(|_| child.prior()),
                }
            })
            .collect();
        SearchStats {
            iterations: self.iterations(),
            max_depth: self.max_depth.load(Relaxed),
            nodes: self.arena.used(),
            node_capacity: self.arena.capacity(),
            tree_full: self.arena.is_full(),
            root_visits,
            root_value: if root_visits > 0 { root.total_score() / f64::from(root_visits) } else { 0.0 },
            proven: root.proven(),
            children,
            principal_variation: self.principal_variation(),
        }
    }

    fn principal_variation(&self) -> Vec<Move> {
        let mut line = Vec::new();
        let mut index = self.root;
        while line.len() < 40 {
            let children = self.children(index);
            if children.is_empty() {
                break;
            }
            let next = children
                .clone()
                .find(|&i| self.arena.get(i).proven() == Some(-1))
                .or_else(|| children.max_by_key(|&i| self.arena.get(i).visits.load(Relaxed)))
                .unwrap();
            if self.arena.get(next).visits.load(Relaxed) == 0 && self.arena.get(next).proven().is_none() {
                break;
            }
            line.push(Move::new(self.arena.get(next).mv.load(Relaxed) as usize));
            index = next;
        }
        line
    }
}

/// the value of a finished game for the player to move in it (who did not make the last move)
fn terminal_value(board: &Board) -> i8 {
    match board.outcome() {
        Outcome::Win(p) if p == board.to_move() => 1,
        Outcome::Win(_) => -1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// walks the whole tree and checks what must hold once no iteration is in flight. `exact_visits` (single threaded
    /// searches only): a node's visits are its own first playout plus the visits of its children.
    pub(crate) fn check_tree(search: &Search, exact_visits: bool) {
        let mut stack = vec![(search.root, search.root_board)];
        let mut checked = 0;
        while let Some((index, board)) = stack.pop() {
            let node = search.arena.get(index);
            checked += 1;
            assert_eq!(node.virtual_loss.load(Relaxed), 0, "a virtual loss was not released\n{board:?}");
            let visits = node.visits.load(Relaxed);
            if visits > 0 {
                let average = node.total_score() / f64::from(visits);
                assert!((-1.0 - 1e-9..=1.0 + 1e-9).contains(&average), "average {average}\n{board:?}");
            }
            if board.is_over() {
                assert_eq!(node.proven(), Some(terminal_value(&board)), "a finished game must be settled\n{board:?}");
                assert_ne!(node.state.load(Relaxed), EXPANDED);
                continue;
            }
            let children = search.children(index);
            if children.is_empty() {
                continue;
            }
            let moves: Vec<Move> = children.clone().map(|i| Move::new(search.arena.get(i).mv.load(Relaxed) as usize)).collect();
            assert_eq!(moves, board.legal_moves().as_slice(), "children must be the legal moves\n{board:?}");
            let child_visits: u32 = children.clone().map(|i| search.arena.get(i).visits.load(Relaxed)).sum();
            assert!(visits >= child_visits, "{visits} visits but children have {child_visits}\n{board:?}");
            if exact_visits && node.proven().is_none() {
                let own = if index == search.root { 0 } else { 1 };
                assert_eq!(visits, child_visits + own, "\n{board:?}");
            }
            // the solver is complete: a node is settled exactly when its children say so
            let proofs: Vec<Option<i8>> = children.clone().map(|i| search.arena.get(i).proven()).collect();
            let any_lost_child = proofs.contains(&Some(-1));
            let all_settled = proofs.iter().all(Option::is_some);
            let expected = if any_lost_child {
                Some(1)
            } else if all_settled {
                proofs.iter().map(|p| -p.unwrap()).max()
            } else {
                None
            };
            assert_eq!(node.proven(), expected, "solver state does not follow from the children {proofs:?}\n{board:?}");
            for i in children {
                let mut after = board;
                after.play(Move::new(search.arena.get(i).mv.load(Relaxed) as usize));
                stack.push((i, after));
            }
        }
        assert!(checked >= 1);
    }

    fn search(board: Board, seed: u64) -> Search {
        Search::new(board, SearchConfig { seed, ..SearchConfig::default() }, None, None).unwrap()
    }

    #[test]
    fn a_single_threaded_tree_is_consistent_after_many_iterations() {
        for seed in 0..4 {
            let s = search(Board::new(), seed);
            let mut w = s.worker();
            s.run_worker(&mut w, Some(20_000));
            assert_eq!(s.iterations(), 20_000);
            check_tree(&s, true);
            assert_eq!(s.stats().root_visits, 20_000);
        }
    }

    #[test]
    fn trees_of_positions_deep_in_a_game_stay_consistent_and_get_settled() {
        // late positions are small enough for the solver to prove things, which exercises the propagation
        let mut rng = Rng::new(9);
        let mut settled = 0;
        for _ in 0..30 {
            let mut board = Board::new();
            for _ in 0..40 {
                if board.is_over() {
                    break;
                }
                let moves = board.legal_moves();
                board.play(moves[rng.below(moves.len())]);
            }
            if board.is_over() {
                continue;
            }
            let s = search(board, rng.next_u64());
            let mut w = s.worker();
            s.run_worker(&mut w, Some(5_000));
            check_tree(&s, true);
            settled += usize::from(s.is_settled());
        }
        assert!(settled > 0, "some late positions should be proved");
    }

    /// the nodes of a subtree: the node, its children, theirs...
    fn count_subtree(search: &Search, index: u32) -> usize {
        1 + search.children(index).map(|c| count_subtree(search, c)).sum::<usize>()
    }

    fn visits_of(search: &Search, index: u32) -> u32 {
        search.arena.get(index).visits.load(Relaxed)
    }

    #[test]
    fn advancing_one_move_keeps_the_subtree_and_restarts_the_count() {
        let mut s = search(Board::new(), 20);
        let mut w = s.worker();
        s.run_worker(&mut w, Some(20_000));
        let best = s.best_move();
        let best_child = s.children(s.root).find(|&i| Move::new(s.arena.get(i).mv.load(Relaxed) as usize) == best).unwrap();
        let carried = visits_of(&s, best_child);
        // what the search knew about the replies, to compare after the move
        let replies: Vec<(u8, u32, i64, u8)> = s
            .children(best_child)
            .map(|i| {
                let n = s.arena.get(i);
                (n.mv.load(Relaxed), n.visits.load(Relaxed), n.score.load(Relaxed), n.proven.load(Relaxed))
            })
            .collect();
        let subtree = count_subtree(&s, best_child);
        let before = s.stats().nodes;
        let mut next = Board::new();
        next.play(best);
        assert!(s.advance_to(&next));
        assert_eq!(*s.board(), next);
        s.compact();
        let kept: Vec<(u8, u32, i64, u8)> = s
            .children(s.root)
            .map(|i| {
                let n = s.arena.get(i);
                (n.mv.load(Relaxed), n.visits.load(Relaxed), n.score.load(Relaxed), n.proven.load(Relaxed))
            })
            .collect();
        assert_eq!(kept, replies, "the subtree is copied exactly");
        assert_eq!(s.stats().nodes, subtree, "the pool holds exactly the live subtree");
        assert!(subtree < before, "the rest of the tree was trimmed ({subtree} of {before} nodes kept)");
        assert_eq!(s.iterations(), 0, "an iteration limit counts new work");
        assert_eq!(s.stats().root_visits, carried, "the visits below the move carry over");
        let mut w = s.worker();
        s.run_worker(&mut w, Some(5_000));
        assert_eq!(s.iterations(), 5_000);
        assert_eq!(s.stats().root_visits, carried + 5_000);
        check_tree(&s, false);
        assert!(next.is_legal(s.best_move()));
    }

    #[test]
    fn advancing_two_moves_finds_the_reply_in_the_tree() {
        let mut s = search(Board::new(), 21);
        let mut w = s.worker();
        s.run_worker(&mut w, Some(30_000));
        let line = s.stats().principal_variation;
        let mut target = Board::new();
        target.play(line[0]);
        target.play(line[1]);
        assert!(s.advance_to(&target));
        assert!(s.stats().root_visits > 0);
        assert_eq!(*s.board(), target);
        check_tree(&s, false);
    }

    #[test]
    fn positions_not_near_the_root_are_refused_and_change_nothing() {
        let mut s = search(Board::new(), 22);
        let mut w = s.worker();
        s.run_worker(&mut w, Some(2_000));
        let before = s.stats().children;
        let three_on = Board::from_moves(&[Move::new(40), Move::new(36), Move::new(0)]).unwrap();
        assert!(!s.advance_to(&three_on), "three moves on is too far");
        let four_on = Board::from_moves(&[Move::new(40), Move::new(36), Move::new(4), Move::new(37)]).unwrap();
        assert!(!s.advance_to(&four_on));
        assert_eq!(s.stats().children, before, "a refused position changes nothing");
        assert!(s.advance_to(&Board::new()), "the position already searched is fine");
        assert_eq!(s.stats().children, before);
        let mut over = Board::new();
        for m in [3, 27, 4, 36, 5] {
            over.play(Move::new(m));
        }
        assert!(!over.is_over() && !s.advance_to(&over), "five moves on is too far as well");
    }

    #[test]
    fn a_position_never_expanded_is_expanded_when_it_becomes_the_root() {
        let mut s = search(Board::new(), 23);
        let mut w = s.worker();
        s.run_worker(&mut w, Some(200)); // far fewer iterations than moves: most replies are never expanded
        let unexpanded = s.children(s.root).find(|&i| s.arena.get(i).state.load(Relaxed) != EXPANDED).expect("an unexpanded child");
        let mut target = Board::new();
        target.play(Move::new(s.arena.get(unexpanded).mv.load(Relaxed) as usize));
        assert!(s.advance_to(&target));
        assert_eq!(s.stats().children.len(), target.legal_moves().len());
        let mut w = s.worker();
        s.run_worker(&mut w, Some(1_000));
        check_tree(&s, false);
    }

    #[test]
    fn a_whole_game_played_by_reusing_one_search_stays_consistent() {
        let mut board = Board::new();
        // a small pool (one chunk, 65,536 nodes), so the game has to trim it again and again
        let mut s = Search::new(board, SearchConfig { seed: 24, max_nodes: 1, ..SearchConfig::default() }, None, None).unwrap();
        let capacity = s.stats().node_capacity;
        let mut trims = 0;
        let mut reused = 0;
        while !board.is_over() {
            let mut w = s.worker();
            s.run_worker(&mut w, Some(3_000));
            check_tree(&s, false);
            let m = s.choose_move(&mut Rng::new(board.legal_moves().len() as u64));
            board.play(m);
            if board.is_over() {
                break;
            }
            let used_before = s.stats().nodes;
            if s.advance_to(&board) {
                reused += 1;
                let used = s.stats().nodes;
                if used < used_before {
                    trims += 1;
                    assert_eq!(used, count_subtree(&s, s.root), "a trimmed pool holds exactly the live tree");
                }
                assert!(used <= capacity, "{used} of {capacity}");
            } else {
                s = Search::new(board, SearchConfig { seed: 25, max_nodes: 1, ..SearchConfig::default() }, None, None).unwrap();
            }
        }
        assert!(reused > 10, "most moves should reuse the tree ({reused})");
        assert!(trims > 0, "the small pool must have been trimmed along the way");
    }

    #[test]
    fn a_tree_shared_by_eight_threads_is_consistent() {
        let s = search(Board::new(), 3);
        s.run(8, None, Some(100_000));
        let stats = s.stats();
        assert!(stats.iterations >= 100_000);
        assert_eq!(u64::from(stats.root_visits), stats.iterations, "every iteration is booked on the root exactly once");
        check_tree(&s, false);
    }
}
