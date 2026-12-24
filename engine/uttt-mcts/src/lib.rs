//! Monte Carlo Tree Search for Ultimate Tic Tac Toe: the Rust twin of the Java `MCTSEvaluator`, with the same conventions.
//!
//! * Every node's score is from the point of view of the player **to move in that node**. Back propagation flips the sign
//!   at every level (negamax) and a parent negates a child's average before comparing. Win 1, loss -1, draw 0.
//! * Threads share one tree without locks: node statistics are atomics, a node is expanded by whichever thread wins a
//!   compare-and-swap, and nodes on the path of an iteration in flight carry a virtual loss.
//! * Proved outcomes (MCTS-solver) settle nodes from their children and are carried up the tree, including when expanding
//!   a node settles it. They are weighted by a large finite number in selection.
//! * Playouts take a win or block one 90% of the time; a policy network adds priors (PUCT); a value network replaces the
//!   playouts.
//! * The search core never reads a clock: it stops on a flag or an iteration count, so it runs unchanged in WebAssembly.
//!   [`Search::run`] adds the threads and the time limit for native builds.

mod arena;
mod rng;
pub mod rollout;
mod search;
pub mod stupidity;

pub use rng::Rng;
pub use search::{ChildStats, Search, SearchConfig, SearchError, SearchStats, Worker};

/// true if a search (after [`Search::advance_to`] trimmed it) has room to grow: its live tree uses at most three quarters of
/// its node pool. Reusing a search that is nearly full would leave the next search almost no room to expand.
pub fn has_room(search: &Search) -> bool {
    let stats = search.stats();
    stats.nodes <= stats.node_capacity / 4 * 3
}
