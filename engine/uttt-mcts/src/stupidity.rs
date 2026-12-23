//! How a deliberately weakened bot picks its move from what the search found, the twin of the Java `Stupidity`.
//!
//! The slider runs from 0 (always the best move, this is not consulted) to 100. It combines three things:
//! 1. **Sampling.** Instead of the most visited move the bot draws one with probability proportional to
//!    `exp(value / T)`, so when it errs it plays a plausible second or third choice. `T` grows with the slider.
//! 2. **A margin.** Only moves whose value is within a margin of the best one can be drawn; the margin grows with the
//!    slider. Moves the search hardly looked at are not eligible: their value is guesswork.
//! 3. **Tactical awareness.** Up to [`GUARD_LIMIT`] the bot always plays a proven win and never a proven loss (as long as
//!    there is another move). Above it the guard goes and plain random moves appear, more of them the higher the slider.
//!
//! The constants are the Java ones, uncalibrated (see TODO.md).

use uttt_core::Move;

use crate::Rng;

/// above this slider position (0 to 1) the bot no longer takes proven wins and avoids proven losses
pub const GUARD_LIMIT: f64 = 0.75;
/// the largest margin, in value (-1 to 1), a move can be worse than the best one and still be played, at the top
pub const MAX_MARGIN: f64 = 0.5;
pub const MIN_TEMPERATURE: f64 = 0.02;
pub const MAX_TEMPERATURE: f64 = 0.52;
/// the chance of a completely random move at the very top (it rises from 0 at [`GUARD_LIMIT`])
pub const MAX_RANDOM_MOVE_CHANCE: f64 = 0.6;
/// a move needs at least this share of the visits of the most visited move to be eligible
pub const MIN_VISIT_SHARE: f64 = 0.05;

/// What the search knows about one move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveStat {
    pub mv: Move,
    pub visits: u32,
    /// how good it is for the player making it, -1 to 1
    pub value: f64,
    pub proven_win: bool,
    pub proven_loss: bool,
}

/// the move a bot with the given stupidity (0 to 100, larger is clamped) plays, or `None` if nothing qualifies (the
/// caller then plays its normal best move) or there are no moves.
pub fn choose(moves: &[MoveStat], stupidity: u32, rng: &mut Rng) -> Option<Move> {
    if moves.is_empty() {
        return None;
    }
    let s = f64::from(stupidity.min(100)) / 100.0;
    if s > GUARD_LIMIT {
        let random_chance = (s - GUARD_LIMIT) / (1.0 - GUARD_LIMIT) * MAX_RANDOM_MOVE_CHANCE;
        if rng.unit() < random_chance {
            return Some(moves[rng.below(moves.len())].mv);
        }
    } else {
        // the most visited proven win
        let win = moves.iter().filter(|m| m.proven_win).max_by_key(|m| m.visits);
        if let Some(win) = win {
            return Some(win.mv);
        }
    }
    let mut candidates: Vec<&MoveStat> = moves.iter().filter(|m| s > GUARD_LIMIT || !m.proven_loss).collect();
    if candidates.is_empty() {
        candidates = moves.iter().collect(); // every move loses, so none is worse than another to avoid
    }
    let best_value = candidates.iter().map(|m| m.value).fold(f64::NEG_INFINITY, f64::max);
    let most_visits = candidates.iter().map(|m| m.visits).max().unwrap_or(0);
    let margin = s * MAX_MARGIN;
    let temperature = MIN_TEMPERATURE + s * (MAX_TEMPERATURE - MIN_TEMPERATURE);
    let min_visits = (MIN_VISIT_SHARE * f64::from(most_visits)).max(1.0);
    let eligible: Vec<(&MoveStat, f64)> = candidates
        .into_iter()
        .filter(|m| (f64::from(m.visits) >= min_visits || m.proven_win) && m.value >= best_value - margin)
        .map(|m| (m, ((m.value - best_value) / temperature).exp()))
        .collect();
    if eligible.is_empty() {
        return None;
    }
    let total: f64 = eligible.iter().map(|(_, w)| w).sum();
    let mut target = rng.unit() * total;
    for (m, w) in &eligible {
        target -= w;
        if target <= 0.0 {
            return Some(m.mv);
        }
    }
    Some(eligible.last().unwrap().0.mv)
}
