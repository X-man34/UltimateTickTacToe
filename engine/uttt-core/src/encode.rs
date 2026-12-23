//! The network input, the twin of the Java `BoardEncoder`: the only place a position becomes network input.
//!
//! Cell `c` owns the four numbers `[4c, 4c + 4)`:
//! * channel 0: the player to move has a piece here
//! * channel 1: the opponent has a piece here
//! * channel 2: the cell is empty
//! * channel 3: the sub board of this cell is one the player to move may play in
//!
//! Pieces are described from the point of view of the player to move, whichever colour that is.

use crate::{Board, CELLS};

pub const CHANNELS: usize = 4;
pub const INPUT_SIZE: usize = CELLS * CHANNELS;

impl Board {
    /// encodes the position into `out` (at least [`INPUT_SIZE`] long), overwriting it.
    ///
    /// # Panics
    /// if `out` is too short.
    pub fn encode_into(&self, out: &mut [f32]) {
        let out = &mut out[..INPUT_SIZE];
        out.fill(0.0);
        let me = self.to_move();
        let them = me.other();
        for major in 0..9 {
            let mine = self.pieces(me, major);
            let theirs = self.pieces(them, major);
            let active = if self.is_active(major) { 1.0 } else { 0.0 };
            for minor in 0..9 {
                let base = (major * 9 + minor) * CHANNELS;
                let bit = 1 << minor;
                let channel = if mine & bit != 0 {
                    0
                } else if theirs & bit != 0 {
                    1
                } else {
                    2
                };
                out[base + channel] = 1.0;
                out[base + 3] = active;
            }
        }
    }

    /// the same as [`Board::encode_into`] into a new array.
    pub fn encode(&self) -> [f32; INPUT_SIZE] {
        let mut out = [0.0; INPUT_SIZE];
        self.encode_into(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::{Board, Move, CHANNELS};

    #[test]
    fn pieces_are_seen_from_the_player_to_move() {
        let mut board = Board::new();
        board.play(Move::new(40)); // X in the centre of the centre; O to move
        let enc = board.encode();
        assert_eq!(&enc[40 * CHANNELS..41 * CHANNELS], &[0.0, 1.0, 0.0, 1.0]); // the opponent's piece, in sub board 4 where O must play
        assert_eq!(&enc[36 * CHANNELS..37 * CHANNELS], &[0.0, 0.0, 1.0, 1.0]); // empty, sub board 4 is where O must play
        assert_eq!(&enc[0..CHANNELS], &[0.0, 0.0, 1.0, 0.0]); // empty, sub board 0 closed
        board.play(Move::new(36)); // O answers; X to move, sent to sub board 0
        let enc = board.encode();
        assert_eq!(&enc[40 * CHANNELS..41 * CHANNELS], &[1.0, 0.0, 0.0, 0.0]); // now X's own piece
        assert_eq!(&enc[36 * CHANNELS..37 * CHANNELS], &[0.0, 1.0, 0.0, 0.0]);
        assert_eq!(&enc[0..CHANNELS], &[0.0, 0.0, 1.0, 1.0]);
    }
}
