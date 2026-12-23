//! The eight symmetries of the board (four turns, each with or without a mirror), the twin of the permutation table in
//! the Java `BoardEncoder`. Turning or mirroring the whole 9x9 grid gives an equivalent game, because the cell a move is
//! played in and the sub board it sends the opponent to move together.

use crate::{CELLS, CHANNELS, INPUT_SIZE};

pub const SYMMETRIES: usize = 8;

/// `CELL_PERMUTATIONS[s][c]`: under symmetry `s`, cell `c` moves to this cell. Symmetry 0 is the identity; 4 to 7 mirror
/// the columns first, then turn like 0 to 3.
pub static CELL_PERMUTATIONS: [[u8; CELLS]; SYMMETRIES] = build_permutations();

const fn build_permutations() -> [[u8; CELLS]; SYMMETRIES] {
    let mut table = [[0u8; CELLS]; SYMMETRIES];
    let side = 9;
    let mut row = 0;
    while row < side {
        let mut col = 0;
        while col < side {
            let cell = cell_at(row, col);
            let mut s = 0;
            while s < SYMMETRIES {
                let (mut r, mut c) = (row, col);
                if s >= 4 {
                    c = side - 1 - c;
                }
                let mut turns = s % 4;
                while turns > 0 {
                    let new_row = c;
                    let new_col = side - 1 - r;
                    r = new_row;
                    c = new_col;
                    turns -= 1;
                }
                table[s][cell] = cell_at(r, c) as u8;
                s += 1;
            }
            col += 1;
        }
        row += 1;
    }
    table
}

/// the cell index of a square of the 9x9 grid.
const fn cell_at(row: usize, col: usize) -> usize {
    ((row / 3) * 3 + col / 3) * 9 + (row % 3) * 3 + col % 3
}

/// where a cell ends up under a symmetry.
#[inline]
pub fn permute_cell(symmetry: usize, cell: usize) -> usize {
    CELL_PERMUTATIONS[symmetry][cell] as usize
}

/// the symmetry that undoes `symmetry`: turns are undone by turning the other way, mirrors are their own inverse.
pub fn inverse_symmetry(symmetry: usize) -> usize {
    assert!(symmetry < SYMMETRIES, "there are only {SYMMETRIES} symmetries");
    match symmetry {
        1 => 3,
        3 => 1,
        s => s,
    }
}

/// applies a symmetry to an encoded position: the four channels of each cell move together.
pub fn permute_input(encoded: &[f32; INPUT_SIZE], symmetry: usize) -> [f32; INPUT_SIZE] {
    let mut out = [0.0; INPUT_SIZE];
    for cell in 0..CELLS {
        let target = permute_cell(symmetry, cell);
        out[target * CHANNELS..(target + 1) * CHANNELS].copy_from_slice(&encoded[cell * CHANNELS..(cell + 1) * CHANNELS]);
    }
    out
}

/// applies a symmetry to a per cell quantity such as a policy target or a policy network output.
pub fn permute_policy(policy: &[f32; CELLS], symmetry: usize) -> [f32; CELLS] {
    let mut out = [0.0; CELLS];
    for (cell, &p) in policy.iter().enumerate() {
        out[permute_cell(symmetry, cell)] = p;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_symmetry_is_a_permutation_and_zero_is_the_identity() {
        for s in 0..SYMMETRIES {
            let mut seen = [false; CELLS];
            for c in 0..CELLS {
                seen[permute_cell(s, c)] = true;
            }
            assert!(seen.iter().all(|&x| x), "symmetry {s} is not a permutation");
        }
        assert!((0..CELLS).all(|c| permute_cell(0, c) == c));
    }
}
