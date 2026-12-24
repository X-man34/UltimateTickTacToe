//! Shared by the trainer and the engine. A cell (i, j) puts a mark on board i and sends play
//! to board j. Express both boards in terms of lines, without assigning any score to a line.
//! The same features survive all rotations and reflections. The order is part of the file format.

use uttt_core::{ALL_BOARDS as ALL, INPUT_SIZE, LINES};

pub const MOVE_FEATURES: usize = 96;
const CENTER: u16 = 1 << 4;
const CORNERS: u16 = 0b101_000_101;

fn indices(mut mask: u16) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 { return None; }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

fn count(mask: u16) -> u8 { mask.count_ones() as u8 }
fn has(mask: u16, bits: u16) -> u8 { u8::from(mask & bits != 0) }

/// Patterns on a 3x3 grid, from the point of view of the player about to move.
/// At the global level a drawn board belongs to both masks, blocking lines for both sides.
#[derive(Clone, Copy, Default)]
struct Grid {
    mine: u16,
    theirs: u16,
    empty: u16,
    won: bool,
    lost: bool,
    // Empty cells that win immediately, start a threat, or start two at once.
    wins: u16,
    blocks: u16,
    attacks: u16,
    defenses: u16,
    forks: u16,
    enemy_forks: u16,
    // Counts of uncontested lines with one mark or none, by cell and in total.
    my_lines: [u8; 9],
    their_lines: [u8; 9],
    open: [u8; 9],
    my_total: u8,
    their_total: u8,
    open_total: u8,
}

impl Grid {
    fn new(mine: u16, theirs: u16) -> Self {
        let empty = ALL & !(mine | theirs);
        let mut g = Grid { mine, theirs, empty, ..Grid::default() };
        for line in LINES {
            let us = line & mine;
            let them = line & theirs;
            if us != 0 && them != 0 { continue; }
            let spaces = line & empty;
            if spaces == 0 {
                if us == line { g.won = true; } else { g.lost = true; }
            } else if spaces == line {
                g.open_total += 1;
                for i in indices(spaces) { g.open[i] += 1; }
            } else if spaces.is_power_of_two() {
                if them == 0 { g.wins |= spaces; } else { g.blocks |= spaces; }
            } else if them == 0 {
                g.my_total += 1;
                g.forks |= g.attacks & spaces;
                g.attacks |= spaces;
                for i in indices(spaces) { g.my_lines[i] += 1; }
            } else {
                g.their_total += 1;
                g.enemy_forks |= g.defenses & spaces;
                g.defenses |= spaces;
                for i in indices(spaces) { g.their_lines[i] += 1; }
            }
        }
        g
    }

    /// If we play here, which cells would complete a line on our next visit?
    fn threats_after(&self, bit: u16) -> u16 {
        let mut threats = self.wins & !bit;
        if self.attacks & bit != 0 {
            for line in LINES {
                if line & bit != 0 && line & self.theirs == 0 && count(line & self.mine) == 1 {
                    threats |= line & self.empty & !bit;
                }
            }
        }
        threats
    }
}

/// Extracted once per encoded position, before scoring any of its legal moves.
#[derive(Default)]
pub struct Position {
    boards: [Grid; 9],
    global: Grid,
    won: u16,
    lost: u16,
    drawn: u16,
    active: u16,
    // Masks of undecided boards on which these tactics are available.
    wins: u16,
    blocks: u16,
    forks: u16,
    enemy_forks: u16,
    remaining: u8,
}

impl Position {
    pub fn new(input: &[f32; INPUT_SIZE]) -> Self {
        let mut p = Self::default();
        for (i, board) in input.chunks_exact(36).enumerate() {
            let (mut mine, mut theirs) = (0, 0);
            for (j, cell) in board.chunks_exact(4).enumerate() {
                mine |= u16::from(cell[0] > 0.5) << j;
                theirs |= u16::from(cell[1] > 0.5) << j;
            }
            let sub = Grid::new(mine, theirs);
            p.boards[i] = sub;
            let bit = 1 << i;
            if board[3] > 0.5 { p.active |= bit; }
            if sub.won {
                p.won |= bit;
            } else if sub.lost {
                p.lost |= bit;
            } else if sub.empty == 0 {
                p.drawn |= bit;
            } else {
                p.remaining += count(sub.empty);
                if sub.wins != 0 { p.wins |= bit; }
                if sub.blocks != 0 { p.blocks |= bit; }
                if sub.forks != 0 { p.forks |= bit; }
                if sub.enemy_forks != 0 { p.enemy_forks |= bit; }
            }
        }
        p.global = Grid::new(p.won | p.drawn, p.lost | p.drawn);
        p
    }

    /// Emit one feature vector per legal cell, in the same order as Board::legal_moves.
    pub fn moves(&self, mut emit: impl FnMut(usize, [u8; MOVE_FEATURES])) {
        for i in indices(self.active) {
            for j in indices(self.boards[i].empty) {
                emit(9 * i + j, self.features(i, j));
            }
        }
    }

    fn features(&self, i: usize, j: usize) -> [u8; MOVE_FEATURES] {
        let src = &self.boards[i];
        let global = &self.global;
        let (from, to) = (1 << i, 1 << j);
        let wins_board = src.wins & to != 0;
        let closes = wins_board || src.empty == to;
        let free_choice = global.empty & to == 0 || (i == j && closes);
        let threats = if closes { 0 } else { src.threats_after(to) };
        let dest = if i == j { Grid::new(src.mine | to, src.theirs) } else { self.boards[j] };
        let after = if closes {
            Grid::new(global.mine | from, global.theirs | if wins_board { 0 } else { from })
        } else {
            *global
        };
        let mut wins = self.wins & !from;
        let mut blocks = self.blocks & !from;
        if threats != 0 { wins |= from; }
        if !closes && src.blocks & !to != 0 { blocks |= from; }
        let options = if free_choice { after.empty } else { to };
        // Possible replies that send us to an open board without a local or global win.
        let safe_local = dest.empty & after.empty & !wins;
        let safe_global = dest.empty & after.empty & !(wins & after.wins);
        let loses_next = options & blocks & after.blocks != 0;

        #[rustfmt::skip]
        let features = [
            // 0..8  The local move
            has(src.wins,to), has(src.blocks,to), src.my_lines[j], src.their_lines[j],
            src.open[j], count(threats), count(src.blocks & !to), closes as u8,
            // 8..24  Source board before play
            count(src.empty), count(src.mine), count(src.theirs), src.open_total,
            src.my_total, src.their_total, count(src.wins), count(src.blocks),
            count(src.forks), count(src.enemy_forks), count(src.attacks), count(src.defenses),
            has(src.mine,CENTER), has(src.theirs,CENTER), has(src.mine,from), has(src.theirs,from),
            // 24..32  Global lines through the source
            has(global.wins,from), has(global.blocks,from), global.my_lines[i], global.their_lines[i],
            global.open[i], has(global.attacks,from), has(global.defenses,from), has(global.forks,from),
            // 32..48  Destination board after play
            count(dest.empty), count(dest.mine), count(dest.theirs), dest.open_total,
            dest.my_total, dest.their_total, count(dest.wins), count(dest.blocks),
            count(dest.forks), count(dest.enemy_forks), count(dest.attacks), count(dest.defenses),
            has(dest.mine,CENTER), has(dest.theirs,CENTER), has(dest.mine,to), has(dest.theirs,to),
            // 48..56  Global lines through the destination
            has(after.wins,to), has(after.blocks,to), after.my_lines[j], after.their_lines[j],
            after.open[j], free_choice as u8, (i == j) as u8, loses_next as u8,
            // 56..68  Geometry and potential return to the source
            has(from,CENTER), has(to,CENTER), has(from,CORNERS), has(to,CORNERS),
            (8 - i == j) as u8, has(dest.mine,from), has(dest.theirs,from), has(dest.blocks,from),
            has(dest.wins,from), dest.my_lines[i], dest.their_lines[i], dest.open[i],
            // 68..80  Threats on the following moves
            count(dest.empty & !after.empty), count(safe_local), count(safe_global), count(dest.blocks & safe_local),
            count(dest.blocks & safe_global), count(dest.wins & safe_local), count(dest.enemy_forks & safe_local),
            count(dest.empty & wins), count(dest.empty & blocks), count(threats & !after.empty),
            count(threats & blocks), count(threats & self.enemy_forks),
            // 80..96  Game context
            count(self.won), count(self.lost), count(self.drawn), count(global.wins),
            count(global.blocks), count(self.active), self.remaining, count(global.empty),
            count(self.wins), count(self.blocks), count(self.forks), count(self.enemy_forks),
            count(wins & after.wins), count(blocks & after.blocks), count(options & blocks), count(options & wins),
        ];
        features
    }
}

pub const NODE_FEATURES: usize = 48;
pub const EDGE_FEATURES: usize = 16;

impl Position {
    /// A directed graph on the nine boards. Each edge i→j carries the state of cell j
    /// on board i and of the reverse link j→i. Even occupied cells carry information.
    pub fn graph(
        &self,
        mut node: impl FnMut(usize, [u8; NODE_FEATURES]),
        mut edge: impl FnMut(usize, [u8; EDGE_FEATURES]),
    ) {
        let g = &self.global;
        // Also consider lines on which a board could be claimed in one move.
        let pressure = Grid::new(g.mine | self.wins, g.theirs | self.blocks);
        for (i, src) in self.boards.iter().enumerate() {
            let from = 1 << i;
            let live = has(g.empty, from);
            #[rustfmt::skip]
            let mut vertex = [
                has(from,CENTER), has(from,CORNERS), has(from,self.active), has(from,self.won),
                has(from,self.lost), has(from,self.drawn), has(from,g.wins), has(from,g.blocks),
                g.my_lines[i], g.their_lines[i], g.open[i], has(from,pressure.wins), has(from,pressure.blocks),
                pressure.my_lines[i], pressure.their_lines[i], pressure.open[i],
                count(src.empty), count(src.mine), count(src.theirs), src.open_total,
                src.my_total, src.their_total, count(src.wins), count(src.blocks),
                count(src.forks), count(src.enemy_forks), count(src.attacks), count(src.defenses),
                has(src.mine,CENTER), has(src.theirs,CENTER), has(src.mine,from), has(src.theirs,from),
                count(src.empty & g.empty & !self.wins), count(src.empty & g.empty & !self.blocks),
                count(src.wins & g.empty & !self.blocks), count(src.blocks & g.empty & !self.wins),
                count(src.empty & !g.empty), count(src.empty & g.empty & !self.enemy_forks),
                count(src.empty & g.empty & !self.forks), count(src.empty & self.active),
                count(self.won), count(self.lost), count(self.drawn), count(self.active),
                self.remaining, count(self.wins), count(self.blocks), count(g.empty),
            ];
            if live == 0 {
                // Pieces in a closed board can no longer influence play there.
                vertex[16..40].fill(0);
            }
            node(i, vertex);
            for (j, dest) in self.boards.iter().enumerate() {
                let to = 1 << j;
                let target_live = has(g.empty, to);
                let mobile = has(src.empty, to) * live;
                let third = THIRD[i][j];
                #[rustfmt::skip]
                let link = [
                    (i == j) as u8, (8 - i == j) as u8, (third != 0) as u8, has(self.won,third), has(self.lost,third),
                    has(src.mine,to) * live, has(src.theirs,to) * live, mobile, has(src.wins,to) * live, has(src.blocks,to) * live,
                    src.my_lines[j] * mobile, src.their_lines[j] * mobile, src.open[j] * mobile,
                    has(dest.mine,from) * target_live, has(dest.theirs,from) * target_live, has(dest.blocks,from) * target_live,
                ];
                edge(9 * i + j, link);
            }
        }
    }
}

/// Mask of the third square on the line connecting i and j, zero if there is no such line.
const THIRD: [[u16; 9]; 9] = {
    let mut third = [[0; 9]; 9];
    let mut i = 0;
    while i < 9 {
        let mut j = 0;
        while j < 9 {
            let both = (1 << i) | (1 << j);
            let mut l = 0;
            while l < LINES.len() {
                if i != j && LINES[l] & both == both {
                    third[i][j] = LINES[l] & !both;
                }
                l += 1;
            }
            j += 1;
        }
        i += 1;
    }
    third
};
