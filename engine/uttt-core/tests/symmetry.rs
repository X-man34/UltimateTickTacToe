//! The board symmetries: the Rust counterpart of the Java `SymmetryTableTest` (geometry worked out on the plain 9x9 grid)
//! and the symmetry parts of `BoardEncoderTest` (the symmetries are symmetries of the rules, not just of the picture).

mod common;

use common::{cell_at, grid_col, grid_row, random_game, Rng};
use uttt_core::{inverse_symmetry, permute_cell, permute_input, permute_policy, Board, Move, CELLS, CHANNELS, SYMMETRIES};

fn table(s: usize) -> Vec<usize> {
    (0..CELLS).map(|c| permute_cell(s, c)).collect()
}

/// first `a`, then `b`
fn compose(a: &[usize], b: &[usize]) -> Vec<usize> {
    a.iter().map(|&c| b[c]).collect()
}

#[test]
fn the_grid_helpers_agree_with_the_cell_numbering() {
    for cell in 0..CELLS {
        assert_eq!(cell_at(grid_row(cell), grid_col(cell)), cell);
    }
    // sub board (0,2), inside (1,0) is the 9x9 grid cell (1,6)
    let cell = Move::from_coords(0, 2, 1, 0).cell();
    assert_eq!((grid_row(cell), grid_col(cell)), (1, 6));
}

#[test]
fn symmetry_one_is_a_clockwise_quarter_turn() {
    for cell in 0..CELLS {
        let (r, c) = (grid_row(cell), grid_col(cell));
        assert_eq!(permute_cell(1, cell), cell_at(c, 8 - r), "grid ({r},{c})");
    }
    assert_eq!(permute_cell(1, cell_at(0, 0)), cell_at(0, 8), "top left goes to top right");
}

#[test]
fn symmetries_two_and_three_are_a_half_and_three_quarter_turn() {
    for cell in 0..CELLS {
        let (r, c) = (grid_row(cell), grid_col(cell));
        assert_eq!(permute_cell(2, cell), cell_at(8 - r, 8 - c));
        assert_eq!(permute_cell(3, cell), cell_at(8 - c, r));
    }
}

#[test]
fn symmetry_four_is_a_left_right_mirror() {
    for cell in 0..CELLS {
        assert_eq!(permute_cell(4, cell), cell_at(grid_row(cell), 8 - grid_col(cell)));
    }
}

#[test]
fn symmetries_five_to_seven_are_the_mirror_followed_by_turns() {
    for turns in 1..=3 {
        assert_eq!(compose(&table(4), &table(turns)), table(4 + turns), "symmetry {}", 4 + turns);
    }
}

#[test]
fn hand_worked_examples() {
    let cell = Move::from_coords(0, 0, 0, 1).cell(); // grid (0,1)
    assert_eq!(permute_cell(1, cell), Move::from_coords(0, 2, 1, 2).cell(), "one turn: (0,1) -> (1,8)");
    assert_eq!(permute_cell(4, cell), Move::from_coords(0, 2, 0, 1).cell(), "mirror: (0,1) -> (0,7)");
    assert_eq!(permute_cell(5, cell), Move::from_coords(2, 2, 1, 2).cell(), "mirror then a turn: (0,7) -> (7,8)");
}

#[test]
fn turning_four_times_or_mirroring_twice_changes_nothing() {
    let identity = table(0);
    let one = table(1);
    let four_turns = compose(&compose(&one, &one), &compose(&one, &one));
    assert_eq!(four_turns, identity);
    for s in 4..8 {
        assert_eq!(compose(&table(s), &table(s)), identity, "symmetry {s} is a reflection");
    }
}

#[test]
fn any_two_symmetries_make_another_and_every_one_can_be_undone() {
    let all: Vec<Vec<usize>> = (0..SYMMETRIES).map(table).collect();
    for a in 0..SYMMETRIES {
        for b in 0..SYMMETRIES {
            assert!(all.contains(&compose(&all[a], &all[b])), "{a} then {b} is not one of the eight");
        }
        assert_eq!(compose(&all[a], &all[inverse_symmetry(a)]), all[0], "inverse of {a}");
    }
}

#[test]
fn the_eight_symmetries_are_all_different() {
    for a in 0..SYMMETRIES {
        for b in a + 1..SYMMETRIES {
            assert_ne!(table(a), table(b), "{a} and {b}");
        }
    }
}

#[test]
fn the_centre_is_fixed_and_corners_stay_corners() {
    let corners = [cell_at(0, 0), cell_at(0, 8), cell_at(8, 0), cell_at(8, 8)];
    for s in 0..SYMMETRIES {
        assert_eq!(permute_cell(s, 40), 40, "symmetry {s}");
        for c in corners {
            assert!(corners.contains(&permute_cell(s, c)), "symmetry {s} moves corner {c} off the corners");
        }
    }
}

#[test]
fn the_cells_of_a_sub_board_stay_together() {
    for s in 0..SYMMETRIES {
        for major in 0..9 {
            let targets: Vec<usize> = (0..9).map(|minor| permute_cell(s, major * 9 + minor) / 9).collect();
            assert!(targets.iter().all(|&t| t == targets[0]), "symmetry {s}, sub board {major}: {targets:?}");
        }
    }
}

#[test]
fn the_send_to_rule_survives_every_symmetry() {
    // a move's cell inside its sub board and the sub board it sends to are turned the same way
    for s in 0..SYMMETRIES {
        for cell in 0..CELLS {
            let moved = permute_cell(s, cell);
            let sent_to = cell % 9;
            let sent_to_moved = permute_cell(s, sent_to * 9 + 4) / 9; // where that sub board went
            assert_eq!(moved % 9, sent_to_moved, "symmetry {s}, cell {cell}");
        }
    }
}

#[test]
fn playing_a_turned_game_gives_the_turned_positions_and_moves() {
    let mut rng = Rng::new(20);
    for _ in 0..200 {
        let (moves, boards) = random_game(&mut rng);
        for s in 0..SYMMETRIES {
            let mut turned = Board::new();
            for ply in 0..=moves.len() {
                assert_eq!(turned, boards[ply].permuted(s), "symmetry {s}, ply {ply}");
                let mut legal: Vec<usize> = boards[ply].legal_moves().iter().map(|m| permute_cell(s, m.cell())).collect();
                legal.sort_unstable();
                let turned_legal: Vec<usize> = turned.legal_moves().iter().map(|m| m.cell()).collect();
                assert_eq!(turned_legal, legal, "symmetry {s}, ply {ply}");
                assert_eq!(turned.outcome(), boards[ply].outcome());
                if ply < moves.len() {
                    turned.play(Move::new(permute_cell(s, moves[ply].cell())));
                }
            }
        }
    }
}

#[test]
fn encoding_a_turned_position_is_turning_the_encoding() {
    let mut rng = Rng::new(21);
    for _ in 0..100 {
        for board in random_game(&mut rng).1 {
            for s in 0..SYMMETRIES {
                assert_eq!(board.permuted(s).encode(), permute_input(&board.encode(), s), "symmetry {s}\n{board:?}");
            }
        }
    }
}

#[test]
fn permuting_an_encoding_moves_all_four_channels_of_a_cell_together() {
    let mut enc = [0.0f32; CELLS * CHANNELS];
    for (i, v) in enc.iter_mut().enumerate() {
        *v = i as f32;
    }
    for s in 0..SYMMETRIES {
        let out = permute_input(&enc, s);
        for cell in 0..CELLS {
            let target = permute_cell(s, cell);
            assert_eq!(&out[target * CHANNELS..(target + 1) * CHANNELS], &enc[cell * CHANNELS..(cell + 1) * CHANNELS]);
        }
    }
}

#[test]
fn permuting_a_policy_keeps_its_total_and_moves_each_weight_with_its_cell() {
    let policy: [f32; CELLS] = std::array::from_fn(|c| (c as f32 + 1.0) / 3321.0); // sums to 1
    for s in 0..SYMMETRIES {
        let out = permute_policy(&policy, s);
        let (before, after): (f32, f32) = (policy.iter().sum(), out.iter().sum());
        assert!((before - after).abs() < 1e-6);
        for cell in 0..CELLS {
            assert_eq!(out[permute_cell(s, cell)], policy[cell]);
        }
    }
}

#[test]
fn undoing_a_symmetry_gives_back_the_original_position_encoding_and_policy() {
    let mut rng = Rng::new(22);
    let policy: [f32; CELLS] = std::array::from_fn(|c| c as f32);
    for board in random_game(&mut rng).1 {
        for s in 0..SYMMETRIES {
            let back = inverse_symmetry(s);
            assert_eq!(board.permuted(s).permuted(back), board);
            assert_eq!(permute_input(&permute_input(&board.encode(), s), back), board.encode());
            assert_eq!(permute_policy(&permute_policy(&policy, s), back), policy);
        }
    }
}

#[test]
#[should_panic(expected = "only 8 symmetries")]
fn there_is_no_ninth_symmetry() {
    inverse_symmetry(8);
}
