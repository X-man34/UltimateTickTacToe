use std::fmt;

/// All nine sub boards (or all nine cells of one), as a bit mask.
pub const ALL_BOARDS: u16 = 0x1FF;

/// The eight lines of a 3x3 grid as bit masks over `row * 3 + col`.
pub const LINES: [u16; 8] = [
    0b000_000_111,
    0b000_111_000,
    0b111_000_000,
    0b001_001_001,
    0b010_010_010,
    0b100_100_100,
    0b100_010_001,
    0b001_010_100,
];

/// `WINS[mask]` is true when the cells in `mask` contain a complete line.
static WINS: [bool; 512] = build_win_table();

const fn build_win_table() -> [bool; 512] {
    let mut table = [false; 512];
    let mut mask = 0;
    while mask < 512 {
        let mut line = 0;
        while line < LINES.len() {
            if mask & LINES[line] as usize == LINES[line] as usize {
                table[mask] = true;
            }
            line += 1;
        }
        mask += 1;
    }
    table
}

/// true when the cells in `mask` (a 9-bit mask over `row * 3 + col`) contain a complete line.
#[inline]
pub fn has_line(mask: u16) -> bool {
    WINS[mask as usize]
}

/// A player. `One` is X, moves first, and is the marker `1` of the Java code; `Two` is O (`-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Player {
    One,
    Two,
}

impl Player {
    #[inline]
    pub fn other(self) -> Player {
        match self {
            Player::One => Player::Two,
            Player::Two => Player::One,
        }
    }

    #[inline]
    fn index(self) -> usize {
        self as usize
    }
}

/// The state of the whole game, or of one sub board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    InProgress,
    Win(Player),
    Draw,
}

/// A move: the cell it is played in (`major * 9 + minor`, see the crate docs). Which player makes it follows from the
/// position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Move(u8);

impl Move {
    /// # Panics
    /// if `cell` is not below 81.
    #[inline]
    pub fn new(cell: usize) -> Move {
        assert!(cell < crate::CELLS, "cell {cell} is off the board");
        Move(cell as u8)
    }

    pub fn from_coords(major_row: usize, major_col: usize, minor_row: usize, minor_col: usize) -> Move {
        assert!(major_row < 3 && major_col < 3 && minor_row < 3 && minor_col < 3, "coordinates must be 0 to 2");
        Move::new((major_row * 3 + major_col) * 9 + minor_row * 3 + minor_col)
    }

    #[inline]
    pub fn cell(self) -> usize {
        self.0 as usize
    }

    /// the sub board the move is played in.
    #[inline]
    pub fn major(self) -> usize {
        self.0 as usize / 9
    }

    /// the cell inside its sub board, which is also the sub board the opponent is sent to.
    #[inline]
    pub fn minor(self) -> usize {
        self.0 as usize % 9
    }
}

/// The legal moves of a position, without allocating. There are never more than 81.
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; crate::CELLS],
    len: usize,
}

impl MoveList {
    fn new() -> MoveList {
        MoveList { moves: [Move(0); crate::CELLS], len: 0 }
    }

    #[inline]
    fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }
}

impl std::ops::Index<usize> for MoveList {
    type Output = Move;

    fn index(&self, i: usize) -> &Move {
        &self.as_slice()[i]
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Returned by [`Board::try_play`] for a move that may not be played.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IllegalMove(pub Move);

impl fmt::Display for IllegalMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cell {} may not be played here", self.0.cell())
    }
}

impl std::error::Error for IllegalMove {}

/// Returned by [`Board::from_parts`] for a set of pieces and active sub boards that no game can reach or that is
/// ambiguous.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidBoard(pub String);

impl fmt::Display for InvalidBoard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid board: {}", self.0)
    }
}

impl std::error::Error for InvalidBoard {}

/// A position. Small (about 50 bytes) and `Copy`, so the search copies it instead of undoing moves.
///
/// The rules, as in the Java `BoardState`:
/// * at the start every sub board is open to play;
/// * a move in cell `minor` of a sub board sends the opponent to sub board `minor`; if that sub board is decided (won or
///   full) the opponent may play in any sub board that is not decided;
/// * a sub board is won by a line of three; a full sub board without a line is drawn and belongs to nobody;
/// * the game is won by three won sub boards in a line (drawn ones never count), and drawn once every sub board is
///   decided without such a line.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Board {
    /// `pieces[player][major]`: the cells of that sub board the player occupies.
    pieces: [[u16; 9]; 2],
    /// the sub boards each player has won.
    won: [u16; 2],
    /// the sub boards that are full without a line.
    drawn: u16,
    /// the sub boards the player to move may play in.
    active: u16,
    to_move: Player,
    outcome: Outcome,
}

impl Default for Board {
    fn default() -> Self {
        Board::new()
    }
}

impl Board {
    /// the empty board, player one to move, every sub board open.
    pub fn new() -> Board {
        Board {
            pieces: [[0; 9]; 2],
            won: [0; 2],
            drawn: 0,
            active: ALL_BOARDS,
            to_move: Player::One,
            outcome: Outcome::InProgress,
        }
    }

    /// plays the moves from the empty board.
    pub fn from_moves(moves: &[Move]) -> Result<Board, IllegalMove> {
        let mut board = Board::new();
        for &m in moves {
            board.try_play(m)?;
        }
        Ok(board)
    }

    /// builds a position from its pieces, the sub boards the player to move may play in and who is to move. The won and
    /// drawn sub boards and the result are worked out from the pieces. This is how a position is restored from a snapshot
    /// (the UI, the engine protocol) without replaying its moves.
    ///
    /// Refused: pieces outside a sub board's nine cells, two pieces on one cell, a sub board with a line for both
    /// players, an active sub board that is already decided, and an unfinished game with no active sub board.
    pub fn from_parts(x: [u16; 9], o: [u16; 9], active: u16, to_move: Player) -> Result<Board, InvalidBoard> {
        let mut board = Board { pieces: [x, o], won: [0; 2], drawn: 0, active, to_move, outcome: Outcome::InProgress };
        if active & !ALL_BOARDS != 0 {
            return Err(InvalidBoard(format!("active mask {active:#x} has bits beyond the nine sub boards")));
        }
        for major in 0..9 {
            let (xs, os) = (x[major], o[major]);
            if (xs | os) & !ALL_BOARDS != 0 {
                return Err(InvalidBoard(format!("sub board {major} has pieces beyond its nine cells")));
            }
            if xs & os != 0 {
                return Err(InvalidBoard(format!("sub board {major} has two pieces on one cell")));
            }
            let bit = 1 << major;
            match (has_line(xs), has_line(os)) {
                (true, true) => return Err(InvalidBoard(format!("both players have a line in sub board {major}"))),
                (true, false) => board.won[0] |= bit,
                (false, true) => board.won[1] |= bit,
                (false, false) if xs | os == ALL_BOARDS => board.drawn |= bit,
                _ => {}
            }
        }
        if has_line(board.won[0]) && has_line(board.won[1]) {
            return Err(InvalidBoard("both players have a line of won sub boards".into()));
        }
        let decided = board.decided_boards();
        if active & decided != 0 {
            return Err(InvalidBoard(format!("active sub boards {:#x} are already decided", active & decided)));
        }
        board.outcome = game_outcome(board.won, decided);
        if board.outcome == Outcome::InProgress && active == 0 {
            return Err(InvalidBoard("the game is not over but no sub board is open to play".into()));
        }
        Ok(board)
    }

    /// the position turned or mirrored by one of the eight board symmetries (see [`crate::permute_cell`]). Playing the
    /// turned moves of a game gives the turned positions, which is what makes the symmetries usable for training data.
    pub fn permuted(&self, symmetry: usize) -> Board {
        let mut pieces = [[0u16; 9]; 2];
        for (player, boards) in self.pieces.iter().enumerate() {
            for (major, &cells) in boards.iter().enumerate() {
                let mut cells = cells;
                while cells != 0 {
                    let minor = cells.trailing_zeros() as usize;
                    cells &= cells - 1;
                    let target = crate::permute_cell(symmetry, major * 9 + minor);
                    pieces[player][target / 9] |= 1 << (target % 9);
                }
            }
        }
        let mut active = 0;
        for major in 0..9 {
            if self.is_active(major) {
                // the centre cell of a sub board lands in the centre of the sub board it is moved to
                active |= 1 << (crate::permute_cell(symmetry, major * 9 + 4) / 9);
            }
        }
        Board::from_parts(pieces[0], pieces[1], active, self.to_move).expect("a symmetry of a valid board is valid")
    }

    #[inline]
    pub fn to_move(&self) -> Player {
        self.to_move
    }

    #[inline]
    pub fn outcome(&self) -> Outcome {
        self.outcome
    }

    #[inline]
    pub fn is_over(&self) -> bool {
        self.outcome != Outcome::InProgress
    }

    /// the sub boards the player to move may play in, a bit mask over `major`.
    #[inline]
    pub fn active_boards(&self) -> u16 {
        self.active
    }

    #[inline]
    pub fn is_active(&self, major: usize) -> bool {
        self.active & (1 << major) != 0
    }

    /// who occupies a cell, if anyone.
    #[inline]
    pub fn cell(&self, cell: usize) -> Option<Player> {
        let (major, bit) = (cell / 9, 1 << (cell % 9));
        if self.pieces[0][major] & bit != 0 {
            Some(Player::One)
        } else if self.pieces[1][major] & bit != 0 {
            Some(Player::Two)
        } else {
            None
        }
    }

    /// the cells of sub board `major` the player occupies.
    #[inline]
    pub fn pieces(&self, player: Player, major: usize) -> u16 {
        self.pieces[player.index()][major]
    }

    /// the state of one sub board.
    #[inline]
    pub fn sub_board(&self, major: usize) -> Outcome {
        let bit = 1 << major;
        if self.won[0] & bit != 0 {
            Outcome::Win(Player::One)
        } else if self.won[1] & bit != 0 {
            Outcome::Win(Player::Two)
        } else if self.drawn & bit != 0 {
            Outcome::Draw
        } else {
            Outcome::InProgress
        }
    }

    /// the sub boards each player has won.
    #[inline]
    pub fn won_boards(&self, player: Player) -> u16 {
        self.won[player.index()]
    }

    /// the sub boards that are won or drawn.
    #[inline]
    pub fn decided_boards(&self) -> u16 {
        self.won[0] | self.won[1] | self.drawn
    }

    /// true if the move is in an active sub board and the cell is empty. Like the Java `isLegal` this does not look at
    /// whether the game is over; [`Board::legal_moves`] returns nothing once it is.
    #[inline]
    pub fn is_legal(&self, m: Move) -> bool {
        let (major, bit) = (m.major(), 1 << m.minor());
        self.is_active(major) && (self.pieces[0][major] | self.pieces[1][major]) & bit == 0
    }

    /// the legal moves in ascending cell order (the order the Java `getActions` uses); empty once the game is over.
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        if !self.is_over() {
            self.push_open_cells(&mut list);
        }
        list
    }

    /// the empty cells of the active sub boards, whether or not the game is over. This is what the Java `getActions`
    /// returns in every position, finished or not.
    pub fn open_cells(&self) -> MoveList {
        let mut list = MoveList::new();
        self.push_open_cells(&mut list);
        list
    }

    fn push_open_cells(&self, list: &mut MoveList) {
        let mut boards = self.active;
        while boards != 0 {
            let major = boards.trailing_zeros() as usize;
            boards &= boards - 1;
            let mut empty = !(self.pieces[0][major] | self.pieces[1][major]) & ALL_BOARDS;
            while empty != 0 {
                let minor = empty.trailing_zeros() as usize;
                empty &= empty - 1;
                list.push(Move((major * 9 + minor) as u8));
            }
        }
    }

    /// plays a move for the player to move.
    ///
    /// # Panics
    /// if the move is not legal or the game is over.
    #[inline]
    pub fn play(&mut self, m: Move) {
        if let Err(e) = self.try_play(m) {
            panic!("{e}");
        }
    }

    /// plays a move for the player to move, or leaves the board unchanged if it may not be played.
    pub fn try_play(&mut self, m: Move) -> Result<(), IllegalMove> {
        if self.is_over() || !self.is_legal(m) {
            return Err(IllegalMove(m));
        }
        let p = self.to_move.index();
        let (major, target) = (m.major(), m.minor());
        let board_bit = 1u16 << major;
        self.pieces[p][major] |= 1 << target;
        if has_line(self.pieces[p][major]) {
            self.won[p] |= board_bit;
        } else if self.pieces[0][major] | self.pieces[1][major] == ALL_BOARDS {
            self.drawn |= board_bit;
        }
        let decided = self.decided_boards();
        self.active = if decided & (1 << target) != 0 { ALL_BOARDS & !decided } else { 1 << target };
        self.to_move = self.to_move.other();
        self.outcome = game_outcome(self.won, decided);
        Ok(())
    }
}

/// the state of the game from the sub boards each player won and the ones that are decided (won or drawn). Drawn sub
/// boards belong to nobody and never complete a line.
fn game_outcome(won: [u16; 2], decided: u16) -> Outcome {
    if has_line(won[0]) {
        Outcome::Win(Player::One)
    } else if has_line(won[1]) {
        Outcome::Win(Player::Two)
    } else if decided == ALL_BOARDS {
        Outcome::Draw
    } else {
        Outcome::InProgress
    }
}

impl fmt::Debug for Board {
    /// a 9x9 picture like the Java `toString`: `X`/`O` pieces, `*` marks the active sub boards.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{:?} to move, {:?}", self.to_move, self.outcome)?;
        for row in 0..9 {
            if row > 0 && row % 3 == 0 {
                writeln!(f, "------+-------+------")?;
            }
            for col in 0..9 {
                if col > 0 && col % 3 == 0 {
                    write!(f, "| ")?;
                }
                let cell = ((row / 3) * 3 + col / 3) * 9 + (row % 3) * 3 + col % 3;
                let c = match self.cell(cell) {
                    Some(Player::One) => 'X',
                    Some(Player::Two) => 'O',
                    None if self.is_active(cell / 9) => '*',
                    None => '.',
                };
                write!(f, "{c} ")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(major: usize, minor: usize) -> Move {
        Move::new(major * 9 + minor)
    }

    #[test]
    fn empty_board_allows_all_81_moves() {
        let board = Board::new();
        assert_eq!(board.legal_moves().len(), 81);
        assert_eq!(board.to_move(), Player::One);
        assert_eq!(board.outcome(), Outcome::InProgress);
    }

    #[test]
    fn a_move_sends_the_opponent_to_the_matching_sub_board() {
        let mut board = Board::new();
        board.play(mv(4, 2));
        assert_eq!(board.active_boards(), 1 << 2);
        assert_eq!(board.to_move(), Player::Two);
        assert!(board.legal_moves().iter().all(|m| m.major() == 2));
        assert_eq!(board.legal_moves().len(), 9);
    }

    #[test]
    fn being_sent_to_a_decided_sub_board_opens_every_undecided_one() {
        // X plays cells 3, 4, 5 of sub board 0 (its middle row); each X move sends O to sub board 3, 4 or 5, and O's
        // answer in cell 0 of that board sends X back to sub board 0.
        let moves = [mv(0, 3), mv(3, 0), mv(0, 4), mv(4, 0), mv(0, 5), mv(5, 0)];
        let board = Board::from_moves(&moves).unwrap();
        assert_eq!(board.sub_board(0), Outcome::Win(Player::One));
        // O's last move sent X to the won sub board 0, so every undecided sub board opens.
        assert_eq!(board.active_boards(), ALL_BOARDS & !1);
        // 8 open sub boards of 9 cells, minus O's three pieces in sub boards 3, 4 and 5
        assert_eq!(board.legal_moves().len(), 8 * 9 - 3);
    }

    #[test]
    fn illegal_moves_are_refused_and_leave_the_board_alone() {
        let mut board = Board::new();
        board.play(mv(4, 2));
        let before = board;
        assert_eq!(board.try_play(mv(4, 3)), Err(IllegalMove(mv(4, 3)))); // wrong sub board
        board.play(mv(2, 4));
        assert_eq!(board.try_play(mv(4, 2)), Err(IllegalMove(mv(4, 2)))); // occupied
        assert_ne!(before, board);
    }

    #[test]
    fn the_game_is_decided_by_lines_of_won_sub_boards_only() {
        assert_eq!(game_outcome([0b000_000_111, 0], 0b000_000_111), Outcome::Win(Player::One));
        assert_eq!(game_outcome([0, 0b100_010_001], 0b100_010_001), Outcome::Win(Player::Two));
        // X owns two of the top row and the third is drawn: no line, and the game goes on
        assert_eq!(game_outcome([0b000_000_011, 0], 0b000_000_111), Outcome::InProgress);
        // everything decided, nobody has a line: a draw, even though sub boards 2, 5 and 8 (a column) are all drawn.
        // X has 0, 4, 6 and O has 1, 3, 7.
        assert_eq!(game_outcome([0b001_010_001, 0b010_001_010], ALL_BOARDS), Outcome::Draw);
    }

    #[test]
    fn win_table_knows_the_eight_lines() {
        for line in LINES {
            assert!(has_line(line));
            assert!(has_line(line | 0b1_0000_0000));
        }
        assert!(!has_line(0b000_000_011));
        assert!(!has_line(0b110_101_011)); // no line among these
        assert!(!has_line(0));
    }
}
