use crate::chess::{
    bitmask::Bitmask,
    board::{Board, CastlingRights, MoveGenMasks},
    moves::{Move, MoveType},
    prng::{RAND_CASTLING, RAND_COLOR, RAND_EN_PASSANT, RAND_PLACEMENT},
    types::{Color, Direction, Piece, Position},
};
use arrayvec::ArrayVec;

pub(crate) const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Result of a finished game, from the perspective of the side to move.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum Outcome {
    Checkmate,
    Draw,
}

#[derive(Clone)]
struct UndoRecord {
    mv: Move,
    captured: Option<Piece>,
    en_passant: Option<Position>,
    castling_rights: CastlingRights,
    halfmove_clock: usize,
    hash: u64,
}

#[derive(Clone)]
pub(crate) struct State {
    pub(crate) board: Board,
    pub(crate) turn: Color,
    /// The square a pawn just passed with a double push, if a pawn of the side to move attacks it.
    /// The capture may still be illegal, if the capturing pawn is pinned.
    pub(crate) en_passant: Option<Position>,
    pub(crate) castling_rights: CastlingRights,
    pub(crate) fullmove_number: usize,
    pub(crate) halfmove_clock: usize,
    hash: u64,
    history: Vec<UndoRecord>,
}

impl State {
    pub(crate) fn new() -> Self {
        Self::from_fen(START_FEN)
    }

    /// Parses a position given from outside, such as by a chess GUI, rejecting any that is
    /// malformed or impossible. The halfmove clock and fullmove number may be left out.
    pub(crate) fn parse_fen(fen: &str) -> Result<Self, String> {
        let mut fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() == 4 {
            fields.extend(["0", "1"]);
        }
        let &[board, turn, castling, en_passant, halfmove, fullmove] = fields.as_slice() else {
            return Err(format!("a FEN has 4 or 6 fields, not {}", fields.len()));
        };

        let ranks: Vec<&str> = board.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("the board has 8 ranks, not {}", ranks.len()));
        }
        for (i, rank) in ranks.iter().enumerate() {
            let mut files = 0;
            for c in rank.chars() {
                match c {
                    '1'..='8' => files += c.to_digit(10).unwrap(),
                    'P' | 'N' | 'B' | 'R' | 'Q' | 'K' | 'p' | 'n' | 'b' | 'r' | 'q' | 'k' => {
                        if (i == 0 || i == 7) && c.eq_ignore_ascii_case(&'p') {
                            return Err(format!("a pawn on rank {}", 8 - i));
                        }
                        files += 1
                    }
                    _ => return Err(format!("{c:?} isn't a piece or a count of empty squares")),
                }
            }
            if files != 8 {
                return Err(format!("rank {} has {files} squares, not 8", 8 - i));
            }
        }
        for king in ['K', 'k'] {
            let count = board.chars().filter(|&c| c == king).count();
            if count != 1 {
                return Err(format!("{count} {king} kings, not 1"));
            }
        }

        if turn != "w" && turn != "b" {
            return Err(format!("the side to move is w or b, not {turn:?}"));
        }
        let castling_ok = castling == "-"
            || (!castling.is_empty()
                && castling.chars().all(|c| "KQkq".contains(c))
                && castling.chars().all(|c| castling.matches(c).count() == 1));
        if !castling_ok {
            return Err(format!(
                "castling rights are - or some of KQkq, not {castling:?}"
            ));
        }
        let en_passant_rank = if turn == "w" { b'6' } else { b'3' };
        if en_passant != "-"
            && (Position::from_fen(en_passant).is_none()
                || en_passant.as_bytes()[1] != en_passant_rank)
        {
            return Err(format!("{en_passant:?} can't be an en passant square here"));
        }
        let halfmove_clock: usize = halfmove
            .parse()
            .map_err(|_| format!("the halfmove clock is a count, not {halfmove:?}"))?;
        let fullmove_number: usize = fullmove
            .parse()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| format!("the fullmove number counts from 1, not {fullmove:?}"))?;

        let state = Self::from_fen(&format!(
            "{board} {turn} {castling} {en_passant} {halfmove_clock} {fullmove_number}"
        ));
        // Each right needs its king and rook still on their squares, or castling would move
        // pieces that aren't there
        for (right, king, rook, name) in [
            (
                CastlingRights::KING_SIDE[Color::White],
                Position::E1,
                Position::H1,
                'K',
            ),
            (
                CastlingRights::QUEEN_SIDE[Color::White],
                Position::E1,
                Position::A1,
                'Q',
            ),
            (
                CastlingRights::KING_SIDE[Color::Black],
                Position::E8,
                Position::H8,
                'k',
            ),
            (
                CastlingRights::QUEEN_SIDE[Color::Black],
                Position::E8,
                Position::A8,
                'q',
            ),
        ] {
            let color = if name.is_ascii_uppercase() {
                Color::White
            } else {
                Color::Black
            };
            if state.castling_rights.has(right)
                && (state.board.mailbox[king] != Some(Piece::king(color))
                    || state.board.mailbox[rook] != Some(Piece::rook(color)))
            {
                return Err(format!(
                    "castling right {name} without its king and rook at home"
                ));
            }
        }
        if state.board.move_gen_masks(state.turn.flip()).check_mask != Bitmask::FULL {
            return Err("the side not to move is in check".to_string());
        }
        Ok(state)
    }

    pub(crate) fn from_fen(fen: &str) -> Self {
        let parts: ArrayVec<&str, 6> = fen.split_whitespace().collect();
        let mut state = Self {
            board: Board::from_fen(parts[0]),
            turn: Color::from_fen(parts[1]),
            castling_rights: CastlingRights::from_fen(parts[2]),
            en_passant: Position::from_fen(parts[3]),
            halfmove_clock: parts[4].parse().unwrap(),
            fullmove_number: parts[5].parse().unwrap(),
            hash: 0,
            history: Vec::with_capacity(64),
        };
        state.en_passant = state
            .en_passant
            .filter(|&square| state.is_en_passant_attacked(square, state.turn));
        state.generate_hash();
        state
    }

    pub(crate) fn to_fen(&self) -> String {
        let turn = match self.turn {
            Color::White => 'w',
            Color::Black => 'b',
        };
        let en_passant = self
            .en_passant
            .map_or_else(|| "-".to_string(), |position| position.to_string());

        format!(
            "{} {} {} {} {} {}",
            self.board.to_fen(),
            turn,
            self.castling_rights,
            en_passant,
            self.halfmove_clock,
            self.fullmove_number
        )
    }

    // ------------------------------------------------------------------------
    // Move Making
    // ------------------------------------------------------------------------

    pub(crate) fn make_move(&mut self, mv: Move) {
        let (from, to, move_type) = mv.unpack();
        let (moved, captured) = self.board.move_piece(from, to);

        self.history.push(UndoRecord {
            mv,
            captured,
            en_passant: self.en_passant,
            castling_rights: self.castling_rights,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        });

        if let Some(piece) = moved {
            self.hash ^= RAND_PLACEMENT[piece][from];
            self.hash ^= RAND_PLACEMENT[piece][to];
        }
        if let Some(piece) = captured {
            self.hash ^= RAND_PLACEMENT[piece][to];
        }
        if let Some(pos) = self.en_passant {
            self.hash ^= RAND_EN_PASSANT[pos.file() as usize];
        }
        self.hash ^= RAND_CASTLING[self.castling_rights];

        match move_type {
            MoveType::DoublePush => self.make_move_double_push(from, to),
            MoveType::EnPassant => self.make_move_en_passant(from, to),
            MoveType::PromotionRook => self.make_move_promotion(to, Piece::rook(self.turn)),
            MoveType::PromotionKnight => self.make_move_promotion(to, Piece::knight(self.turn)),
            MoveType::PromotionBishop => self.make_move_promotion(to, Piece::bishop(self.turn)),
            MoveType::PromotionQueen => self.make_move_promotion(to, Piece::queen(self.turn)),
            MoveType::KingSideCastling => {
                self.make_move_castling(Position::KS_CASTLE_ROOK[self.turn])
            }
            MoveType::QueenSideCastling => {
                self.make_move_castling(Position::QS_CASTLE_ROOK[self.turn])
            }
            MoveType::Standard => self.make_move_standard(moved, captured),
        }

        self.castling_rights = self.castling_rights.update(from, to);
        self.fullmove_number += self.turn as usize;
        self.turn = self.turn.flip();
        self.hash ^= RAND_COLOR[Color::White];
        self.hash ^= RAND_COLOR[Color::Black];
        self.hash ^= RAND_CASTLING[self.castling_rights];
    }

    pub(crate) fn unmake_move(&mut self) {
        let Some(history) = self.history.pop() else {
            return;
        };

        self.hash = history.hash;
        self.en_passant = history.en_passant;
        self.castling_rights = history.castling_rights;
        self.halfmove_clock = history.halfmove_clock;
        self.turn = self.turn.flip();
        self.fullmove_number -= self.turn as usize;

        let from = history.mv.from();
        let to = history.mv.to();
        let move_type = history.mv.move_type();

        self.board.move_piece(to, from);

        if let Some(captured) = history.captured {
            self.board.set_piece(to, captured);
        }

        match move_type {
            MoveType::EnPassant => {
                let captured = Position::en_passant_captured(from, to);
                self.board
                    .set_piece(captured, Piece::pawn(self.turn.flip()));
            }
            MoveType::PromotionRook
            | MoveType::PromotionKnight
            | MoveType::PromotionBishop
            | MoveType::PromotionQueen => {
                self.board.set_piece(from, Piece::pawn(self.turn));
            }
            MoveType::KingSideCastling | MoveType::QueenSideCastling => {
                let (rook_from, rook_to) = if move_type == MoveType::KingSideCastling {
                    Position::KS_CASTLE_ROOK[self.turn]
                } else {
                    Position::QS_CASTLE_ROOK[self.turn]
                };
                self.board.move_piece(rook_to, rook_from);
            }
            _ => (),
        }
    }

    // Records the square passed only if the opponent could capture there, so the position equals
    // the same one reached without a double push, and repetitions are found at once
    fn make_move_double_push(&mut self, from: Position, to: Position) {
        let passed = Position::middle_of(from, to);
        self.en_passant = None;
        if self.is_en_passant_attacked(passed, self.turn.flip()) {
            self.en_passant = Some(passed);
            self.hash ^= RAND_EN_PASSANT[passed.file() as usize];
        }
        self.halfmove_clock = 0;
    }

    // Whether a pawn of `capturer` attacks `square`
    fn is_en_passant_attacked(&self, square: Position, capturer: Color) -> bool {
        Bitmask::PAWN_ATTACK_MASKS[capturer.flip()][square]
            & self.board.pieces[Piece::pawn(capturer)]
            != Bitmask::EMPTY
    }

    fn make_move_en_passant(&mut self, from: Position, to: Position) {
        let captured = Position::en_passant_captured(from, to);
        self.board.unset_piece(captured);
        self.en_passant = None;
        self.halfmove_clock = 0;
        self.hash ^= RAND_PLACEMENT[Piece::pawn(self.turn.flip())][captured];
    }

    // The pawn has already moved to `to`, so it's replaced there
    fn make_move_promotion(&mut self, to: Position, promoted: Piece) {
        self.board.set_piece(to, promoted);
        self.en_passant = None;
        self.halfmove_clock = 0;
        self.hash ^= RAND_PLACEMENT[Piece::pawn(self.turn)][to];
        self.hash ^= RAND_PLACEMENT[promoted][to];
    }

    // The king has already moved, so this moves the rook
    fn make_move_castling(&mut self, (rook_from, rook_to): (Position, Position)) {
        self.board.move_piece(rook_from, rook_to);
        self.en_passant = None;
        self.halfmove_clock += 1;
        self.hash ^= RAND_PLACEMENT[Piece::rook(self.turn)][rook_from];
        self.hash ^= RAND_PLACEMENT[Piece::rook(self.turn)][rook_to];
    }

    fn make_move_standard(&mut self, moved: Option<Piece>, captured: Option<Piece>) {
        self.en_passant = None;

        if matches!(moved, Some(Piece::WhitePawn | Piece::BlackPawn)) || captured.is_some() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
    }

    // ------------------------------------------------------------------------
    // Move Generation
    // ------------------------------------------------------------------------

    pub(crate) fn generate_moves(&self) -> ArrayVec<Move, 218> {
        let mut moves = ArrayVec::<Move, 218>::new();
        let masks = self.board.move_gen_masks(self.turn);

        if !masks.is_double_check() {
            self.board.pieces[Piece::pawn(self.turn)]
                .for_each(|position| self.generate_pawn_moves(position, &masks, &mut moves));
            let occupancy = self.board.occupancy;
            self.board.pieces[Piece::knight(self.turn)].for_each(|position| {
                let attack_mask = Bitmask::KNIGHT_ATTACK_MASKS[position];
                self.generate_piece_moves(position, attack_mask, &masks, &mut moves)
            });
            self.board.pieces[Piece::bishop(self.turn)].for_each(|position| {
                let attack_mask = Bitmask::bishop_attack_mask(position, occupancy);
                self.generate_piece_moves(position, attack_mask, &masks, &mut moves)
            });
            self.board.pieces[Piece::rook(self.turn)].for_each(|position| {
                let attack_mask = Bitmask::rook_attack_mask(position, occupancy);
                self.generate_piece_moves(position, attack_mask, &masks, &mut moves)
            });
            self.board.pieces[Piece::queen(self.turn)].for_each(|position| {
                let attack_mask = Bitmask::queen_attack_mask(position, occupancy);
                self.generate_piece_moves(position, attack_mask, &masks, &mut moves)
            });
        }

        self.board.pieces[Piece::king(self.turn)]
            .for_each(|position| self.generate_king_moves(position, &mut moves));

        moves
    }

    fn generate_pawn_moves(
        &self,
        position: Position,
        masks: &MoveGenMasks,
        moves: &mut ArrayVec<Move, 218>,
    ) {
        let legal_mask = masks.pin_rays[position] & masks.check_mask;
        let (forward_delta, start_rank_mask, end_rank_mask) = match self.turn {
            Color::White => (8i8, Bitmask::RANKS[1], Bitmask::RANKS[7]),
            Color::Black => (-8i8, Bitmask::RANKS[6], Bitmask::RANKS[0]),
        };

        'push: {
            let single_push_position = position.offset_unchecked(forward_delta);

            if self.board.is_occupied(single_push_position) {
                break 'push;
            }

            if legal_mask.contains(single_push_position) {
                push_pawn_move(position, single_push_position, end_rank_mask, moves);
            }

            if start_rank_mask.contains(position) {
                let double_push_position = single_push_position.offset_unchecked(forward_delta);

                if !self.board.is_occupied(double_push_position)
                    && legal_mask.contains(double_push_position)
                {
                    moves.push(Move::new(
                        position,
                        double_push_position,
                        MoveType::DoublePush,
                    ));
                }
            }
        }

        let attack_mask = Bitmask::PAWN_ATTACK_MASKS[self.turn][position];

        if let Some(en_passant) = self.en_passant {
            if attack_mask.contains(en_passant)
                && self.is_en_passant_legal(position, en_passant, masks)
            {
                moves.push(Move::new(position, en_passant, MoveType::EnPassant));
            }
        }

        let opponent_mask = self.board.colors[self.turn.flip()];
        (attack_mask & opponent_mask & legal_mask)
            .for_each(|p| push_pawn_move(position, p, end_rank_mask, moves));
    }

    // Moves to the squares a knight, bishop, rook or queen on `position` attacks, except the side's
    // own pieces and squares that leave its king in check
    fn generate_piece_moves(
        &self,
        position: Position,
        attack_mask: Bitmask,
        masks: &MoveGenMasks,
        moves: &mut ArrayVec<Move, 218>,
    ) {
        let legal_mask = masks.pin_rays[position] & masks.check_mask;
        let friendly_mask = self.board.colors[self.turn];
        (attack_mask & !friendly_mask & legal_mask)
            .for_each(|p| moves.push(Move::new(position, p, MoveType::Standard)));
    }

    fn generate_king_moves(&self, position: Position, moves: &mut ArrayVec<Move, 218>) {
        let attack_mask = Bitmask::KING_ATTACK_MASKS[position];
        let friendly_mask = self.board.colors[self.turn];
        let opponent_attack_mask = self
            .board
            .color_attack_mask(self.turn.flip(), self.board.pieces[Piece::king(self.turn)]);

        (attack_mask & !friendly_mask & !opponent_attack_mask)
            .for_each(|p| moves.push(Move::new(position, p, MoveType::Standard)));

        if self
            .castling_rights
            .has(CastlingRights::QUEEN_SIDE[self.turn])
            && Bitmask::QS_CASTLE_PATH[self.turn] & opponent_attack_mask == Bitmask::EMPTY
            && Bitmask::QS_CASTLE_GAP[self.turn] & self.board.occupancy == Bitmask::EMPTY
        {
            moves.push(Move::QUEEN_SIDE_CASTLING[self.turn]);
        }

        if self
            .castling_rights
            .has(CastlingRights::KING_SIDE[self.turn])
            && Bitmask::KS_CASTLE_PATH[self.turn] & opponent_attack_mask == Bitmask::EMPTY
            && Bitmask::KS_CASTLE_GAP[self.turn] & self.board.occupancy == Bitmask::EMPTY
        {
            moves.push(Move::KING_SIDE_CASTLING[self.turn]);
        }
    }

    fn is_en_passant_legal(
        &self,
        attacker: Position,
        en_passant: Position,
        masks: &MoveGenMasks,
    ) -> bool {
        if !masks.pin_rays[attacker].contains(en_passant) {
            return false;
        }

        let captured = Position::en_passant_captured(attacker, en_passant);

        if masks.check_mask & (en_passant.mask() | captured.mask()) == Bitmask::EMPTY {
            return false;
        }

        let king_pos = self.board.pieces[Piece::king(self.turn)].lsb();
        if king_pos.rank() != attacker.rank() {
            return true;
        }

        let opponent_sliders = self.board.pieces[Piece::rook(self.turn.flip())]
            | self.board.pieces[Piece::queen(self.turn.flip())];

        let occupancy_after = self.board.occupancy & !(attacker.mask() | captured.mask());

        // Capturing takes both pawns off the king's rank, which could expose it to a rook or queen
        [Direction::West, Direction::East].iter().all(|&direction| {
            let attackers = Bitmask::RAYS[direction][king_pos] & opponent_sliders;
            attackers == Bitmask::EMPTY
                || Bitmask::BETWEEN_MASKS[attackers.nearest(direction)][king_pos] & occupancy_after
                    != Bitmask::EMPTY
        })
    }

    // ------------------------------------------------------------------------
    // Game Outcome
    // ------------------------------------------------------------------------

    /// `moves` must be the legal moves of the current position.
    pub(crate) fn outcome(&self, moves: &[Move]) -> Option<Outcome> {
        if moves.is_empty() {
            return Some(if self.is_in_check() {
                Outcome::Checkmate
            } else {
                Outcome::Draw
            });
        }

        let is_draw = self.halfmove_clock >= 100
            || self.repetitions() >= 2
            || self.is_insufficient_material();

        is_draw.then_some(Outcome::Draw)
    }

    fn is_in_check(&self) -> bool {
        self.board.move_gen_masks(self.turn).check_mask != Bitmask::FULL
    }

    /// Counts earlier occurrences of the current position. Only positions since the last
    /// irreversible move can match, and only every other ply has the same side to move.
    pub(crate) fn repetitions(&self) -> usize {
        self.history
            .iter()
            .rev()
            .take(self.halfmove_clock)
            .skip(1)
            .step_by(2)
            .filter(|record| record.hash == self.hash)
            .count()
    }

    /// Bare kings, or a single knight or bishop against a bare king.
    fn is_insufficient_material(&self) -> bool {
        let pieces = &self.board.pieces;
        let pawns_and_majors = |color| {
            pieces[Piece::pawn(color)] | pieces[Piece::rook(color)] | pieces[Piece::queen(color)]
        };

        (pawns_and_majors(Color::White) | pawns_and_majors(Color::Black)) == Bitmask::EMPTY
            && self.board.occupancy.0.count_ones() <= 3
    }

    // ------------------------------------------------------------------------
    // Zobrist Hashing
    // ------------------------------------------------------------------------

    fn generate_hash(&mut self) {
        self.hash = 0;

        self.board.mailbox.iter().enumerate().for_each(|(i, sqr)| {
            if let Some(piece) = *sqr {
                self.hash ^= RAND_PLACEMENT[piece][i];
            };
        });

        if let Some(en_passant) = self.en_passant {
            self.hash ^= RAND_EN_PASSANT[en_passant.file() as usize];
        }

        self.hash ^= RAND_CASTLING[self.castling_rights];
        self.hash ^= RAND_COLOR[self.turn];
    }

    // ------------------------------------------------------------------------
    // Performance Testing
    // ------------------------------------------------------------------------

    pub(crate) fn perft(&mut self, depth: u8) -> u64 {
        if depth == 0 {
            return 1;
        }

        let mut nodes = 0;
        let moves = self.generate_moves();

        for m in moves {
            self.make_move(m);
            nodes += self.perft(depth - 1);
            self.unmake_move();
        }

        nodes
    }

    pub(crate) fn divide(&mut self, depth: u8) {
        if depth == 0 {
            return;
        }

        println!("--- Divide Depth {} ---", depth);
        let mut total_nodes = 0;
        let moves = self.generate_moves();

        for m in moves {
            self.make_move(m);
            let nodes = self.perft(depth - 1);
            self.unmake_move();

            println!("{}: {}", m, nodes);
            total_nodes += nodes;
        }

        println!("\nTotal nodes: {}", total_nodes);
    }
}

// A pawn move to `to`, or its four promotions if `to` is on the last rank
fn push_pawn_move(
    from: Position,
    to: Position,
    end_rank_mask: Bitmask,
    moves: &mut ArrayVec<Move, 218>,
) {
    if end_rank_mask.contains(to) {
        moves.extend(
            [
                MoveType::PromotionQueen,
                MoveType::PromotionRook,
                MoveType::PromotionBishop,
                MoveType::PromotionKnight,
            ]
            .map(|promotion| Move::new(from, to, promotion)),
        );
    } else {
        moves.push(Move::new(from, to, MoveType::Standard));
    }
}

impl std::fmt::Display for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.board)?;
        writeln!(f, "Turn: {}", self.turn)?;
        writeln!(f, "Castling: {}", self.castling_rights)?;
        match self.en_passant {
            Some(p) => writeln!(f, "En Passant: {}", p)?,
            None => writeln!(f, "En Passant: -")?,
        };
        writeln!(f, "Halfmove Clock: {}", self.halfmove_clock)?;
        writeln!(f, "Fullmove Number: {}", self.fullmove_number)
    }
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_depth_1() {
        let mut state = State::new();
        assert_eq!(state.perft(1), 20);
    }

    #[test]
    fn perft_depth_2() {
        let mut state = State::new();
        assert_eq!(state.perft(2), 400);
    }

    #[test]
    fn perft_depth_3() {
        let mut state = State::new();
        assert_eq!(state.perft(3), 8_902);
    }

    #[test]
    fn perft_depth_4() {
        let mut state = State::new();
        assert_eq!(state.perft(4), 197_281);
    }

    #[test]
    fn perft_depth_5() {
        let mut state = State::new();
        assert_eq!(state.perft(5), 4_865_609);
    }

    fn outcome_of(fen: &str) -> Option<Outcome> {
        let state = State::from_fen(fen);
        state.outcome(&state.generate_moves())
    }

    fn play(state: &mut State, moves: &[&str]) {
        for uci in moves {
            let mv = state
                .generate_moves()
                .into_iter()
                .find(|mv| mv.to_string() == *uci)
                .unwrap_or_else(|| panic!("illegal move {uci}"));
            state.make_move(mv);
        }
    }

    #[test]
    fn valid_positions_parse_like_trusted_ones() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
            "8/8/8/8/8/8/8/K6k w - - 99 120",
        ] {
            assert_eq!(
                State::parse_fen(fen).unwrap().to_fen(),
                State::from_fen(fen).to_fen()
            );
        }
        let short = State::parse_fen("8/8/8/8/8/8/8/K6k b - -").unwrap();
        assert_eq!(short.to_fen(), "8/8/8/8/8/8/8/K6k b - - 0 1");
    }

    #[test]
    fn impossible_or_malformed_positions_are_rejected() {
        for (fen, why) in [
            ("8/8/8/8/8/8/8/K6k w -", "4 or 6 fields"),
            ("8/8/8/8/8/8/K6k w - - 0 1", "8 ranks"),
            ("8/8/8/8/8/8/8/K5k w - - 0 1", "rank 1 has 7"),
            ("8/8/8/8/8/8/8/K6kx w - - 0 1", "'x'"),
            ("8/8/8/8/8/8/8/K6é w - - 0 1", "'é'"),
            ("8/8/8/8/8/8/8/KK5k w - - 0 1", "2 K kings"),
            ("8/8/8/8/8/8/8/K7 w - - 0 1", "0 k kings"),
            ("P7/8/8/8/8/8/8/K6k w - - 0 1", "a pawn on rank 8"),
            ("8/8/8/8/8/8/8/K6k x - - 0 1", "w or b"),
            ("8/8/8/8/8/8/8/K6k w KK - 0 1", "some of KQkq"),
            ("8/8/8/8/8/8/8/K6k w K - 0 1", "castling right K"),
            ("8/8/8/8/8/8/8/K6k w - e3 0 1", "en passant"),
            ("8/8/8/8/8/8/8/K6k w - A1 0 1", "en passant"),
            ("8/8/8/8/8/8/8/K6k w - - x 1", "halfmove clock"),
            ("8/8/8/8/8/8/8/K6k w - - 0 0", "fullmove number"),
            (
                "8/8/8/8/8/8/8/K5Rk w - - 0 1",
                "side not to move is in check",
            ),
        ] {
            let error = State::parse_fen(fen).map(|_| ()).unwrap_err();
            assert!(error.contains(why), "{fen}: {error}");
        }
    }

    #[test]
    fn malformed_squares_are_not_squares() {
        for square in ["e9", "i1", "A1", "e", "e44", "é", ""] {
            assert!(Position::from_fen(square).is_none(), "{square}");
        }
        assert_eq!(Position::from_fen("h8"), Some(Position::H8));
    }

    #[test]
    fn promotions_print_in_uci_notation() {
        let state = State::from_fen("8/P7/8/8/8/8/8/K6k w - - 0 1");
        let moves: Vec<String> = state
            .generate_moves()
            .iter()
            .map(|mv| mv.to_string())
            .collect();
        for promotion in ["a7a8q", "a7a8r", "a7a8b", "a7a8n"] {
            assert!(moves.contains(&promotion.to_string()), "{moves:?}");
        }
    }

    #[test]
    fn outcome_start_position() {
        assert_eq!(outcome_of(START_FEN), None);
    }

    #[test]
    fn outcome_checkmate() {
        // Fool's mate: white is mated
        assert_eq!(
            outcome_of("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
            Some(Outcome::Checkmate)
        );
        // Back rank: black is mated
        assert_eq!(
            outcome_of("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"),
            Some(Outcome::Checkmate)
        );
    }

    #[test]
    fn outcome_check_is_not_checkmate() {
        assert_eq!(outcome_of("4k3/8/8/8/8/8/8/R3K3 b - - 0 1"), None);
        assert_eq!(outcome_of("R3k3/8/8/8/8/8/8/4K3 b - - 0 1"), None);
    }

    #[test]
    fn outcome_stalemate() {
        assert_eq!(
            outcome_of("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"),
            Some(Outcome::Draw)
        );
    }

    #[test]
    fn outcome_fifty_move_rule() {
        assert_eq!(outcome_of("8/8/8/4k3/8/8/4K3/4R3 w - - 99 80"), None);
        assert_eq!(
            outcome_of("8/8/8/4k3/8/8/4K3/4R3 w - - 100 80"),
            Some(Outcome::Draw)
        );
    }

    #[test]
    fn outcome_checkmate_beats_fifty_move_rule() {
        assert_eq!(
            outcome_of("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80"),
            Some(Outcome::Checkmate)
        );
    }

    #[test]
    fn outcome_insufficient_material() {
        assert_eq!(
            outcome_of("8/8/8/4k3/8/8/4K3/8 w - - 0 1"),
            Some(Outcome::Draw)
        );
        assert_eq!(
            outcome_of("8/8/8/4k3/8/8/4K3/5N2 w - - 0 1"),
            Some(Outcome::Draw)
        );
        assert_eq!(
            outcome_of("8/8/8/4k3/8/8/4K3/5b2 w - - 0 1"),
            Some(Outcome::Draw)
        );
        assert_eq!(outcome_of("8/8/8/4k3/8/8/4K3/4NN2 w - - 0 1"), None);
        assert_eq!(outcome_of("8/8/8/4k3/8/8/4K3/4R3 w - - 0 1"), None);
        assert_eq!(outcome_of("8/8/8/4k3/8/8/4KP2/8 w - - 0 1"), None);
    }

    #[test]
    fn fen_round_trips() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "8/8/8/4k3/8/8/4K3/4R3 b - - 99 80",
        ] {
            assert_eq!(State::from_fen(fen).to_fen(), fen);
        }
    }

    #[test]
    fn en_passant_squares_only_where_a_pawn_can_capture() {
        // No white pawn attacks e6
        let parsed =
            State::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2");
        assert_eq!(parsed.en_passant, None);

        let mut state = State::new();
        play(&mut state, &["e2e4"]);
        assert_eq!(state.en_passant, None);
        play(&mut state, &["d7d5", "e4e5", "f7f5"]);
        assert_eq!(state.en_passant, Position::from_fen("f6"));
        assert_eq!(State::from_fen(&state.to_fen()).hash, state.hash);
    }

    #[test]
    fn fen_of_a_played_position() {
        // Castling, captures of rights, a double push allowing en passant and the clocks
        let mut state = State::new();
        play(
            &mut state,
            &[
                "e2e4", "c7c5", "g1f3", "d7d6", "f1e2", "b8c6", "e1g1", "c5c4", "d2d4",
            ],
        );

        let fen = state.to_fen();
        assert_eq!(
            fen,
            "r1bqkbnr/pp2pppp/2np4/8/2pPP3/5N2/PPP1BPPP/RNBQ1RK1 b kq d3 0 5"
        );

        // The incrementally updated hash matches one computed from scratch
        let parsed = State::from_fen(&fen);
        assert_eq!(parsed.hash, state.hash);
        assert_eq!(parsed.generate_moves(), state.generate_moves());
    }

    #[test]
    fn outcome_threefold_repetition() {
        let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"];
        let mut state = State::new();

        play(&mut state, &shuffle);
        assert_eq!(state.repetitions(), 1);
        assert_eq!(state.outcome(&state.generate_moves()), None);

        play(&mut state, &shuffle);
        assert_eq!(state.repetitions(), 2);
        assert_eq!(state.outcome(&state.generate_moves()), Some(Outcome::Draw));

        state.unmake_move();
        assert_eq!(state.outcome(&state.generate_moves()), None);
    }

    #[test]
    fn repetition_right_after_a_double_push() {
        // The position after 1. e4 returns after the knights go out and back
        let mut state = State::new();
        play(&mut state, &["e2e4", "g8f6", "g1f3", "f6g8", "f3g1"]);
        assert_eq!(state.repetitions(), 1);
    }

    #[test]
    fn repetition_requires_same_side_to_move() {
        // White triangulates, so the starting placement returns with black to move
        let mut state = State::from_fen("7k/8/8/8/8/8/7P/K7 w - - 0 1");
        play(&mut state, &["a1b1", "h8g8", "b1b2", "g8h8", "b2a1"]);
        assert_eq!(state.repetitions(), 0);
    }

    #[test]
    fn repetition_requires_same_castling_rights() {
        let shuffle = ["e1e2", "e8e7", "e2e1", "e7e8"];
        let mut state = State::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");

        play(&mut state, &shuffle);
        assert_eq!(state.repetitions(), 0);

        play(&mut state, &shuffle);
        assert_eq!(state.repetitions(), 1);
    }
}
