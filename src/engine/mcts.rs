use crate::{
    chess::{moves::Move, Outcome, State},
    engine::model::{Evaluation, TransformerModel},
};
use arrayvec::ArrayVec;
use burn::{config::Config, tensor::backend::Backend};
use rand::{
    distr::{weighted::WeightedIndex, Distribution},
    Rng,
};
use std::{cmp::Ordering, ops::Range};

#[derive(Clone, Copy)]
struct Node {
    mv: Option<Move>,
    // Searches are capped at 65,535 visits, since samples store them in 16 bits
    n_visits: u32,
    // From the perspective of the side to move at this node
    value_sum: f32,
    prior: f32,
    // Exact value for the side to move, so the model is never asked to guess it: of a finished
    // game, -1 for checkmate and 0 for a draw, or of a position proven won or lost
    terminal: Option<i8>,
    // Children are pushed together on expansion, so they occupy a contiguous range of nodes
    first_child: u32,
    n_children: u8,
}

impl Node {
    fn new(mv: Option<Move>, prior: f32) -> Self {
        Self {
            mv,
            n_visits: 0,
            value_sum: 0.0,
            prior,
            terminal: None,
            first_child: 0,
            n_children: 0,
        }
    }

    fn children(&self) -> Range<usize> {
        let first = self.first_child as usize;
        first..first + self.n_children as usize
    }

    fn q_val(&self) -> f32 {
        if let Some(value) = self.terminal {
            value as f32
        } else if self.n_visits == 0 {
            0.0
        } else {
            self.value_sum / self.n_visits as f32
        }
    }

    fn record_visit(&mut self, val: f32) {
        self.n_visits += 1;
        self.value_sum += val;
    }
}

// Boredom reaches its full strength this many plies after the last capture or pawn move, and once
// the side to move's value reaches BORED_VALUE
const PATIENCE: f32 = 20.0;
const BORED_VALUE: f32 = 0.5;

/// What the search does beyond AlphaZero's, mostly to finish won games (`docs/training.md`).
#[derive(Config, Debug)]
pub(crate) struct SearchOptions {
    /// Scores a position that already occurred, in the game or in the line searched, as a draw,
    /// instead of only its third occurrence
    #[config(default = true)]
    pub(crate) twofold_draws: bool,
    /// Marks positions won or lost once the search proves it: won if a move mates or leads to a
    /// lost position, lost if every move leads to a won one. A proven win is always played.
    #[config(default = true)]
    pub(crate) solve_mates: bool,
    /// First-play urgency: untried moves score as the parent's value, less this times the square
    /// root of the priors of the moves already tried, as in Leela. `None` scores them as draws,
    /// so a side that's winning hardly looks past the first moves it tries.
    #[config(default = "Some(0.0)")]
    pub(crate) fpu_reduction: Option<f32>,
    /// Boredom: when the side searching is winning, the share of its moves' priors that's spread
    /// evenly over all of them, growing from none right after a capture or pawn move to all of
    /// this after `PATIENCE` plies without one; 0 is off. At 0.5 it won a few more won endgames in
    /// play, with a network trained without any of these options, but made no measurable difference
    /// to training, so it's off by default.
    #[config(default = 0.0)]
    pub(crate) boredom: f32,
}

#[derive(Config, Debug)]
pub(crate) struct MctsConfig {
    /// How strongly selection favours moves with high priors and few visits over moves with good
    /// results so far
    #[config(default = 1.5)]
    c_puct: f32,
    /// Visits the root reaches in each search. A fresh search's first simulation expands the root,
    /// so the root's moves get `n_sims - 1` visits in total. A search that reuses a subtree starts
    /// with its visits and only runs the simulations still missing.
    #[config(default = 200)]
    pub(crate) n_sims: usize,
    #[config(default = "SearchOptions::new()")]
    options: SearchOptions,
}

/// A search tree that pauses whenever a simulation reaches a position the network must evaluate,
/// so many searches can share one batched evaluation.
pub(crate) struct Search {
    nodes: Vec<Node>,
    config: MctsConfig,
    // Visits the root reaches in this search: `config.n_sims` unless lowered for a fast search
    n_sims: usize,
    n_sims_done: usize,
    // Nodes from the root to the current leaf; empty between simulations
    path: Vec<usize>,
    leaf_moves: ArrayVec<Move, 218>,
}

impl Search {
    pub(crate) fn new(config: MctsConfig) -> Self {
        assert!(
            (0.0..=1.0).contains(&config.options.boredom),
            "boredom is a share, from 0 to 1"
        );
        let mut search = Self {
            nodes: vec![],
            n_sims: config.n_sims,
            config,
            n_sims_done: 0,
            path: vec![],
            leaf_moves: ArrayVec::new(),
        };
        search.reset();
        search
    }

    /// Discards the tree, ready to search a new position.
    pub(crate) fn reset(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::new(None, 1.0));
        self.n_sims = self.config.n_sims;
        self.n_sims_done = 0;
        self.path.clear();
    }

    /// Lowers the visits this search reaches from the configured `n_sims`, until the next `reset`
    /// or `reuse_subtree`.
    pub(crate) fn set_n_sims(&mut self, n_sims: usize) {
        self.n_sims = n_sims;
    }

    /// Keeps the subtree of the root's move `mv` as the new root, ready to search the position
    /// after `mv` with the visits it already has. Starts afresh if `mv` was never visited, or led
    /// to a repetition, which the search took for the end of the game.
    pub(crate) fn reuse_subtree(&mut self, mv: Move) {
        let child = self.nodes[0]
            .children()
            .find(|&i| self.nodes[i].mv == Some(mv))
            .filter(|&i| self.nodes[i].n_visits > 0)
            .filter(|&i| self.nodes[i].terminal.is_none() || self.nodes[i].n_children > 0);
        let Some(child) = child else {
            self.reset();
            return;
        };

        // Copies the subtree breadth first, so each node's children stay contiguous
        let mut nodes = Vec::with_capacity(self.config.n_sims * 4);
        nodes.push(Node {
            mv: None,
            ..self.nodes[child]
        });
        let mut next = 0;
        while next < nodes.len() {
            let children = nodes[next].children();
            nodes[next].first_child = nodes.len() as u32;
            nodes.extend(children.map(|i| self.nodes[i]));
            next += 1;
        }
        // Visits to a solved position don't reach its moves, but a root's do, so it only keeps
        // those that did. Its value is exact without them.
        if nodes[0].terminal.is_some() {
            let children = nodes[0].children();
            nodes[0].n_visits = 1 + nodes[children].iter().map(|n| n.n_visits).sum::<u32>();
        }

        self.nodes = nodes;
        self.n_sims = self.config.n_sims;
        self.n_sims_done = 0;
        self.path.clear();
    }

    /// Mixes into the priors of the root's moves with `mix`, if the root is already expanded, as a
    /// reused one is. A fresh root's priors come with its evaluation instead.
    pub(crate) fn mix_into_root_priors(&mut self, mix: impl FnOnce(&mut [f32])) {
        let children = self.nodes[0].children();
        if children.is_empty() {
            return;
        }
        let mut priors: Vec<f32> = children.clone().map(|i| self.nodes[i].prior).collect();
        mix(&mut priors);
        for (i, prior) in children.zip(priors) {
            self.nodes[i].prior = prior;
        }
    }

    /// Runs simulations until one reaches a position the network must evaluate, leaving `state`
    /// there with its legal moves in `leaf_moves`. Finished games are scored without the network.
    /// Returns false once the root has the search's visits, with `state` back at the root.
    pub(crate) fn next_leaf(&mut self, state: &mut State) -> bool {
        debug_assert!(
            self.path.is_empty(),
            "the pending leaf must be applied first"
        );

        match self.simulate(state, false) {
            Simulation::Leaf => true,
            Simulation::Waiting => unreachable!("only gather_leaves leaves positions waiting"),
            Simulation::Done => false,
        }
    }

    /// Runs simulations until `max` of them wait on the network, the root has the search's visits
    /// or is solved, or one reaches a position already waiting, and returns the positions to
    /// evaluate in one batch, for `apply_leaves`. Until then each waiting simulation counts as a
    /// visit lost by every side on its way down, a virtual loss, so the ones after it spread to
    /// other moves. `state` is back at the root.
    pub(crate) fn gather_leaves(&mut self, state: &mut State, max: usize) -> Vec<Leaf> {
        let mut leaves = vec![];
        while leaves.len() < max {
            if !matches!(self.simulate(state, true), Simulation::Leaf) {
                break;
            }
            let path = std::mem::take(&mut self.path);
            for &idx in &path {
                self.nodes[idx].record_visit(1.0);
            }
            leaves.push(Leaf {
                state: state.clone(),
                moves: std::mem::take(&mut self.leaf_moves),
                path,
            });
            for _ in 1..leaves.last().unwrap().path.len() {
                state.unmake_move();
            }
        }
        leaves
    }

    /// Expands each leaf `gather_leaves` returned with its evaluation, in the same order, and
    /// backs its value up the tree in place of its virtual loss.
    pub(crate) fn apply_leaves(&mut self, leaves: Vec<Leaf>, evaluations: Vec<Evaluation>) {
        debug_assert_eq!(leaves.len(), evaluations.len());
        for (leaf, evaluation) in leaves.into_iter().zip(evaluations) {
            for &idx in &leaf.path {
                self.nodes[idx].n_visits -= 1;
                self.nodes[idx].value_sum -= 1.0;
            }
            self.expand(*leaf.path.last().unwrap(), &leaf.moves, evaluation.priors);
            self.record(&leaf.path, evaluation.value);
        }
    }

    /// Visits the root has, counting those of a reused subtree.
    pub(crate) fn root_visits(&self) -> usize {
        self.nodes[0].n_visits as usize
    }

    /// Whether the root's result is certain, so more simulations can't change it.
    pub(crate) fn is_solved(&self) -> bool {
        self.nodes[0].terminal.is_some()
    }

    // Runs simulations until one reaches a position the network must evaluate, leaving `state`
    // there, the path to it in `path` and its legal moves in `leaf_moves`, or reaches one already
    // waiting for the network, or the root has the search's visits, or with `stop_solved`, is
    // solved. Finished games are scored without the network.
    fn simulate(&mut self, state: &mut State, stop_solved: bool) -> Simulation {
        while (self.nodes[0].n_visits as usize) < self.n_sims && !(stop_solved && self.is_solved())
        {
            let leaf = self.select(state);

            if let Some(value) = self.nodes[leaf].terminal {
                self.prove();
                self.backup(state, value as f32);
                continue;
            }
            // Visited but not expanded: a virtual loss
            if self.nodes[leaf].n_visits > 0 {
                self.unwind(state);
                return Simulation::Waiting;
            }

            let moves = state.generate_moves();
            // The root may repeat a position itself, and still needs a move
            let repeats = self.config.options.twofold_draws && leaf != 0 && state.repetitions() > 0;
            let outcome = state.outcome(&moves);
            if let Some(outcome) = outcome.or(repeats.then_some(Outcome::Draw)) {
                let value = match outcome {
                    Outcome::Checkmate => -1,
                    Outcome::Draw => 0,
                };
                self.nodes[leaf].terminal = Some(value);
                self.prove();
                self.backup(state, value as f32);
                continue;
            }

            self.leaf_moves = moves;
            return Simulation::Leaf;
        }

        Simulation::Done
    }

    pub(crate) fn leaf_moves(&self) -> &[Move] {
        &self.leaf_moves
    }

    /// Whether the pending leaf is the root, which happens once per search, on its first simulation.
    pub(crate) fn leaf_is_root(&self) -> bool {
        self.path.len() == 1
    }

    /// Simulations run since the search started, not counting the visits of a reused subtree.
    pub(crate) fn n_sims_done(&self) -> usize {
        self.n_sims_done
    }

    /// Expands the pending leaf with the network's evaluation, backs its value up the tree and
    /// returns `state` to the root.
    pub(crate) fn apply(&mut self, state: &mut State, evaluation: Evaluation) {
        let leaf = *self.path.last().expect("no leaf is pending");
        let moves = std::mem::take(&mut self.leaf_moves);
        self.expand(leaf, &moves, evaluation.priors);
        self.backup(state, evaluation.value);
    }

    fn expand(&mut self, leaf: usize, moves: &[Move], priors: Vec<f32>) {
        debug_assert_eq!(priors.len(), moves.len());
        self.nodes[leaf].first_child = self.nodes.len() as u32;
        self.nodes[leaf].n_children = moves.len() as u8;
        self.nodes.extend(
            moves
                .iter()
                .zip(priors)
                .map(|(mv, prior)| Node::new(Some(*mv), prior)),
        );
    }

    /// The root's value for its side to move, averaged over the search: -1 a loss, 1 a win.
    pub(crate) fn root_value(&self) -> f32 {
        self.nodes[0].q_val()
    }

    /// The line the search expects: from the root, a proven win or else the most visited move at
    /// each step, as far as moves have visits.
    pub(crate) fn principal_variation(&self) -> Vec<Move> {
        let mut line = vec![];
        let mut node = 0;
        while let Some(best) = self.winning_child(node).or_else(|| {
            self.nodes[node]
                .children()
                .filter(|&i| self.nodes[i].n_visits > 0)
                .max_by_key(|&i| self.nodes[i].n_visits)
        }) {
            line.push(self.nodes[best].mv.unwrap());
            node = best;
        }
        line
    }

    pub(crate) fn result(&self) -> SearchResult {
        let root = &self.nodes[0];
        SearchResult {
            visits: root
                .children()
                .map(|i| (self.nodes[i].mv.unwrap(), self.nodes[i].n_visits as usize))
                .collect(),
            proven_win: self.winning_child(0).and_then(|i| self.nodes[i].mv),
        }
    }

    // A move of `idx` proven to win, if the search solves mates and found one
    fn winning_child(&self, idx: usize) -> Option<usize> {
        let mut children = self.nodes[idx].children();
        let won = children.find(|&i| self.nodes[i].terminal == Some(-1));
        won.filter(|_| self.config.options.solve_mates)
    }

    // Descends from the root by PUCT score, making each move on `state`, until it reaches a node
    // that's solved or has no children: unvisited, a finished game, or waiting for the network
    fn select(&mut self, state: &mut State) -> usize {
        let waited = (state.halfmove_clock as f32 / PATIENCE).min(1.0);
        let boredom = self.config.options.boredom * waited;
        let mut idx = 0;
        self.path.push(idx);

        while self.nodes[idx].n_children > 0 && (idx == 0 || self.nodes[idx].terminal.is_none()) {
            // Only the side searching gets bored: the root's, which moves at every other node
            let own_move = self.path.len() % 2 == 1;
            idx = self.best_child(idx, if own_move { boredom } else { 0.0 });
            state.make_move(self.nodes[idx].mv.unwrap());
            self.path.push(idx);
        }

        idx
    }

    // The child with the best PUCT score, after spreading up to `boredom` of the priors evenly
    // over all children, depending on how surely the side to move is winning
    fn best_child(&self, idx: usize, boredom: f32) -> usize {
        let parent = &self.nodes[idx];
        let value = parent.q_val();
        let sqrt_parent_visits = (parent.n_visits as f32).sqrt();
        let spread = boredom * (value / BORED_VALUE).clamp(0.0, 1.0);
        let even = spread / parent.n_children as f32;
        let prior = |node: &Node| (1.0 - spread) * node.prior + even;

        let untried = match self.config.options.fpu_reduction {
            None => 0.0,
            Some(0.0) => value,
            Some(reduction) => {
                let tried = parent.children().map(|i| &self.nodes[i]);
                let tried: f32 = tried.filter(|node| node.n_visits > 0).map(prior).sum();
                value - reduction * tried.sqrt()
            }
        };

        parent
            .children()
            .map(|i| {
                let node = &self.nodes[i];
                // Q is negated: a child's value belongs to the opponent of the side choosing it
                let q = if node.n_visits > 0 {
                    -node.q_val()
                } else {
                    untried
                };
                let u = self.config.c_puct
                    * prior(node)
                    * (sqrt_parent_visits / (1.0 + node.n_visits as f32));
                (i, q + u)
            })
            .max_by(|(_, sa), (_, sb)| sa.partial_cmp(sb).unwrap_or(Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap()
    }

    // Walks up the path from its last node, a finished or solved position, marking each parent
    // solved while it can be: won if the child is lost for its side to move, lost if every child
    // is won. Draws prove nothing, so a repetition can't make a position look won or lost.
    fn prove(&mut self) {
        if !self.config.options.solve_mates {
            return;
        }
        for k in (1..self.path.len()).rev() {
            let (parent, child) = (self.path[k - 1], self.path[k]);
            if self.nodes[parent].terminal.is_some() {
                return;
            }
            let children = &self.nodes[self.nodes[parent].children()];
            let value = match self.nodes[child].terminal {
                Some(-1) => 1,
                Some(1) if children.iter().all(|node| node.terminal == Some(1)) => -1,
                _ => return,
            };
            self.nodes[parent].terminal = Some(value);
        }
    }

    // Records `value` along the path and unmakes the path's moves
    fn backup(&mut self, state: &mut State, value: f32) {
        let path = std::mem::take(&mut self.path);
        self.record(&path, value);
        self.path = path;
        self.unwind(state);
    }

    // Records `value`, from the leaf's side to move, at each node of `path`, flipping its sign at
    // every level up
    fn record(&mut self, path: &[usize], mut value: f32) {
        for &idx in path.iter().rev() {
            self.nodes[idx].record_visit(value);
            value = -value;
        }
        self.n_sims_done += 1;
    }

    // Unmakes the path's moves, returning `state` to the root
    fn unwind(&mut self, state: &mut State) {
        for _ in 1..self.path.len() {
            state.unmake_move();
        }
        self.path.clear();
    }
}

enum Simulation {
    Leaf,
    Waiting,
    Done,
}

/// A position `gather_leaves` left waiting for the network, with its legal moves
pub(crate) struct Leaf {
    pub(crate) state: State,
    pub(crate) moves: ArrayVec<Move, 218>,
    // Nodes from the root to the leaf
    path: Vec<usize>,
}

/// Runs a single search, evaluating one position at a time.
pub(crate) struct Mcts<'a, B: Backend> {
    search: Search,
    model: &'a TransformerModel<B>,
    device: B::Device,
}

impl<'a, B: Backend> Mcts<'a, B> {
    pub(crate) fn new(
        model: &'a TransformerModel<B>,
        config: MctsConfig,
        device: &B::Device,
    ) -> Self {
        Self {
            search: Search::new(config),
            model,
            device: device.clone(),
        }
    }

    /// Builds a fresh tree from `state`, which is restored before returning.
    pub(crate) fn search(&mut self, state: &mut State) -> SearchResult {
        self.search.reset();

        while self.search.next_leaf(state) {
            let evaluation = self
                .model
                .evaluate(&[&*state], &[self.search.leaf_moves()], &self.device)
                .remove(0);
            self.search.apply(state, evaluation);
        }

        self.search.result()
    }
}

pub(crate) struct SearchResult {
    /// Root moves with their visit counts; empty if the root is a finished game
    pub(crate) visits: Vec<(Move, usize)>,
    /// A root move proven to win, if the search solves mates and found one
    pub(crate) proven_win: Option<Move>,
}

impl SearchResult {
    /// A proven win, or else the most visited move.
    pub(crate) fn best_move(&self) -> Option<Move> {
        self.proven_win.or_else(|| {
            self.visits
                .iter()
                .max_by_key(|(_, n_visits)| *n_visits)
                .map(|(mv, _)| *mv)
        })
    }

    /// Samples a move with probability proportional to N^(1 / temperature), unless one is proven
    /// to win.
    pub(crate) fn sample_move(&self, temperature: f32, rng: &mut impl Rng) -> Option<Move> {
        let max_visits = self.visits.iter().map(|(_, n_visits)| *n_visits).max()?;
        if temperature <= 0.0 || max_visits == 0 || self.proven_win.is_some() {
            return self.best_move();
        }

        // Scaling by the max keeps N^(1 / temperature) finite at low temperatures
        let weights = self
            .visits
            .iter()
            .map(|(_, n_visits)| (*n_visits as f32 / max_visits as f32).powf(1.0 / temperature));
        let dist = WeightedIndex::new(weights).ok()?;

        Some(self.visits[dist.sample(rng)].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chess::{state::START_FEN, types::Color},
        engine::model::tiny_model,
    };
    use rand::{rngs::StdRng, SeedableRng};

    fn search(state: &mut State, n_sims: usize) -> SearchResult {
        let model = tiny_model();
        let config = MctsConfig::new().with_n_sims(n_sims);
        Mcts::new(&model, config, &Default::default()).search(state)
    }

    fn best_move(fen: &str, n_sims: usize) -> Option<String> {
        search(&mut State::from_fen(fen), n_sims)
            .best_move()
            .map(|mv| mv.to_string())
    }

    // An untrained model has no idea which move mates, so these only pass if
    // terminal values are exact and backed up with the correct sign
    #[test]
    fn finds_mate_in_one_for_white() {
        assert_eq!(
            best_move("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 400),
            Some("a1a8".into())
        );
    }

    #[test]
    fn finds_mate_in_one_for_black() {
        assert_eq!(
            best_move("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", 400),
            Some("a8a1".into())
        );
    }

    // The search as AlphaZero's, without any of the options
    fn plain() -> SearchOptions {
        SearchOptions::new()
            .with_twofold_draws(false)
            .with_solve_mates(false)
            .with_fpu_reduction(None)
            .with_boredom(0.0)
    }

    fn searcher(options: SearchOptions, n_sims: usize) -> Search {
        Search::new(MctsConfig::new().with_n_sims(n_sims).with_options(options))
    }

    // Finishes the search with a network that gives every position the value `value` for white, and
    // the share `favour` of the priors to the first move, the rest spread evenly
    fn finish_with(search: &mut Search, state: &mut State, value: f32, favour: f32) {
        while search.next_leaf(state) {
            let n_moves = search.leaf_moves().len();
            let mut priors = vec![(1.0 - favour) / n_moves as f32; n_moves];
            priors[0] += favour;
            let value = match state.turn {
                Color::White => value,
                Color::Black => -value,
            };
            search.apply(state, Evaluation { priors, value });
        }
    }

    fn play(state: &mut State, moves: &[&str]) {
        for uci in moves {
            let moves = state.generate_moves();
            let mv = moves.iter().find(|mv| mv.to_string() == *uci).unwrap();
            state.make_move(*mv);
        }
    }

    // How many of the root's moves a search with `options` tries, on a position with the 50-move
    // counter at `clock` that the network gives the value `value` for white, to move
    fn moves_tried(options: SearchOptions, clock: usize, value: f32) -> usize {
        let mut state = State::from_fen(&format!("8/8/8/4k3/8/8/8/K2R3R w - - {clock} 80"));
        let mut search = searcher(options, 50);
        finish_with(&mut search, &mut state, value, 0.6);
        let visits = search.result().visits;
        visits.iter().filter(|(_, n_visits)| *n_visits > 0).count()
    }

    #[test]
    fn untried_moves_score_as_the_parent_not_as_draws() {
        let fpu = |reduction| moves_tried(plain().with_fpu_reduction(reduction), 0, 0.9);
        let as_draws = fpu(None);
        let as_parent = fpu(Some(0.0));
        assert!(as_draws <= 2, "{as_draws} moves tried");
        assert!(as_parent > 3 * as_draws, "{as_parent} moves tried");
        // The reduction lies in between: a large one is as bad as a draw
        assert!(fpu(Some(0.9)) < as_parent);
    }

    #[test]
    fn a_winning_side_gets_bored_without_progress() {
        let options = plain().with_fpu_reduction(Some(0.0));
        let bored = |clock, value| moves_tried(options.clone().with_boredom(0.5), clock, value);
        let never_bored = moves_tried(options.clone(), 40, 0.9);
        assert!(bored(40, 0.9) > never_bored, "{never_bored} moves tried");
        assert!(bored(10, 0.9) > never_bored);
        assert!(bored(40, 0.9) >= bored(10, 0.9));

        // Not right after a capture or pawn move, nor when it isn't winning
        assert_eq!(bored(0, 0.9), never_bored);
        for value in [0.0, -0.9] {
            let same = moves_tried(options.clone(), 40, value);
            assert_eq!(bored(40, value), same);
        }
    }

    #[test]
    fn a_second_occurrence_is_a_draw() {
        // Rh1 went to g1 and back while the king did the same: Rg1 would repeat
        let start = "8/8/8/3k4/8/8/8/K6R w - - 0 1";
        let value_of_rg1 = |options| {
            let mut state = State::from_fen(start);
            play(&mut state, &["h1g1", "d5e5", "g1h1", "e5d5"]);
            assert_eq!(state.repetitions(), 1);
            let mut search = searcher(options, 200);
            finish_with(&mut search, &mut state, 0.9, 0.0);
            // The root repeats a position itself, and is searched all the same
            assert!(!search.is_solved());
            let i = search.nodes[0]
                .children()
                .find(|&i| search.nodes[i].mv.unwrap().to_string() == "h1g1")
                .unwrap();
            assert!(search.nodes[i].n_visits > 0);
            (search.nodes[i].terminal, search.nodes[i].q_val())
        };

        let fpu = plain().with_fpu_reduction(Some(0.0));
        assert_eq!(value_of_rg1(fpu.clone()).0, None);
        assert_eq!(value_of_rg1(fpu.with_twofold_draws(true)), (Some(0), 0.0));
    }

    #[test]
    fn a_repetition_that_gets_played_is_searched_afresh() {
        let mut state = State::from_fen("8/8/8/3k4/8/8/8/K6R w - - 0 1");
        play(&mut state, &["h1g1", "d5e5", "g1h1", "e5d5"]);
        let mut search = searcher(SearchOptions::new(), 200);
        finish_with(&mut search, &mut state, 0.9, 0.0);
        let moves = search.result().visits;
        let &(repeat, visits) = moves
            .iter()
            .find(|(mv, _)| mv.to_string() == "h1g1")
            .unwrap();
        assert!(visits > 0);

        // The search took it for a draw, but the game goes on until the third occurrence
        state.make_move(repeat);
        assert_eq!(state.outcome(&state.generate_moves()), None);
        search.reuse_subtree(repeat);
        assert_eq!(search.root_visits(), 0);
        finish_with(&mut search, &mut state, 0.9, 0.0);
        assert!(search.result().best_move().is_some());
    }

    // Kf7 is the only mate in two: Kh7 is forced, then Rh1 mates
    const MATE_IN_TWO: &str = "7k/8/5K2/8/8/8/8/6R1 w - - 0 1";

    #[test]
    fn a_proven_mate_is_played() {
        let mut state = State::from_fen(MATE_IN_TWO);
        let mut search = searcher(SearchOptions::new(), 2_000);
        finish_with(&mut search, &mut state, 0.9, 0.0);
        assert!(search.is_solved());
        assert_eq!(search.root_value(), 1.0);
        let result = search.result();
        assert_eq!(
            result.proven_win.map(|mv| mv.to_string()).as_deref(),
            Some("f6f7")
        );
        assert_eq!(result.best_move(), result.proven_win);
        let line: Vec<String> = search
            .principal_variation()
            .iter()
            .map(|mv| mv.to_string())
            .collect();
        assert_eq!(line, ["f6f7", "h8h7", "g1h1"]);
        // Even where moves are sampled, and other moves have visits
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..100 {
            assert_eq!(result.sample_move(1.0, &mut rng), result.proven_win);
        }

        let mut unsolved = searcher(SearchOptions::new().with_solve_mates(false), 2_000);
        finish_with(&mut unsolved, &mut state, 0.9, 0.0);
        assert!(!unsolved.is_solved());
        assert_eq!(unsolved.result().proven_win, None);
    }

    #[test]
    fn a_reused_solved_root_still_gets_all_its_visits() {
        let n_sims = 2_000;
        let mut state = State::from_fen(MATE_IN_TWO);
        let mut search = searcher(SearchOptions::new(), n_sims);
        finish_with(&mut search, &mut state, 0.9, 0.0);
        // The mate gets played out from the same tree, each root solved
        while !state.generate_moves().is_empty() {
            assert!(search.is_solved());
            assert_eq!(search.root_visits(), n_sims);
            assert_eq!(total_visits(&search), n_sims - 1);
            let mv = search.result().best_move().unwrap();
            state.make_move(mv);
            search.reuse_subtree(mv);
            finish_with(&mut search, &mut state, 0.9, 0.0);
        }
        assert_eq!(
            state.outcome(&state.generate_moves()),
            Some(Outcome::Checkmate)
        );
    }

    #[test]
    fn a_draw_proves_nothing() {
        // Black's only move takes the queen, leaving bare kings, so Qg7 doesn't win
        let mut state = State::from_fen("7k/8/8/5K2/8/8/6Q1/8 w - - 0 1");
        play(&mut state, &["g2g7"]);
        let mut search = searcher(SearchOptions::new(), 100);
        finish_with(&mut search, &mut state, 0.9, 0.0);
        assert_eq!(search.result().visits.len(), 1);
        assert!(!search.is_solved());
        // Its value is a draw's but for the root's own evaluation
        assert!(search.root_value().abs() < 0.02);
    }

    #[test]
    fn a_batched_search_stops_once_solved() {
        let mut state = State::from_fen(MATE_IN_TWO);
        let mut search = searcher(SearchOptions::new(), 1_000_000);
        finish_in_batches(&mut search, &mut state, 16);
        assert!(search.is_solved());
        assert!(search.root_visits() < 10_000);
        assert_eq!(
            search.result().best_move().map(|mv| mv.to_string()),
            Some("f6f7".to_string())
        );
    }

    #[test]
    #[should_panic(expected = "boredom is a share")]
    fn boredom_must_be_a_share() {
        searcher(SearchOptions::new().with_boredom(1.5), 10);
    }

    #[test]
    fn finished_game_has_no_moves() {
        let mated = search(
            &mut State::from_fen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"),
            10,
        );
        assert!(mated.visits.is_empty());
        assert_eq!(mated.best_move(), None);

        let stalemate = search(&mut State::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 10);
        assert!(stalemate.visits.is_empty());
        assert_eq!(stalemate.best_move(), None);
    }

    #[test]
    fn search_restores_state() {
        let mut state = State::from_fen(START_FEN);
        let before = state.to_string();
        search(&mut state, 50);
        assert_eq!(state.to_string(), before);
        assert_eq!(state.perft(2), 400);
    }

    #[test]
    fn search_pauses_at_positions_needing_evaluation() {
        let n_sims = 30;
        let mut search = Search::new(MctsConfig::new().with_n_sims(n_sims));
        let mut state = State::from_fen(START_FEN);
        let root = state.to_string();
        let mut n_evaluations = 0;

        while search.next_leaf(&mut state) {
            // Only the first simulation stops at the root itself
            assert_eq!(state.to_string() == root, n_evaluations == 0);
            assert_eq!(search.leaf_is_root(), n_evaluations == 0);
            assert_eq!(search.leaf_moves(), state.generate_moves().as_slice());

            let n_moves = search.leaf_moves().len();
            let evaluation = Evaluation {
                priors: vec![1.0 / n_moves as f32; n_moves],
                value: 0.0,
            };
            search.apply(&mut state, evaluation);
            assert_eq!(state.to_string(), root);
            n_evaluations += 1;
        }

        // No game ends this close to the start, so every simulation needed the network
        assert_eq!(n_evaluations, n_sims);
        assert_eq!(state.to_string(), root);
        let total_visits: usize = search.result().visits.iter().map(|(_, n)| n).sum();
        assert_eq!(total_visits, n_sims - 1);
    }

    #[test]
    fn the_principal_variation_follows_the_most_visited_moves() {
        let mut state = State::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
        let mut search = Search::new(MctsConfig::new().with_n_sims(400));
        let model = tiny_model();
        while search.next_leaf(&mut state) {
            let evaluation = model
                .evaluate(&[&state], &[search.leaf_moves()], &Default::default())
                .remove(0);
            search.apply(&mut state, evaluation);
        }

        // The mate in one gets the most visits, and ends the line
        let line = search.principal_variation();
        assert_eq!(
            line.first().map(|mv| mv.to_string()),
            Some("a1a8".to_string())
        );
        assert_eq!(line.len(), 1);
        assert_eq!(Some(line[0]), search.result().best_move());
        // and the side to move is winning
        assert!(search.root_value() > 0.5);
    }

    #[test]
    fn visits_account_for_every_simulation() {
        let n_sims = 50;
        let result = search(&mut State::from_fen(START_FEN), n_sims);

        // The first simulation expands the root, every later one descends into a child
        let total_visits: usize = result.visits.iter().map(|(_, n)| n).sum();
        assert_eq!(result.visits.len(), 20);
        assert_eq!(total_visits, n_sims - 1);
    }

    // Runs the search's remaining simulations with the tiny model, returning how many evaluations
    // they needed
    fn finish(search: &mut Search, state: &mut State) -> usize {
        let model = tiny_model();
        let mut n_evaluations = 0;
        while search.next_leaf(state) {
            let evaluation = model
                .evaluate(&[&*state], &[search.leaf_moves()], &Default::default())
                .remove(0);
            search.apply(state, evaluation);
            n_evaluations += 1;
        }
        n_evaluations
    }

    fn total_visits(search: &Search) -> usize {
        search.result().visits.iter().map(|(_, n)| n).sum()
    }

    #[test]
    fn a_reused_subtree_keeps_its_visits() {
        let n_sims = 60;
        let mut search = Search::new(MctsConfig::new().with_n_sims(n_sims));
        let mut state = State::from_fen(START_FEN);
        finish(&mut search, &mut state);
        let result = search.result();
        let mv = result.best_move().unwrap();
        let kept = result.visits.iter().find(|(m, _)| *m == mv).unwrap().1;
        assert!(
            kept > 1,
            "the test needs a move whose own moves were visited"
        );

        state.make_move(mv);
        search.reuse_subtree(mv);
        // The new root holds the old search's visits to its moves: all but its own expansion
        let moves: Vec<Move> = search.result().visits.iter().map(|(m, _)| *m).collect();
        assert_eq!(moves, state.generate_moves().as_slice());
        assert_eq!(total_visits(&search), kept - 1);

        // No game ends this close to the start, so every missing visit needs the network
        assert_eq!(finish(&mut search, &mut state), n_sims - kept);
        assert_eq!(search.n_sims_done(), n_sims - kept);
        assert_eq!(total_visits(&search), n_sims - 1);
    }

    #[test]
    fn reusing_an_unvisited_move_starts_afresh() {
        let mut search = Search::new(MctsConfig::new().with_n_sims(5));
        let mut state = State::from_fen(START_FEN);
        finish(&mut search, &mut state);
        let (mv, _) = *search
            .result()
            .visits
            .iter()
            .find(|(_, n)| *n == 0)
            .unwrap();

        state.make_move(mv);
        search.reuse_subtree(mv);
        assert!(search.result().visits.is_empty());
        assert_eq!(finish(&mut search, &mut state), 5);
    }

    #[test]
    fn mixing_into_a_reused_roots_priors_steers_its_search() {
        let n_sims = 200;
        let mut search = Search::new(MctsConfig::new().with_n_sims(n_sims));
        let mut state = State::from_fen(START_FEN);
        finish(&mut search, &mut state);
        let mv = search.result().best_move().unwrap();
        state.make_move(mv);
        search.reuse_subtree(mv);
        let before = search.result().visits;

        // All the prior on the last move, which then gets most of the new visits
        search.mix_into_root_priors(|priors| {
            assert_eq!(priors.len(), before.len());
            assert!((priors.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            priors.fill(0.0);
            *priors.last_mut().unwrap() = 1.0;
        });
        finish(&mut search, &mut state);
        let gained: Vec<usize> = search
            .result()
            .visits
            .iter()
            .zip(&before)
            .map(|((_, after), (_, before))| after - before)
            .collect();
        let n_new: usize = gained.iter().sum();
        assert!(2 * gained.last().unwrap() > n_new, "{gained:?}");
    }

    // Runs the search's remaining simulations in batches of up to `max` with the tiny model,
    // returning how many batches they took
    fn finish_in_batches(search: &mut Search, state: &mut State, max: usize) -> usize {
        let model = tiny_model();
        let mut n_batches = 0;
        loop {
            let leaves = search.gather_leaves(state, max);
            if leaves.is_empty() {
                return n_batches;
            }
            let states: Vec<&State> = leaves.iter().map(|leaf| &leaf.state).collect();
            let moves: Vec<&[Move]> = leaves.iter().map(|leaf| &leaf.moves[..]).collect();
            let evaluations = model.evaluate(&states, &moves, &Default::default());
            search.apply_leaves(leaves, evaluations);
            n_batches += 1;
        }
    }

    #[test]
    fn batched_searches_account_for_every_simulation() {
        let n_sims = 300;
        let mut search = Search::new(MctsConfig::new().with_n_sims(n_sims));
        let mut state = State::from_fen(START_FEN);
        let before = state.to_string();
        let n_batches = finish_in_batches(&mut search, &mut state, 16);

        assert_eq!(state.to_string(), before);
        assert_eq!(search.root_visits(), n_sims);
        assert_eq!(search.n_sims_done(), n_sims);
        assert_eq!(total_visits(&search), n_sims - 1);
        // The first batch can only be the root, the second only its moves
        assert!(n_batches < n_sims / 4, "{n_batches} batches");
        // No virtual loss is left: every visit's value is in [-1, 1], so the root's average is too
        assert!(search.root_value().abs() <= 1.0);
    }

    #[test]
    fn a_batch_spreads_over_different_positions() {
        let mut search = Search::new(MctsConfig::new().with_n_sims(1_000));
        let mut state = State::from_fen(START_FEN);
        search.set_n_sims(200);
        finish(&mut search, &mut state);
        search.set_n_sims(1_000);

        // A batch ends early only on reaching a position already waiting, so its positions differ
        let leaves = search.gather_leaves(&mut state, 32);
        let n = leaves.len();
        assert!(n > 16, "{n} leaves");
        let mut positions: Vec<String> = leaves.iter().map(|leaf| leaf.state.to_fen()).collect();
        positions.sort();
        positions.dedup();
        assert_eq!(positions.len(), n);
        // The waiting leaves count as visits until they're applied
        assert_eq!(search.root_visits(), 200 + n);
        let model = tiny_model();
        let states: Vec<&State> = leaves.iter().map(|leaf| &leaf.state).collect();
        let moves: Vec<&[Move]> = leaves.iter().map(|leaf| &leaf.moves[..]).collect();
        let evaluations = model.evaluate(&states, &moves, &Default::default());
        search.apply_leaves(leaves, evaluations);
        assert_eq!(search.root_visits(), 200 + n);
        assert_eq!(total_visits(&search), 199 + n);
    }

    #[test]
    fn a_batched_search_finds_mate_in_one() {
        let mut search = Search::new(MctsConfig::new().with_n_sims(400));
        let mut state = State::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
        finish_in_batches(&mut search, &mut state, 16);
        assert_eq!(
            search.result().best_move().map(|mv| mv.to_string()),
            Some("a1a8".to_string())
        );
    }

    #[test]
    fn a_batched_search_continues_a_reused_subtree() {
        let n_sims = 200;
        let mut search = Search::new(MctsConfig::new().with_n_sims(n_sims));
        let mut state = State::from_fen(START_FEN);
        finish_in_batches(&mut search, &mut state, 8);
        let mv = search.result().best_move().unwrap();
        state.make_move(mv);
        search.reuse_subtree(mv);
        let kept = search.root_visits();
        assert!(kept > 1);

        finish_in_batches(&mut search, &mut state, 8);
        assert_eq!(search.root_visits(), n_sims);
        assert_eq!(search.n_sims_done(), n_sims - kept);
    }

    #[test]
    fn nodes_stay_small() {
        // Self-play keeps a tree for every game at once
        assert_eq!(std::mem::size_of::<Node>(), 24);
    }

    #[test]
    fn sample_move_respects_visits() {
        let result = search(&mut State::from_fen(START_FEN), 50);
        let mut rng = StdRng::seed_from_u64(0);

        assert_eq!(result.sample_move(0.0, &mut rng), result.best_move());

        for _ in 0..100 {
            let mv = result.sample_move(1.0, &mut rng).unwrap();
            let (_, n_visits) = result.visits.iter().find(|(m, _)| *m == mv).unwrap();
            assert!(*n_visits > 0, "sampled unvisited move {mv}");
        }
    }
}
