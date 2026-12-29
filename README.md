# Cinder

Cinder is an AlphaZero-style chess engine in Rust: bitboard move generation, a transformer policy/value network built with [burn](https://burn.dev), and Monte Carlo tree search guided by the network.

The network isn't trained yet. The engine plays complete, legal games, but with random weights its moves are close to random.

## Usage

```sh
cargo run --release -- self-play --backend cuda-bf16   # play 512 games at once with untrained weights
cargo run --release -- train runs/first --backend cuda-bf16   # train, resumably
cargo run --release -- bench     # network throughput by batch size (up to 256), and search speed
cargo run --release -- uci runs/first 90 --backend cuda-bf16   # play generation 90 over UCI
cargo run --release -- perft 5   # count positions at depth 5 from the start, per root move
cargo test                       # move generation, game outcome, search and self-play tests
```

`self-play` measures how fast games play, with untrained weights. It takes `--parallel` (games at once, 512), `--sims` (simulations per move, 200), `--games` (total, 512) and `--seed`. Both `self-play` and `bench` take `--blocks` (8) and `--width` (256, a multiple of 64) to try other network sizes. Every few seconds `self-play` and `train` report simulations and network evaluations per second, the average batch size, and how the time splits between tree search, the network, applying its results, and writing samples.

`train` plays and trains generation after generation in a run directory, creating it on first use. Each generation's network plays `--games` games (2,048), searching a quarter of its moves in full at `--sims` simulations (200) and the rest at 50, then trains for `--steps` steps (1,000) of 256 positions drawn from the last four generations' games, and becomes the next generation. Each game's samples go to the run's `samples/` directory: one per move searched in full, with the position, every legal move's visit count from its search, and the game's result for the side to move, where games stopped at the ply limit count as draws. The format is described in `src/engine/samples.rs`. Stop it at any point and run the same command again, on this machine or another, to continue: the directory holds everything the run needs, and costs at most the games in progress and the current generation's training. Copy or sync the whole directory to move a run between machines, or let the run do it: created with `--sync gdrive:cinder-runs`, any rclone path, it keeps a copy of itself in `gdrive:cinder-runs/<its directory's name>`. `train` then pushes the run there after each new checkpoint and when it stops, by Ctrl-C, a termination signal or after its last generation, without waiting for the uploads, and deleting the checkpoints it no longer keeps outright rather than to Google Drive's trash; and when it starts, first pulls the copy if it has got further, as when the run last trained on the other machine. On a machine without the run, the same `train` command with `--sync` fetches it. `--no-sync` skips syncing for one session. It needs rclone, with the remote set up once per machine by `rclone config`, and only one machine should train a run at a time (`src/sync.rs`). `--parallel` (512) and `--backend` can differ per machine; the rest of the settings are fixed when the run is created, in its `config.json`. Training always runs in f32, whatever precision self-play uses. `history.csv` gets a line per generation with its games' results and the training losses; the value loss is worth comparing with `result_entropy`, what predicting the same win, draw and loss shares for every position would score. A run keeps the networks of generation 0 and every tenth generation (`keep_every`), without their optimizer state, so `cinder match runs/first 30 20 --backend cuda-bf16` measures progress between them. Setting `eval_games` makes each new network also play the one it was trained from after training, with the result in `history.csv`; it's off by default, since early networks draw nearly all those games.

`uci` plays one of a run's kept networks, those of generation 0, every tenth generation and the latest two, over the UCI protocol that chess GUIs speak. Each `go` searches to the node count or time it gives, with `wtime`/`btime` shared out over about 30 moves, or `--sims` simulations (800) if it gives neither, stopping early once it has proven the result, and plays a proven win or else the most visited move. When the position is the last search's, or one or two moves on, as after its move and the reply, the search continues from that part of the tree, and node counts include the visits it already has. When the GUI ponders, `bestmove` names the reply the engine expects, and `go ponder` searches the position after it on the opponent's time until `ponderhit` or `stop`. Scores are the search's value as centipawns, by Leela's curve. The search evaluates positions in batches of up to 64, which cost the GPU little more than one, so it runs about 17 times the simulations a second of a search a position at a time; the first `isready` waits a few seconds while the GPU compiles kernels for that batch size. To use it from a GUI on Windows, such as Cute Chess or Arena, add `scripts/cinder-uci.bat` as a UCI engine, after setting the WSL distro, the repository's path and the network to play at its top.

Commands run on the CPU by default. Add `--backend cuda` to run on an NVIDIA GPU, or `cuda-f16` / `cuda-bf16` for half precision, e.g. `cargo run --release -- bench 4096 --backend cuda-f16`. The first run on a GPU spends a minute or more compiling kernels.

The CUDA backend needs the CUDA 13 toolkit, for its runtime compiler NVRTC. `.cargo/config.toml` pins cudarc to its CUDA 13.1 bindings, since cudarc 0.18 rejects newer 13.x toolkits. To check that the GPU computes the same results as the CPU:

```sh
cargo test --release -- --ignored
```

burn's wgpu backend isn't enabled, so the GPU path is CUDA.

## How it works

**Chess core** (`src/chess/`)

- Bitboards, with attack tables and Zobrist keys generated at compile time.
- Legal move generation from pin and check masks, without trying moves and undoing them.
- Make/unmake with incremental Zobrist hashing. A double push records an en passant square only if an enemy pawn attacks it, so positions that differ only by an unusable square count as the same.
- Game outcomes: checkmate, stalemate, the 50-move rule, threefold repetition and insufficient material.
- FEN parsing and perft.

**Network** (`src/engine/model.rs`)

- Input is 64 tokens, one per square: a piece embedding, a square embedding, and an embedding of the castling rights, en passant file and halfmove clock, added together. A separate 65th token for those would make attention about a third slower.
- The board is seen from the side to move: for black it's mirrored top to bottom with the colors swapped, and moves are mirrored to match. The network learns each pattern once rather than once per color. Chess is the same game mirrored, so the side to move isn't an input, and a position and its mirror image evaluate identically.
- 8 pre-norm transformer blocks: 4 heads, model width 256, RMSNorm, GELU. A final RMSNorm normalizes the residual stream before the heads.
- The blocks keep every position's tokens in one 2D matrix, which burn multiplies faster than the 3D form, and attention projects queries, keys and values with a single matrix multiply.
- Policy head: 73 move planes per square, 4,672 moves in total, using the AlphaZero encoding in `src/engine/encoding.rs`. Only the legal moves' logits are gathered on the device, so the softmax and the data read back cover just those moves.
- Value head: reduces each square to 32 features, then reads all 64 squares' features together through a 128-unit layer to win, draw and loss probabilities for the side to move, as Leela's transformer networks do. The search uses the win probability minus the loss probability, a score in [−1, 1].

**Search** (`src/engine/mcts.rs`)

- PUCT selection, with the network supplying move priors and position values at the leaves, and exact values for finished games.
- Each search returns root visit counts. The move is a proven win if there is one, or else the most visited, or sampled with a temperature.
- Four changes to AlphaZero's search, mostly to finish won games, apply to self-play, matches and `uci` alike ([training notes](docs/training.md)). They're on by default, each with its own setting under `search` in a run's `config.json`:
  - `twofold_draws`: a position that already occurred, in the game or in the line searched, scores as a draw, rather than only its third occurrence.
  - `solve_mates`: a position is marked won once a move mates or leads to a lost position, and lost once every move leads to a won one. A proven win is always played, and `uci` stops searching once the result is proven.
  - `fpu_reduction` (0): first-play urgency. Untried moves score as the parent's value, less this times the square root of the priors already tried, as in Leela, instead of as draws (`null`), which keep a winning side from looking past its favourite moves.
  - `boredom` (0.5): a side that's winning spreads up to this share of its moves' priors evenly over all of them, in proportion to the plies since the last capture or pawn move, up to 20. Without it, won games drift to the 50-move rule, with the network sure of the win and always liking the same moves. 0 turns it off.
- A run created before these settings existed takes the defaults, so it plays with all four the next time it's used. To keep AlphaZero's search, add `"search": {"twofold_draws": false, "solve_mates": false, "fpu_reduction": null, "boredom": 0.0}` to its `config.json`.
- A search pauses whenever it reaches a position the network must evaluate, so many searches can share one batch.
- A single search can also batch its own positions, as `uci` does: it gathers up to 64 leaves before calling the network, counting each waiting leaf as a visit lost by every side on its way down (a virtual loss), so the next simulations spread to other moves. Batches are kept to an eighth of the root's visits, so a small tree isn't spread over moves a search one at a time would skip.
- Self-play keeps the subtree of the move played as the next search's root, and tops it up to `--sims` visits rather than running `--sims` new simulations. Matches start each search afresh, since each side's network searches only its own moves. `uci` keeps the subtree of the position it's asked to search when that's up to two moves on from the last search's.

**Self-play** (`src/engine/self_play.rs`)

- Many games run at once. Each step, every game's search advances to its next position needing the network, and all of those positions are evaluated in one batch on the GPU.
- Moves are sampled by visit count for the first 30 plies, then chosen greedily. Each game has its own random generator, seeded from `--seed` (which also fixes `self-play`'s untrained weights) or a run's seed, so the same seed plays the same games, on the GPU as well.
- Dirichlet noise (alpha 0.3, a quarter of each prior) is mixed into every search's root priors, so games explore moves the network rates low. A reused root gets fresh noise in its existing priors.
- Every move played becomes a training sample, written out when its game ends, unless searches are capped: training runs give each move a full search only by chance, a quarter of the time (`full_search_share` in a run's `config.json`), and a fast one of `fast_sims` (50) visits otherwise, as KataGo's playout cap randomization does. Then only the full searches become samples, and only they get root noise. `self-play` searches every move in full.

**Training** (`src/engine/run.rs`, `src/engine/training.rs`)

- Each generation's network plays its games, then trains on positions drawn at random from the latest generations' games. The policy learns each search's visit distribution, by cross-entropy, and the value each game's result as a win, draw or loss, also by cross-entropy, with AdamW and gradient clipping.
- Self-play keeps every slot busy across generations: games still going when a generation has finished its share wait while the network trains, and the next generation's network finishes them. Without that, the batch would shrink as the last games finish, and burn recompiles its kernels for every new batch size.
- Checkpoints store the weights and optimizer state at full precision, so a run continues on any backend. Every file is written so that the process can be stopped at any point.

## Roadmap

- [x] Batched leaf evaluation on a GPU backend
- [x] Self-play data: Dirichlet noise at the root, and recording (position, visit distribution, result) samples
- [x] Network changes before any weights are trained: inputs encoded apart from the network in `src/engine/encoding.rs`, the board seen from the side to move, a final RMSNorm before the heads, and attention dropout off
- [ ] Faster network, now about 95% of self-play time:
  - [x] 2D linear layers and a fused query/key/value projection.
  - [x] 64 tokens instead of 65.
  - [x] A default network size, chosen from self-play speed across sizes: 8 blocks of width 256, with 512 games at once.
  - Maybe: attention's matrix multiplies, a thousand or more tiny products per call, still run far below the GPU's speed.
- [x] Reuse the search tree between moves:
  - [x] Measure how many of each search's visits the chosen move's subtree holds: 36% with a network trained for ten generations, so reuse saves about that share of evaluations.
  - [x] Self-play reuses the subtree, with fresh noise mixed into the reused root's priors, and `--sims` counts the root's total visits, so samples keep recording the same number of visits.
  - [x] Self-play finishes games about 1.6× as fast with reuse.
  - Maybe: cache evaluations by position and halfmove clock. 11–16% of evaluations repeat a position from the same game, 15–22% one from any game, so self-play would run about 1.1–1.25× as fast, at up to about 2 GB of memory unless the cache is bounded.
- [ ] Training:
  - [x] A training loop alternating self-play and training, with runs that stop at any point and continue on either machine.
  - [x] A throwaway run: the network learns, and generation 10 beat generation 0 by 35 wins to 9, with 84 draws.
  - [x] Win, draw and loss probabilities from the value head instead of a single score, so a surely drawn position and an unclear one look different.
  - [x] Learning rate and training steps: three trial runs found neither 3× the steps nor a 3× higher learning rate better than the defaults of 3e-4 and 1,000 steps.
  - [x] Matches between a run's networks with `cinder match`, against references kept every ten generations, or each generation against the one before.
  - [x] Playout cap randomization (`full_search_share` and `fast_sims` in a run's `config.json`): for the same GPU time, searching a quarter of moves in full and the rest at 50 visits, with 4× the games per generation, made a clearly stronger network than searching every move in full.
  - [x] Make playout cap randomization the run default: a quarter of moves in full and 2,048 games per generation.
  - [x] Runs that keep a copy of themselves in a remote folder with rclone (`--sync`), pulling it when another machine got further and pushing after each checkpoint and when stopped.
  - [ ] A long run.
- [x] Score unvisited moves with first-play urgency (the parent's value minus a reduction, as Leela does) instead of as draws. Scored as draws, they look worse than every move tried so far whenever the side to move is winning, so a winning search barely looks past the network's favourites. Tried on the branch `blind-exp` with generation 300 and no retraining, it won 78 of 100 won endgames against 75 without it, and blundered on 17.2% of positions against 18.5%, both within noise ([training notes](docs/training.md)). Without a reduction, and with the changes below, it's now the default.
- [x] Recognise forced mates in the search: mark a move as won once every reply to it loses to mate, and play it. Generation 130, given a queen, a rook and four pawns against two pawns and 400 simulations a move, against Stockfish's defence, had a mate in two or three on the board for 15 moves running without playing one, and gave a queen away twice: with its value near +1 whatever it played, the search had no reason to prefer the mate. It mated a lone king with a queen or a rook in about twice the moves needed. A mate solver on `blind-exp`, tried the same way, won 74 of the 100 endgames against 75 and blundered as often as before. Together with first-play urgency it shortened the median win from 69 plies to 53, but won only 77.
- [x] Finish won games: score a position's second occurrence as a draw, and let a winning side that makes no progress get bored of its favourite moves. With first-play urgency and the mate solver, generation 300 won 93.4% of won endgames at 50 simulations a move against 80.5% without the four, and scored 75% against itself without them in whole games ([training notes](docs/training.md)).
- [ ] A trial of those four changes in self-play: ten generations from checkpoint 300 with them against ten without, to see whether the network learns more from games it finishes. `scripts/search-trial.sh` copies the checkpoint twice, trains both copies side by side, and plays the two final networks against each other.
- Maybe: prefer shorter wins with a moves-left head, as Leela does: a third output predicting how many moves the game has left, which the search uses to favour quicker wins and slower losses. Unlike recognising forced mates, it also covers wins too long for the search to see, but it changes the network and its training targets. Generation 220, against a 1300-rated bot, still pushed pawns and walked its king about in won endgames with rooks or a queen on the board. On top of the changes above, a head trained on generation 300 won no more endgames than without it, and boredom did better at 50 simulations a move.
- Maybe: more simulations per move in self-play, for better-played games at a proportionally higher cost per generation. The evidence so far is against it: generation 300 blundered about as often at 800 nodes a move as at 50, since a deeper search still trusts the same values, and in the playout cap trial, which only covered the first 14 generations, fewer full searches and more games made the stronger network for the same GPU time.
- [ ] Endgame tablebases (Syzygy) at play time: perfect play once five or six pieces are left, so wins like king and rook against king are played out exactly instead of by a search that sees every move as winning. The five-piece tables take about 1 GB, the six-piece about 150 GB.
- Maybe: an opening book from deep searches of the positions the first few moves reach, rebuilt for each new network. It would only help the first ten or so moves.
- [x] UCI interface (`cinder uci`, and `scripts/cinder-uci.bat` for GUIs on Windows), with promotions printed as `a7a8q` and the positions it's given validated.
  - [x] Batched search with virtual losses: about 17× the simulations a second. With tree reuse too, it scored 28.5 of 30 against the old search at equal time but 18 of 62 at equal nodes: a batched simulation is worth less, but many more fit in the time.
  - [x] Tree reuse between moves, when the position is up to two moves on from the last search's.
  - [x] Pondering.
- [x] Measure strength against engines of known strength over UCI: `scripts/stockfish-match.sh` plays a generation against Stockfish at a fixed node count or rating, from the balanced openings in `scripts/openings.epd`. A fixed outside opponent would measure progress better than a run's networks against each other, whose results don't add up: in `runs/long`, the ten-generation matches from 220 to 290 chain to about +220 Elo, but 290 scored +83 against 220 directly, and as much against 270. Stockfish at fixed levels puts every generation on one scale. Generation 300 lost every game against Stockfish at 1 to 3,000 nodes a move: it barely values material, because its own games rarely convert it ([training notes](docs/training.md)).
- [x] Cleanups: one helper each for promotions, castling, piece moves and sliding attacks, with perft 5 as fast as before; 24-byte search tree nodes; and en passant squares only where a pawn can capture.

## License

Apache 2.0. See [LICENSE](LICENSE).
