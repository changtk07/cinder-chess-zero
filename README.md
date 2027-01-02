# Cinder

Cinder is an AlphaZero-style chess engine in Rust: bitboard move generation, a transformer policy/value network built with [burn](https://burn.dev), and Monte Carlo tree search guided by the network.

It learns chess from its own games alone. The longest run so far has trained for 300 generations and is far stronger than where it started, but it's still a weak engine: it lost every game against Stockfish, even at one node a move ([training notes](docs/training.md)).

## Requirements

- **Rust.** It's built with 1.95; older versions are untested.
- **For training, an NVIDIA GPU** with the CUDA 13 toolkit. At the default settings a generation takes roughly 10 minutes on a high-end desktop GPU. Commands run on the CPU by default, which is enough for the tests and small experiments.
- **For some extras:** rclone to keep a run's copy elsewhere, and Stockfish and fastchess to measure strength.

## Usage

```sh
cargo run --release -- self-play --backend cuda-bf16   # play 512 games at once with untrained weights
cargo run --release -- train runs/first --backend cuda-bf16   # train, resumably
cargo run --release -- match runs/first 30 20 --backend cuda-bf16   # play generation 30 against 20
cargo run --release -- bench     # network throughput by batch size (up to 256), and search speed
cargo run --release -- uci runs/first 90 --backend cuda-bf16   # play generation 90 over UCI
cargo run --release -- perft 5   # count positions at depth 5 from the start, per root move
cargo test                       # move generation, game outcome, search and self-play tests
```

### Measuring speed

`self-play` measures how fast games play, with untrained weights. It takes `--parallel` (games at once, 512), `--sims` (simulations per move, 200), `--games` (total, 512) and `--seed`. Both `self-play` and `bench` take `--blocks` (8) and `--width` (256, a multiple of 64) to try other network sizes. Every few seconds `self-play` and `train` report simulations and network evaluations per second, the average batch size, and how the time splits between tree search, the network, applying its results, and writing samples.

### Training

`train` plays and trains generation after generation in a run directory, creating it on first use. In each generation:

1. The network plays `--games` games (2,048), searching a quarter of its moves in full at `--sims` simulations (200) and the rest at 50.
2. It predicts the results of those games, before training on them.
3. It trains for `--steps` steps (1,000) of 256 positions drawn from the last four generations' games, and becomes the next generation. The value learns a blend of each game's result and those predictions.

It keeps going until you stop it, or for `--generations` generations. Stop it at any point and run the same command again to continue. That costs at most the games in progress and the current generation's training.

**What a run directory holds**

- `config.json`: the run's [settings](#settings).
- `samples/`: each generation's games, with a sample per move searched in full: the position, every legal move's visit count (less `pruned_visits`), and the game's result for the side to move. Games stopped at the ply limit count as draws. The format is described in `src/engine/samples.rs`.
- `values/`: what each generation's network expected of its own samples' games before it trained on them, for the value's targets. A missing file is made again by an earlier network the run still has.
- `checkpoints/`: the latest two networks with their optimizer state, and the networks of generation 0 and every tenth generation (`keep_every`) without it.
- `history.csv`: a line per generation with its games' results and the training losses. The value loss there is on positions the network trains on again and again. `train` also prints each network's value loss on its own games before it trains on them, which is the one to compare with `result_entropy`, what predicting the same win, draw and loss shares for every position would score.

**Measuring progress**

`match` plays two of a run's kept networks against each other: `--games` games (128) at `--sims` simulations a move (50). With `--openings scripts/openings.epd` it plays each opening in the file from both sides instead; from the start position, trained networks repeat many of their games. Setting `eval_games` makes each new network also play the one it was trained from, with the result in `history.csv`; it's off by default, since early networks draw nearly all those games.

**Moving a run between machines**

The directory holds everything the run needs, so copying it is enough. A run can also keep a copy of itself on any rclone remote (`src/sync.rs`):

- Create it with `--sync gdrive:cinder-runs`, and it's kept in `gdrive:cinder-runs/<its directory's name>`. On a machine without the run, the same command fetches it.
- `train` pushes after each new checkpoint, without waiting for the upload, and when it stops: by Ctrl-C, a termination signal or after its last generation. Checkpoints the run no longer keeps are deleted outright, not moved to Google Drive's trash.
- When it starts, it first pulls the copy if that has got further, as when the run last trained on another machine. `--no-sync` skips syncing for one session.
- It needs rclone, with the remote set up once per machine by `rclone config`. Only one machine should train a run at a time.

### Settings

A run's settings are in its `config.json`. The options in brackets set them when the run is created. After that, edit the file between sessions; only the network's size can't change. Settings missing from an older run's file take these defaults.

| Setting | Default | What it does |
|---|---|---|
| `model.n_blocks` (`--blocks`) | 8 | Transformer blocks |
| `model.n_heads` (`--width`) | 4 | Attention heads of 64 each, so a width of 256 |
| `games_per_generation` (`--games`) | 2,048 | Games each network plays before it's trained on them |
| `n_sims` (`--sims`) | 200 | Visits a full search gives the position, counting those kept from the move before |
| `full_search_share` | 0.25 | The share of moves searched in full, which become training samples |
| `fast_sims` | 50 | Visits for the other moves, which only keep the game going |
| `pruned_visits` | 1 | Taken off each move's visit count in the samples, so moves a search looked at once and dropped don't become targets; 0 for none |
| `max_plies` | 512 | Games longer than this are stopped and count as draws |
| `steps_per_generation` (`--steps`) | 1,000 | Optimizer steps per generation |
| `batch_size` | 256 | Positions per step |
| `window_generations` | 4 | Training draws from the games of this many latest generations. 16 worked better from generation 340 of the long run; it's untested in a new one |
| `value_lambda` | 0.85 | The share of the game's result in the value's targets, going back a sample at a time; the rest is what the network expected at the next sample. 1 for the bare result |
| `mirror` | true | Mirrors positions left to right half the times they're drawn, once neither side can castle |
| `learning_rate` | 0.0003 | Reached after `warmup_steps` |
| `warmup_steps` | 500 | Steps over which the learning rate rises from zero |
| `weight_decay` | 0.0001 | AdamW's weight decay |
| `eval_games` | 0 | Games each new network plays against the one before; 0 for none |
| `eval_sims` | 50 | Simulations a move in those games |
| `keep_every` | 10 | Keep every this many generations' network for good |
| `seed` (`--seed`) | 0 | Fixes the initial weights and every game's random choices |
| `sync_to` (`--sync`) | none | Where to keep a copy of the run |

The settings under `search` change AlphaZero's search, mostly to finish won games ([training notes](docs/training.md)). They apply to self-play, matches and `uci` alike:

| Setting | Default | What it does | Off |
|---|---|---|---|
| `twofold_draws` | true | A position's second occurrence scores as a draw, not just its third | false |
| `solve_mates` | true | Proves forced mates, and always plays a proven win | false |
| `fpu_reduction` | 0 | Untried moves score as the position's own value instead of as draws, less this times the square root of the priors already tried | null |
| `boredom` | 0 | At 0.5, when a winning side makes no capture or pawn move, it spreads up to this share of its attention evenly over all its moves, growing over 20 plies | 0 |

The first three are on even for runs created before these settings existed, and so are `pruned_visits`, `value_lambda` and `mirror`. Boredom is off because it made no measurable difference to training; 0.5 is worth trying in play. To keep AlphaZero's search and targets in a run, add this to its `config.json`:

```json
"pruned_visits": 0,
"value_lambda": 1.0,
"mirror": false,
"search": {"twofold_draws": false, "solve_mates": false, "fpu_reduction": null, "boredom": 0.0}
```

`--parallel` (512 games at once) and `--backend` aren't settings of the run, so they can differ per machine. Training always runs in f32, whatever precision self-play uses.

### Playing over UCI

`uci` plays one of a run's kept networks over the UCI protocol that chess GUIs speak.

- **Limits:** each `go` searches to the node count or time it gives, with `wtime`/`btime` shared out over about 30 moves, or `--sims` simulations (800) if it gives neither. It stops early once it has proven the result, and plays a proven win or else the most visited move.
- **Tree reuse:** when the position is the last search's, or one or two moves on, as after its move and the reply, the search continues from that part of the tree. Node counts include the visits it already has.
- **Pondering:** `bestmove` names the reply the engine expects, and `go ponder` searches the position after it on the opponent's time until `ponderhit` or `stop`.
- **Scores** are the search's value as centipawns, by Leela's curve.
- **Speed:** positions are evaluated in batches of up to 64, which cost the GPU little more than one, for about 17 times the simulations a second. The first `isready` waits a few seconds while the GPU compiles kernels for that batch size.

To use it from a GUI on Windows, such as Cute Chess or Arena, add `scripts/cinder-uci.bat` as a UCI engine, after setting the repository's path and the network to play at its top.

### CPU and GPU

Add `--backend cuda` to run on an NVIDIA GPU, or `cuda-f16` / `cuda-bf16` for half precision, e.g. `cargo run --release -- bench 4096 --backend cuda-f16`. The first run on a GPU spends a minute or more compiling kernels.

The CUDA toolkit is needed for its runtime compiler, NVRTC. `.cargo/config.toml` pins cudarc to its CUDA 13.1 bindings, since cudarc 0.18 rejects newer 13.x toolkits. To check that the GPU computes the same results as the CPU:

```sh
cargo test --release -- --ignored
```

burn's wgpu backend isn't enabled, so the GPU path is CUDA.

## How it works

**Chess core** (`src/chess/`)

- Bitboards, with attack tables and Zobrist keys generated at compile time, and legal moves generated directly from pin and check masks.
- Games end by checkmate, stalemate, the 50-move rule, threefold repetition or insufficient material.
- An en passant square is recorded only if an enemy pawn attacks it, so positions that differ only by an unusable square count as the same.

**Network** (`src/engine/model.rs`)

- A transformer over 64 tokens, one per square. Each adds up embeddings of the piece, the square, and the castling rights, en passant file and halfmove clock.
- The board is always seen from the side to move, so the network learns each pattern once rather than once per color, and a position and its mirror image evaluate identically.
- 8 pre-norm blocks with 4 heads, width 256, RMSNorm and GELU, and a final RMSNorm before the heads.
- The policy head scores 73 move planes per square, 4,672 moves in all, in AlphaZero's encoding (`src/engine/encoding.rs`).
- The value head reads 32 features from every square through a 128-unit layer, and gives win, draw and loss probabilities for the side to move, as Leela's transformer networks do. The search uses the win probability minus the loss probability.

**Search** (`src/engine/mcts.rs`)

- PUCT selection, with move priors and position values from the network, and exact values for finished games.
- It plays a proven win if there is one, or else the most visited move, or a move sampled by visit count.
- Four [changes to AlphaZero's search](#settings) help it finish won games.
- A search pauses at each position the network must evaluate, so many share one batch: across games in self-play, and within one tree in `uci`. There, each waiting position counts as a loss for now (a virtual loss), so the next simulations spread to other moves.
- Self-play and `uci` keep the part of the tree below the moves played. Matches start each search afresh, since each side's network searches only its own moves.

**Self-play** (`src/engine/self_play.rs`)

- Many games run at once, and each step evaluates one position from every game in a single batch.
- A quarter of moves get a full search and the rest a fast one, as in KataGo's playout cap randomization. Only full searches become training samples, and only they get Dirichlet noise at the root (alpha 0.3, a quarter of each prior), so games explore moves the network rates low. The `self-play` command searches every move in full.
- Moves are sampled by visit count for the first 30 plies, then chosen greedily. Each game has its own random generator, so the same seed plays the same games, on the GPU as well.

**Training** (`src/engine/run.rs`, `src/engine/training.rs`)

- The policy learns each search's visit distribution, and the value each game's result blended with what the network expected later in the game (TD(λ)), both by cross-entropy, with AdamW and gradient clipping.
- The bare results would be learned by heart: all of a game's positions share one. Mirroring positions helps against that too.
- Games still going when a generation ends are finished by the next generation's network.
- Checkpoints are stored at full precision, so a run continues on any backend, and every file is written so that the process can be stopped at any point.

The [performance notes](docs/performance.md) explain what makes it fast.

## Roadmap

The measurements behind these are in the [performance notes](docs/performance.md) and the [training notes](docs/training.md).

### Next

- [ ] The long run, at generation 380 so far
- [ ] A faster network, which is now about 95% of self-play time
- [ ] Endgame tablebases (Syzygy) at play time: perfect play once five or six pieces are left. The five-piece tables take about 1 GB, the six-piece about 150 GB.

### Maybe

- Faster attention: its matrix multiplies, a thousand or more tiny products per call, still run far below the GPU's speed.
- A cache of evaluations, for about 1.1–1.25× the self-play speed at up to about 2 GB of memory.
- A moves-left head, as in Leela, to prefer shorter wins. On top of the search changes, one trained on generation 300 won no more endgames.
- An opening book from deep searches of the positions the first few moves reach, rebuilt for each new network. It would only help the first ten or so moves.

### Done

- [x] Batched evaluation on a GPU
- [x] Self-play that records training samples, with noise at the root
- [x] A faster network: 2D linear layers, a fused query/key/value projection, and 64 tokens instead of 65
- [x] A default network size chosen by self-play speed
- [x] Tree reuse between moves, which finishes self-play games about 1.6× as fast
- [x] Training runs that stop and continue at any point, on any machine, with a copy kept by rclone
- [x] Win, draw and loss probabilities instead of a single score
- [x] Trials of the learning rate and training steps, which kept the defaults
- [x] Playout cap randomization, now the default: a clearly stronger network for the same GPU time
- [x] Matches between a run's networks
- [x] UCI, with batched search, tree reuse, pondering, and a script for GUIs on Windows
- [x] Strength against Stockfish at fixed levels (`scripts/stockfish-match.sh`), since a run's matches against itself don't add up. Generation 300 lost every game, because it barely values material.
- [x] Search changes that finish won games: generation 300 won 93.4% of won endgames at 50 simulations a move, against 80.5% without them
- [x] Shared helpers for special moves and sliding attacks, and 24-byte search tree nodes
- [x] Trials of the search changes in training, which led to cleaner policy targets (`pruned_visits`)
- [x] A trial of deeper searches: 800 simulations for the recorded moves instead of 200 made a stronger network in as many generations, at nearly three times the GPU time
- [x] A value that judges positions instead of remembering results (`value_lambda`, `mirror`), the largest gain so far

## License

Apache 2.0. See [LICENSE](LICENSE).
