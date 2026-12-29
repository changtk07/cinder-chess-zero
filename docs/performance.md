# Performance notes

How self-play runs fast on an RTX 4090 desktop and an RTX 5080 laptop under WSL2, with measurements to compare future changes against and the pitfalls hit along the way. Each measurement says when and where it was taken.

Self-play evaluates about 43,000 positions a second on the 4090 with the default network of 8 blocks of width 256: 512 games at once, their positions evaluated in batches on the GPU in bf16, the tree work on one CPU thread, and each search reusing the subtree of the move played before it. At the 200 simulations per move `train` uses, that's about 5,000 games an hour. Before this work it ran about 30 simulations a second on the CPU. The network is still about 95% of every step, so further speed has to come from the network or from fewer evaluations per move.

## Environment

- A desktop with an RTX 4090 and a laptop with an RTX 5080 Laptop GPU, both running Linux under WSL2. The laptop runs the network at roughly half the 4090's speed, so compare measurements within one machine only.
- The wgpu backend finds no Vulkan adapter under WSL2, so the GPU path is CUDA.
- burn's CUDA backend compiles kernels at runtime with NVRTC, which comes with the CUDA toolkit. Here that's CUDA 13.4, with `CUDA_PATH` set to where it's installed.
- cudarc 0.18, which burn 0.20 pins, rejects toolkits newer than CUDA 13.1. `.cargo/config.toml` sets `CUDARC_CUDA_VERSION=13010` so it builds against its 13.1 bindings, which work with 13.4.
- Every command takes `--backend cpu|cuda|cuda-f16|cuda-bf16`. The default is `cpu`.

## What makes it fast

- **Batches across games.** The GPU costs at least about 7.7 ms per call, the same for 1 position as for 16, because of kernel launches, synchronization and WSL. A single search sends one position per call, so `self-play` keeps 256 games going and evaluates one position from each in a single call.
- **Batches that stay full.** Games still going when a generation has finished its share wait while the network trains, and the next generation's network finishes them. Otherwise the batch would shrink as the last games finish, and burn recompiles its kernels for every new batch size.
- **Batches within one search.** `uci` gathers up to 64 positions from its own tree. Batches are kept to an eighth of the root's visits, so a small tree isn't spread over moves a search one at a time would skip.
- **Pausable search.** `Search::next_leaf` runs simulations until one reaches a position the network must evaluate, and leaves the state there. `Search::apply` takes the network's output, backs the value up and returns the state to the root. Finished games are scored without the network.
- **Legal moves only.** Each position's legal-move indices are uploaded, padded to the batch's largest move count. The policy head picks out just those logits on the GPU, and priors and values come back in one small transfer, instead of all 4,672 moves per position.
- **64 tokens.** Castling rights, en passant file and the halfmove clock are added into every square's token rather than given a token of their own, since attention over 64 tokens runs far faster than over 65.
- **One upload per input.** A batch's inputs are built in single host buffers. Per-position tensors stall burn's fusion optimizer (see the pitfalls below).
- **2D matrix multiplies.** The blocks keep every position's tokens stacked in one `[batch × 64, 384]` matrix, because burn runs `Linear` on 3D inputs well below the speed of the 2D form. Attention reshapes into heads only around its own two matrix multiplies, and projects queries, keys and values in a single one.

## Measurements

Unless they say otherwise, the measurements below use 8 blocks of width 384, the default until 2026-10-31, at about 1.3 GFLOPs per position. The default is now 8 × 256, chosen from the network size measurements below.

### Before

- The network was effectively 100% of search time. Move generation and tree work didn't register.
- On the CPU (NdArray), one position took 35–40 ms, and throughput topped out at about 50 positions/s at any batch size. One thread was as fast as 24.
- Single-game search: about 30 simulations/s on the CPU and 115–136 on the GPU.

### Network throughput

Measured on 2026-10-25 on the 4090, with the network then of 8 blocks of width 384, 65 tokens and 3D linear layers, so only the comparison between precisions still holds. Positions/s on an idle GPU, covering input encoding, the forward pass and readback, from `cinder bench 4096 --backend <backend>`:

| batch | CPU | f32 | f16 | bf16 |
|---|---|---|---|---|
| 1 | 24 | 119 | 107 | 125 |
| 16 | 49 | 2,031 | 1,879 | 2,066 |
| 64 | 51 | 6,740 | 7,370 | 7,912 |
| 256 | 52 | 8,118 | 14,057 | 15,566 |
| 1,024 | – | 8,077 | 13,276 | **16,224** |
| 4,096 | – | 9,114 | 13,429 | 13,782 |

Largest difference from the CPU, for the same weights, in policy or value (the GPU tests in `model.rs`, whose tolerances are about 10× these): f32 6e-5, f16 5e-4, bf16 3e-3.

### Self-play

Measured on 2026-10-25 on the 4090, with the same network, as the basis for keeping the tree work on one thread. `cinder self-play --sims 800 --backend cuda-bf16`. Steady-state simulations/s, averaged over 5-second reports after kernel compilation:

| parallel games | tree work on 24 threads (rayon) | tree work on 1 thread |
|---|---|---|
| 256 | 11,944 | **15,501** |
| 512 | 14,581 | 15,118 |
| 1,024 | 14,533 | 15,344 |

On one thread, the network takes about 98% of each step and the tree work about 2%.

With a fixed `--games`, batches shrink as the last games finish, and those games run at near single-position speed. Continuous generation avoids this.

### 2D layers and fused attention

Measured on the laptop with `--backend cuda-bf16`, at batch 256 unless noted.

A chain of 32 `Linear(384, 384)` layers ran at 20 TFLOPS on `[batch, 65, 384]` inputs and 29 TFLOPS on the same data as a `[batch × 65, 384]` matrix (31 against 21 at batch 1,024). In f32 the gap was wider: 17 against 9.5 TFLOPS.

Timing the network's parts before the change, attention took 22 of its 35 ms, the feed-forward layers 12.5, and input encoding, embedding, heads and readback about 1.2 together. Attention's four projections do the same work as the feed-forward layers, so about 10 ms went to the attention core: the score matrix multiplies, softmax and the reshapes between tokens and heads. Its matrix multiplies are 1,536 tiny `[65 × 64] × [64 × 65]` products per call, which run far below the GPU's speed.

Eight attention sublayers, chained:

| attention | ms |
|---|---|
| burn's `MultiHeadAttention`, 3D | 23.1 |
| written out, 2D projections | 16.7 |
| written out, one fused query/key/value projection | **15.3** |
| the same without the core (projections only) | 6.2 |

The whole network, two runs each, alternating builds:

| | positions/s, `bench` batch 256 | self-play simulations/s |
|---|---|---|
| before | 7,410 and 5,872 | 6,850 and 6,800 |
| after | 9,699 and 10,223 | 11,840 and 11,730 |

Self-play figures average the 5-second reports after the first minute. Self-play gained more than `bench` did, about 1.7×; the laptop's runs vary more than the 4090's did.

### 64 tokens instead of 65

The network used to give castling rights, en passant file and halfmove clock a token of their own, a 65th next to the squares. Adding them into every square's token instead keeps the network the same size, but attention's tiny matrix multiplies run much faster at 64 than at 65, likely because 65 spills into an extra, almost empty tile of the GPU's matrix kernels.

On the laptop, a prototype measured with `bench` at batch 256 went from 10,200 to 13,400 positions/s at 8 blocks of width 384, from 16,700 to 24,500 at 8 × 256, and from 21,300 to 32,000 at 6 × 256. Self-play at 8 × 384 with 256 games went from 11,071 to 13,889 simulations/s.

### Network size

Self-play simulations/s on the laptop with 64 tokens, `--backend cuda-bf16`, from `--blocks` and `--width`, averaging the 5-second reports from 40 s on:

| blocks × width | 256 games | 512 games |
|---|---|---|
| 6 × 256 | 26,965 | 29,061 |
| 8 × 256 | 24,316 | **27,596** |
| 10 × 256 | 20,425 | 20,864 |
| 12 × 256 | 16,516 | 17,855 |
| 6 × 384 | 16,529 | 19,209 |
| 8 × 384 | 13,889 | 12,974 |
| 10 × 384 | 10,173 | 10,188 |

`scripts/bench-sizes.sh` repeats this measurement on any machine, averaging all reports after the first two instead.

From 8 blocks up, time grows about in proportion to the number of blocks. Below that, the work outside the blocks stops shrinking: 6 blocks gained only 5–10% over 8, with the network still about 93% of each step. 512 games helped the smaller networks and made no difference to the larger ones. Runs differ by up to about 10% on the laptop, so treat smaller gaps as noise.

The same measurement on the 4090 desktop on 2026-10-31, with `scripts/bench-sizes.sh` averaging 24 reports (two minutes) per run:

| blocks × width | 256 games | 512 games | 1,024 games |
|---|---|---|---|
| 6 × 256 | 36,530 | **57,980** | 56,506 |
| 8 × 256 | 30,614 | 42,746 | 44,136 |
| 10 × 256 | 25,088 | 33,924 | 40,951 |
| 12 × 256 | 22,478 | 37,289 | 34,982 |
| 8 × 384 | 29,130 | 31,676 | 31,322 |

Two more runs of each 512-game figure for 6, 8 and 10 blocks, alternating sizes, gave 59,598 and 50,948 for 6 blocks, 45,083 and 40,829 for 8, and 34,178 and 33,670 for 10. The sweep's own 10-block run at 512 games measured 43,101, a fluke; the table shows the other two runs' average. Runs differ by up to about 15% on the desktop.

Unlike the laptop, the desktop gains from 256 to 512 games at every size, 1.35–1.7× at width 256, and 1,024 adds little more. The exception, 10 blocks at 40,951, was measured only once. Fewer blocks also pay off further down: 6 blocks run about 30% faster than 8, against 5–10% on the laptop. During the sweep the GPU drew about 320 W of its 450 W limit, at about 80% utilization, and held its clocks, so it wasn't throttled. The desktop runs 8 × 256 at 512 games about 1.55× as fast as the laptop, and 6 × 256 about 1.9×.

### Tree reuse

How much of each search a reused tree would carry over: the visits under the move played, as a share of the search's visits. Measured on 2026-11-01 with the trained network of a learning rate trial (`docs/training.md`, run a at generation 10), over about 450 games of `train`'s self-play at 200 simulations per move, with root noise and moves sampled for the first 30 plies:

| plies | share of visits under the move played | visits |
|---|---|---|
| sampled, the first 30 | 23.5% | 5.4 million |
| greedy, after that | 39.7% | 19.4 million |
| all | **36.2%** | 24.8 million |

If a search topped the reused root up to its simulation count rather than adding a full count of new simulations, it would need about 36% fewer evaluations, about 1.57× the games per hour. Sampled plies reuse less, since they sometimes play a move the search rated lower. A stronger network concentrates its searches more, so the share likely grows with training.

Self-play now reuses the subtree this way. Both runs below start all 512 games at once, so games finish in a wave, and the fair comparison is how long each took to finish the same number:

| games finished | without reuse | with reuse | speed-up |
|---|---|---|---|
| 50 | 170 s | 110 s | 1.55× |
| 100 | 240 s | 146 s | 1.64× |
| 200 | 366 s | 216 s | 1.69× |
| 300 | 486 s | 266 s | 1.83× |
| 454 | 596 s | 336 s | 1.77× |

About 1.57× of that is the evaluations reuse saves. The rest is the run with reuse evaluating faster, about 47,100 positions a second against 41,800, which is within the desktop's run-to-run variation. Copying the subtrees raised the tree work from 3.1% to 4.3% of each step. Measure such comparisons on an idle GPU: a first run with reuse shared the GPU with a game and evaluated about 15× slower.

### Evaluation cache

How often self-play asks the network about a position it has already evaluated, which a cache of evaluations would answer instead. The network sees the board, the side to move, castling rights, the en passant file and the halfmove clock, so that's what has to match. Measured on 2026-11-01 with tree reuse, the same trained network and settings as above, over one generation of 512 games and 16.7 million evaluations:

| repeats | over the generation | in its last 75 seconds |
|---|---|---|
| a position evaluated earlier in the same game | 11.1% | 16.2% |
| a position evaluated earlier in any game | 15.4% | 21.9% |

Repeats grow as games go on, from transpositions in long endgames, and openings repeat across games. A cache would save about 11–16% of evaluations kept per game, or 15–22% shared between games, so self-play would run about 1.1–1.25× as fast. Each entry holds a prior for every legal move as well as the value, about 150 bytes, so a cache per game for 512 games would grow to about 2 GB late in the games, and a shared one larger still; a size limit would lower these rates.

### UCI search

Measured on 2026-11-15 on the 4090 with nothing else on the GPU, with generation 230 of `runs/long`. A script drove `cinder uci runs/long 230 --backend cuda-bf16` through searches of 800 nodes. The search used to evaluate one position per call. It now gathers batches with virtual losses (`Search::gather_leaves`), up to an eighth of the root's visits and at most 64, and pads each to 64:

| | one position per call | batches |
|---|---|---|
| warm-up, to the first `readyok` | 5.3 s | 6.9 s |
| first 800-node search from the start position | 5.6 s | 1.0 s |
| the same search again | 5.4 s, 148 simulations/s | 0.31 s, 2,600 simulations/s |

Both play d2d4, scored +11 cp. An 800-node search makes 52 network calls. The first search after startup still compiles some kernels, for about 0.7 s.

The network's cost per call barely depends on the batch. From `cinder bench 64`, with the same 8 × 256 network, it's 6.4 ms at 1 position, 6.9 at 4, 6.8 at 16 and 7.6 at 64. Compiling kernels for each new batch size takes far longer, about 5.5 s. Padding each batch to the next power of two, seven sizes, made the warm-up 40 s, and padding to powers of four, 26.6 s. Padding every batch to 64 took 7.6 s, and searches were as fast with every padding, so every batch is padded to 64.

The tree carries over between moves. In the same test, the four 800-node searches after the replies the engine expected kept 98–465 of their visits, 38% on average, and took 0.04–0.12 s. Pondering on the expected reply for 3 s, a search reached its 800 nodes and answered at once on `ponderhit`.

Several engines can share the GPU. With 4 copies of the old engine searching at once, each ran 98 simulations a second, 2.6 times the total of one alone, and 8 at once ran no faster in total. So matches at fixed nodes can play a few games at once, while matches on the clock need the GPU to themselves.

**Strength.** Matches of the new search, with batching and tree reuse, against the old one, with the same network, from balanced 8-ply openings picked with Stockfish, each played with both colours, using fastchess, which adjudicated games once both engines' scores agreed for a few moves:

- At 10+0.1 on the clock, about a third of a second a move, one game at a time: 28 wins, 1 draw and 1 loss for the new search.
- At 400 nodes a move, the new search counting the visits it carried over, four games at a time: 7 wins, 22 draws and 33 losses for the new search, 29%, about −155 ± 67 Elo. The match was stopped after 62 of its 120 games to give the GPU back to training.

So a batched simulation is worth less than one made a position at a time, since each batch picks its leaves without the values of the others, but at equal time the new search makes far more of them. The match at equal nodes doesn't separate the cost of batching from that of counting carried-over visits.

## CPU parallelism

Tree work on one thread takes about 0.36 ms per 256-game step, against about 17 ms for the network. With rayon over 24 threads it took about 3.6 ms, and the network call itself rose from about 17.4 to 18.9 ms. Dispatching thousands of microsecond tasks costs more than it saves, and idle workers likely compete with the thread driving the GPU. Rayon was slower at every size tried, so the tree work is sequential.

Extra cores become worth it only once the network is roughly 10× faster and the tree work's share grows. At that point, overlapping CPU and GPU work, with two groups of games taking turns, is the first thing to try.

## Throughput math

With tree reuse and a network trained for ten generations, the 4090 played a generation's 512 games of 200 simulations per move in about six minutes, about 5,000 games an hour; the laptop plays about two thirds as many. AlphaZero-style training wants tens of thousands of games at the least, so the remaining levers are:

- Playout cap randomization, as KataGo does it: most moves get a fast search, and only a share get a full one, which becomes a training sample. It's an option in a run's `config.json`; see [training.md](training.md) for whether it pays.
- An evaluation cache, for about 1.1–1.25× (above).
- Faster attention: its many tiny matrix multiplies still run far below the GPU's speed (above).

## Decisions

- **bf16 for self-play.** It's about as fast as f16, can't overflow (f16's maximum is 65,504, which trained activations could exceed), and holds up better at large batches. Its accuracy is within 3e-3 of the CPU. f16 is a one-flag switch if accuracy turns out to matter.
- **8 blocks of width 256 by default,** on both machines, since a training run moves between them. 6 blocks would play about 30% faster on the desktop but only 5–10% on the laptop, with a shallower network; 8 × 384 plays 1.35× slower on the desktop and 2× on the laptop. 8 × 256 also learned in the throwaway training run ([training.md](training.md)). A bigger network may pay off once this one stops improving.
- **512 parallel games by default,** on both machines. On the desktop 512 games beat 256 by 1.35–1.7× at width 256, and on the laptop they did as well as or better than 256; 1,024 added little on either. (With 8 × 384 before the 2D layers and 64 tokens, 256 had been as fast as 512 and 1,024.)
- **Tree work on one thread,** per the measurements above.
- **The CPU stays the default backend,** so tests and other machines stay portable. Pass `--backend cuda-bf16` for self-play.
- **Attention is written out** rather than calling `burn::tensor::module::attention`. In burn 0.20 that op falls back to the same naive steps under the fusion backend, so it gains nothing, and without fusion the CUDA backend runs a flash-attention kernel with a causal mask hard-coded, which would silently stop squares from attending to later squares.

## Benchmarking pitfalls

1. **Other GPU load skews everything.** A game running on Windows kept the GPU at about 99% and made identical runs differ by up to 11×. WSL can't see Windows processes, so check `nvidia-smi` power first (about 30–70 W when idle), and use Task Manager or `nvidia-smi` in PowerShell to find the culprit.
2. **The first calls for each new tensor shape compile and autotune kernels.** Autotune results persist in `target/autotune`, but compiled kernels don't survive the process, so each run recompiles. `bench` keeps warming up until calls stop getting faster; skip the first self-play reports. A machine's first run of a new network size or batch size also autotunes, which stalled self-play on the desktop for up to about two minutes before its first fast report, so wait for reports to speed up rather than skipping a fixed number.
3. **Uploading many tiny tensors and stacking them stalls burn's fusion optimizer** on one CPU core, and the cost grows faster than linearly with the number of operations. Build each batch in one host buffer and upload it once.
4. **A scratch copy of the repo that shares `CARGO_TARGET_DIR` reuses the repo's binaries,** because cargo doesn't hash the absolute path. Rename the package in the copy's `Cargo.toml`.
5. **Stack sampling needs `sudo eu-stack -p <pid>`,** since ptrace is restricted for normal users.
6. **zsh doesn't split unquoted variables into words,** so `set -- $cfg` and similar loops in benchmark scripts pass one argument where bash would pass several.
7. **Laptop power modes cap the GPU.** Partway through one session the laptop's GPU limit dropped to 33 W, and the network ran 5× slower. Check `enforced.power.limit` with `nvidia-smi --query-gpu=power.draw,enforced.power.limit,clocks_event_reasons.sw_power_cap --format=csv` under load. A faster power mode, on the laptop's own charger, lifts it, and the limit rises to 103–130 W under load.
8. **Restarting WSL clears `/tmp`.** Keep baseline binaries for before/after comparisons under `target/`.
