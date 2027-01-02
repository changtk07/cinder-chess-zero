# Training notes

Runs of `cinder train`, what they showed, and what to settle before a long run.

## Throwaway run on the laptop

Run from 2026-10-28 to 2026-10-30 at `fa47b2f`, on the RTX 5080 Laptop GPU, to check that the network learns. Its directory, `runs/throwaway`, stays on the laptop outside git.

Settings: the run defaults with 8 blocks of width 256. Each generation played 512 games at 200 simulations per move, 512 at once in bf16, then trained in f32 for 1,000 steps of 256 positions drawn from the last four generations' games, with AdamW at a learning rate of 3e-4 after 500 warmup steps and weight decay 1e-4.

| generation | white wins | black wins | draws | plies | policy loss | targets' entropy | value loss | draw baseline |
|---|---|---|---|---|---|---|---|---|
| 0 | 250 | 262 | 0 | 77 | 3.276 | 3.068 | 0.456 | 1.000 |
| 1 | 137 | 164 | 211 | 126 | 3.012 | 2.390 | 0.207 | 0.658 |
| 2 | 111 | 101 | 300 | 224 | 2.723 | 2.059 | 0.160 | 0.460 |
| 3 | 114 | 113 | 285 | 211 | 2.629 | 1.982 | 0.149 | 0.410 |
| 4 | 104 | 137 | 271 | 208 | 2.509 | 1.848 | 0.141 | 0.331 |
| 5 | 110 | 110 | 292 | 207 | 2.458 | 1.853 | 0.132 | 0.310 |
| 6 | 126 | 128 | 258 | 191 | 2.474 | 1.913 | 0.138 | 0.330 |
| 7 | 108 | 129 | 275 | 203 | 2.471 | 1.937 | 0.137 | 0.339 |
| 8 | 109 | 127 | 276 | 198 | 2.481 | 1.956 | 0.134 | 0.339 |
| 9 | 124 | 115 | 273 | 195 | 2.485 | 1.959 | 0.135 | 0.342 |

Each line is one generation's own games and the training that followed them. The value head then gave a single score, trained by squared error, and the draw baseline is the value loss of always predicting a draw over the training window. Runs now predict win, draw and loss probabilities, with a cross-entropy value loss and the results' entropy as its baseline, so their value losses don't compare with these.

Generation 10 against generation 0, 128 games at 50 simulations per move without root noise: 35 wins, 84 draws (12 at the ply limit) and 9 losses, a score of 0.602 or +72 Elo. Equal networks would split 44 decisive games about 22 to 22, give or take 3, so 35 to 9 is far outside chance.

How self-play games ended, estimated from each game's last position: from generation 3 on, about 46% were decisive, 35% drawn by repetition (or the occasional stalemate), 15–18% by the 50-move rule, and 2% stopped at the 512-ply limit. Untrained play in generation 0 ended every game in checkmate, mostly early blunders a 200-simulation search punishes.

### Findings

- **The network learns.** The value loss fell well under the draw baseline from generation 1, and generation 10 beat generation 0.
- **The losses flattened from about generation 5**, with draws holding at 50–55% and games at about 200 plies. Ten generations of 512 games is tiny by AlphaZero standards, so that's not yet a ceiling.
- **Draws come from not knowing how to make progress**, not from the ply limit: repetitions and the 50-move rule end about half of all games, and the limit rarely matters.
- **Evaluating each new network against the one before cost a quarter of each generation and showed nothing:** generation 1 against 0 drew 120 of 128 games at 50 simulations without noise, with 8 or 30 sampled opening plies. It's now off by default, and runs keep a reference network every ten generations for `cinder match` instead.
- **The laptop caps its GPU at 33 W in standby**, about a fifth of its speed, while the run keeps going. Keep it awake while it trains.

### Timing and size

At full power a generation took about 20–25 minutes, almost all of it self-play at about 23,000 simulations per second. Training ran at 11.4 steps per second, about 90 seconds a generation, after a first step that compiled kernels for about 3 minutes in a new process, or about 25 seconds once autotune results were cached.

A checkpoint with its optimizer state took 52 MB, a reference network 18 MB, and each generation's samples about 12 MB.

## Learning rate and training steps, on the desktop

Run from 2026-11-01 at `b61e2e4`, on the RTX 4090, after the value head changed to win, draw and loss probabilities. Three runs in `runs/lr-trials`, outside git, all at the defaults of 8 blocks of width 256 and 512 games of 200 simulations per generation, with the same seed, so they started from the same weights and played the same generation 0 games. They differed only in training:

| run | learning rate | steps per generation | time for 10 generations |
|---|---|---|---|
| a | 3e-4 | 1,000 | 310 minutes |
| b | 3e-4 | 3,000 | 330 minutes |
| c | 1e-3 | 1,000 | 295 minutes |

The three ran side by side on the one GPU, so their times are each about three times what a run alone takes.

The last generation's training, with the value loss as a share of the results' entropy, and the policy loss above the targets' entropy:

| run | value loss | results' entropy | share | policy loss above entropy |
|---|---|---|---|---|
| a | 0.318 | 0.792 | 40% | 0.54 |
| b | 0.165 | 0.856 | 19% | 0.58 |
| c | 0.377 | 0.788 | 48% | 0.51 |

These were about the same from generation 2 on.

Generation 10 against generation 0, 128 games at 50 simulations per move without root noise:

| run | wins | draws | losses | score | Elo |
|---|---|---|---|---|---|
| a | 24 | 97 | 7 | 0.566 | +46 |
| b | 44 | 77 | 7 | 0.645 | +103 |
| c | 35 | 90 | 3 | 0.625 | +89 |

The generation 10 networks against each other, 256 games per pair, in a scratch run holding copies of their checkpoints:

| pair | first's wins | draws | losses | score | decisive games from an even split |
|---|---|---|---|---|---|
| a against b | 55 | 157 | 44 | 0.521 | +1.1 standard deviations |
| a against c | 56 | 159 | 41 | 0.529 | +1.5 |
| b against c | 50 | 160 | 46 | 0.508 | +0.4 |

### Findings

- **Neither more steps nor a higher learning rate made a stronger network in ten generations.** Head to head, no pair differs significantly. Run a, the defaults, won both of its pairings narrowly: 111 to 85 in decisive games against the other two together, 1.9 standard deviations from an even split.
- **Matches against generation 0 disagree with the matches between the runs.** Run b scored best against generation 0 and run a worst, yet run a did at least as well as both head to head. With 30 to 50 decisive games in 128, scores against a weak opponent are too noisy to rank similar networks; compare them directly instead.
- **Three times the steps cut the value loss in half without stronger play.** Run b saw each position in its window about three times as often, so its lower value loss is mostly a closer fit to positions it trained on.
- **The policy loss stays about 0.5 above the targets' entropy whatever the training.** More steps or a higher learning rate didn't close it, so it isn't underfitting. A 200-simulation search's visit counts carry noise no network can predict, which likely accounts for most of it.
- **With the new value head, run a scored 0.566 against generation 0**, against 0.602 for the throwaway run with the same settings and the old head. The difference is under one standard deviation.

So the defaults stay: a learning rate of 3e-4 and 1,000 steps per generation, the cheapest of the three. A learning rate schedule is worth a look once a long run's losses and match results flatten.

### Since then

- **Cheaper data.** Self-play is nearly all of the time. Reusing the search tree between moves now plays games about 1.55–1.8× as fast (`docs/performance.md`, "Tree reuse"). Fewer simulations for most moves, KataGo's playout cap randomization, is a run option whose trial is below.

## Playout cap randomization, on the desktop

Run on 2026-11-01 at `4730ad4`, on the RTX 4090. Two runs in `runs/pcr-trial`, outside git and only on the desktop, side by side for 4 hours each from the same seed, so they started from the same weights:

| run | searches | games per generation | generations in 4 hours |
|---|---|---|---|
| base | every move in full, 200 visits | 512 | 14 |
| pcr | a quarter of moves in full (`full_search_share` 0.25), the rest 50 visits (`fast_sims`) | 2,048 | 8 |

So both trained on about the same number of samples per generation, from 512 games' full searches against a quarter of 2,048 games' moves, with the run defaults otherwise. pcr's value loss stayed about 70% of its results' entropy against about 40–45% for base, and its policy loss closer to its targets' entropy, about 0.37 above it against about 0.48.

The binary predates `5ac5368`, so pcr's `history.csv` splits decisive games between white and black wrongly, and its `average_plies` is samples per game, about a quarter of the real length. Draws, decisive totals and losses are right. Neither run can be resumed by later binaries.

The latest networks against each other, 512 games at 50 simulations per move without root noise, in a scratch run holding copies of their checkpoints:

| match | base 14's wins | draws | pcr 8's wins | pcr's score | decisive games from an even split |
|---|---|---|---|---|---|
| base 14 against pcr 8 | 76 | 284 | 152 | 0.574, +52 Elo | 5.0 standard deviations |

Each against their common generation 0, 128 games at 50 simulations per move without root noise:

| run | wins | draws | losses | score | Elo |
|---|---|---|---|---|---|
| base 14 | 41 | 83 | 4 | 0.645 | +103 |
| pcr 8 | 71 | 54 | 3 | 0.766 | +206 |

### Findings

- **For the same GPU time, playout cap randomization made the clearly stronger network**, with fewer generations: pcr won 152 of the 228 decisive games, where equal networks would split them about 114 each, give or take 8.
- **Its higher value loss didn't mean a worse network.** pcr's positions come from 4× as many games, so they're harder to fit than base's, and the loss compares runs poorly, as in the learning rate trial.
- **Against generation 0 the two agree with the head-to-head**, this time: pcr scored 0.766 to base's 0.645.

So runs now default to it, with a quarter of moves in full and 2,048 games per generation as in this trial. A share or fast search size other than 0.25 and 50 is untested.

## The long run

Started on 2026-11-02 at `202cb93`, on the RTX 5080 laptop, as `runs/long` with the run defaults: 8 blocks of width 256; 2,048 games per generation with a quarter of moves searched at 200 simulations and the rest at 50; 1,000 training steps of 256 positions per generation from the last four generations; 512 games at once in bf16. It syncs to `gdrive:cinder-runs/long` (`--sync gdrive:cinder-runs`), so either machine can continue it.

A generation takes about 20 minutes on the laptop at full power: 18.5 minutes of self-play at about 26,400 simulations per second, 1 minute 45 seconds of training, and a push to Google Drive of about 40 seconds that training doesn't wait for. The laptop dropped to its 33 W cap a few times while unattended.

| generation | white wins | black wins | draws | plies | policy loss | targets' entropy | value loss | results' entropy |
|---|---|---|---|---|---|---|---|---|
| 0 | 714 | 727 | 607 | 152 | 3.117 | 2.956 | 0.747 | 1.060 |
| 1 | 276 | 283 | 1,489 | 227 | 2.909 | 2.592 | 0.468 | 0.820 |
| 2 | 448 | 404 | 1,196 | 186 | 2.857 | 2.526 | 0.473 | 0.796 |
| 4 | 437 | 422 | 1,189 | 184 | 2.728 | 2.361 | 0.517 | 0.708 |
| 6 | 421 | 431 | 1,196 | 167 | 2.695 | 2.347 | 0.584 | 0.800 |
| 8 | 433 | 444 | 1,171 | 159 | 2.691 | 2.317 | 0.575 | 0.824 |
| 10 | 467 | 463 | 1,118 | 154 | 2.665 | 2.264 | 0.568 | 0.846 |
| 12 | 497 | 489 | 1,062 | 154 | 2.632 | 2.211 | 0.577 | 0.894 |
| 14 | 506 | 417 | 1,125 | 157 | 2.619 | 2.186 | 0.565 | 0.906 |
| 16 | 508 | 448 | 1,092 | 159 | 2.610 | 2.165 | 0.535 | 0.869 |
| 18 | 477 | 454 | 1,117 | 162 | 2.601 | 2.141 | 0.521 | 0.846 |
| 19 | 504 | 449 | 1,095 | 158 | 2.598 | 2.137 | 0.535 | 0.864 |
| 20 | 477 | 485 | 1,086 | 160 | 2.605 | 2.146 | 0.552 | 0.874 |
| 22 | 578 | 540 | 930 | 161 | 2.585 | 2.103 | 0.599 | 0.943 |
| 24 | 552 | 550 | 946 | 168 | 2.557 | 2.054 | 0.596 | 0.968 |
| 26 | 529 | 509 | 1,010 | 170 | 2.519 | 1.993 | 0.589 | 0.972 |
| 28 | 483 | 521 | 1,044 | 177 | 2.476 | 1.951 | 0.581 | 0.979 |
| 29 | 581 | 472 | 995 | 169 | 2.473 | 1.952 | 0.579 | 0.990 |
| 30 | 548 | 480 | 1,020 | 175 | 2.465 | 1.952 | 0.569 | 0.991 |
| 32 | 562 | 568 | 918 | 171 | 2.442 | 1.930 | 0.569 | 1.012 |
| 34 | 526 | 521 | 1,001 | 168 | 2.432 | 1.917 | 0.567 | 1.021 |
| 36 | 543 | 514 | 991 | 175 | 2.418 | 1.902 | 0.557 | 1.029 |
| 38 | 576 | 507 | 965 | 173 | 2.405 | 1.886 | 0.541 | 1.032 |
| 39 | 589 | 488 | 971 | 177 | 2.396 | 1.874 | 0.538 | 1.034 |
| 40 | 588 | 538 | 922 | 180 | 2.387 | 1.860 | 0.541 | 1.041 |
| 41 | 655 | 607 | 786 | 171 | 2.372 | 1.844 | 0.544 | 1.062 |
| 43 | 654 | 578 | 816 | 174 | 2.362 | 1.828 | 0.538 | 1.079 |
| 45 | 629 | 618 | 801 | 175 | 2.346 | 1.809 | 0.530 | 1.082 |
| 47 | 631 | 593 | 824 | 177 | 2.313 | 1.763 | 0.516 | 1.084 |
| 49 | 612 | 604 | 832 | 178 | 2.292 | 1.739 | 0.510 | 1.086 |
| 51 | 655 | 620 | 773 | 178 | 2.269 | 1.728 | 0.511 | 1.087 |
| 53 | 654 | 654 | 740 | 180 | 2.242 | 1.712 | 0.501 | 1.094 |
| 55 | 672 | 653 | 723 | 181 | 2.214 | 1.686 | 0.489 | 1.097 |
| 57 | 712 | 632 | 704 | 179 | 2.188 | 1.665 | 0.476 | 1.098 |
| 59 | 663 | 651 | 734 | 187 | 2.150 | 1.636 | 0.476 | 1.098 |
| 61 | 680 | 644 | 724 | 184 | 2.113 | 1.604 | 0.478 | 1.098 |
| 63 | 696 | 657 | 695 | 180 | 2.110 | 1.603 | 0.472 | 1.098 |
| 65 | 674 | 694 | 680 | 182 | 2.113 | 1.610 | 0.468 | 1.099 |
| 67 | 691 | 656 | 701 | 184 | 2.106 | 1.603 | 0.467 | 1.099 |
| 69 | 668 | 680 | 700 | 182 | 2.106 | 1.597 | 0.465 | 1.098 |
| 71 | 663 | 665 | 720 | 181 | 2.110 | 1.594 | 0.470 | 1.098 |
| 73 | 642 | 715 | 691 | 183 | 2.111 | 1.593 | 0.471 | 1.098 |
| 75 | 704 | 727 | 617 | 171 | 2.119 | 1.603 | 0.465 | 1.099 |
| 77 | 689 | 732 | 627 | 190 | 2.106 | 1.594 | 0.478 | 1.098 |
| 78 | 713 | 713 | 622 | 187 | 2.093 | 1.583 | 0.469 | 1.098 |
| 79 | 783 | 706 | 559 | 187 | 2.079 | 1.565 | 0.460 | 1.098 |

Generation 10 against generation 0, 128 games at 50 simulations per move without root noise: 61 wins, 65 draws (11 at the ply limit) and 2 losses, a score of 0.730 or +173 Elo, close to the playout cap trial's +206 for its generation 8. Against an untrained network the score will soon saturate, so later references play the one before.

| match | games | wins | draws | losses | score | Elo | decisive games from an even split |
|---|---|---|---|---|---|---|---|
| 10 against 0 | 128 | 61 | 65 | 2 | 0.730 | +173 | +10.4 standard deviations |
| 20 against 10 | 256 | 68 | 160 | 28 | 0.578 | +55 | +4.1 |
| 30 against 20 | 256 | 76 | 154 | 26 | 0.598 | +69 | +5.0 |
| 40 against 30 | 256 | 70 | 161 | 25 | 0.588 | +62 | +4.6 |
| 50 against 40 | 256 | 87 | 144 | 25 | 0.621 | +86 | +5.9 |
| 60 against 50 | 256 | 103 | 124 | 29 | 0.645 | +103 | +6.4 |
| 70 against 60 | 256 | 79 | 141 | 36 | 0.584 | +59 | +4.0 |
| 80 against 70 | 256 | 78 | 145 | 33 | 0.588 | +62 | +4.3 |

All at 50 simulations per move without root noise, each match's Elo uncertain by about ±15. After the first ten generations, each ten gained 55–103 Elo, so generation 80 is roughly 670 Elo above generation 0, though chaining adds up each match's error. At generation 80 the run directory took 1.2 GB, growing by about 15 MB a generation.

The run was stopped after generation 74's training and continued from checkpoint 75 to 80 at `c097033`, whose only change stops a run without a CUDA panic on exit. From generation 10 to 20 the draw rate held at 52–59% and games at about 155 plies, while the policy loss kept falling slowly. From 20 to 30 the draws fell to 45–53% and games lengthened to about 170 plies, with the policy loss falling faster again, and progress didn't slow: 20 to 30 gained a little more than 10 to 20. From 30 to 40, draws stayed at 45–52% and games at about 175 plies, and the value loss fell to its lowest share of the results' entropy, 52%. From generation 41 the draws dropped to 38–42% and stayed there, both losses fell faster, and 40 to 50 was the largest gain since the first ten generations. From 50 to 60 the draws kept falling, to 33–38%, with games lengthening to about 180 plies, the value loss under half the results' entropy, and a larger gain again. From 61 to 69 everything held still: draws at 33–36%, games at about 183 plies, the policy loss at 2.11 against targets' entropy of 1.60, and the value loss barely moving. 60 to 70 gained +59, down from +103, a drop of about two standard deviations, so progress has probably slowed at the constant learning rate of 3e-4. From 75 on, draws fell to 27–32% and both losses started falling again by generation 79, and 70 to 80 gained +62, about the same as 60 to 70.

### A lower learning rate, from generation 80

Run on 2026-11-03 at `49210ac`, on the laptop. With losses flat from generation 61 to 75 and 60 to 70 gaining less than 50 to 60, the run was copied at checkpoint 80 to `runs/long-lr1e-4`, outside git and not synced, with only the learning rate changed from 3e-4 to 1e-4. Both trained 10 generations side by side, from the same seed, so generation 80's games were the same in both.

| generation | 3e-4 draws | 3e-4 policy loss | 3e-4 value loss | 1e-4 draws | 1e-4 policy loss | 1e-4 value loss |
|---|---|---|---|---|---|---|
| 81 | 29% | 2.066 | 0.468 | 25% | 2.047 | 0.467 |
| 83 | 27% | 2.046 | 0.463 | 26% | 2.017 | 0.478 |
| 85 | 31% | 2.021 | 0.458 | 25% | 1.989 | 0.468 |
| 87 | 28% | 2.022 | 0.459 | 26% | 1.990 | 0.474 |
| 89 | 28% | 2.035 | 0.454 | 25% | 1.995 | 0.483 |

The two generation 90 networks against each other, 512 games at 50 simulations per move without root noise: 1e-4 won 128, drew 274 and lost 110, a score of 0.518 or +12 Elo, 1.2 standard deviations from an even split in decisive games.

- **The lower learning rate made no clear difference in ten generations.** Its policy loss fell about 0.04 further and its games drew a little less, but its value loss rose, and head to head it was within chance of the 3e-4 network.
- So the run continues at 3e-4 from `runs/long`'s checkpoint 90. A decay is worth trying again once the ten-generation matches stop showing gains.

### A lower learning rate again, from generation 130

The run moved to the desktop at checkpoint 90, pulled from Google Drive, and has run there at `2234678` since generation 91, taking about 7.5 minutes a generation. At 3e-4 the ten-generation matches kept gaining, but less:

| match | games | wins | draws | losses | score | Elo | decisive games from an even split |
|---|---|---|---|---|---|---|---|
| 90 against 80 | 256 | 79 | 114 | 63 | 0.531 | +22 | +1.3 standard deviations |
| 100 against 90 | 256 | 76 | 139 | 41 | 0.568 | +48 | +3.2 |
| 110 against 100 | 256 | 72 | 137 | 47 | 0.549 | +34 | +2.3 |
| 120 against 110 | 256 | 70 | 125 | 61 | 0.518 | +12 | +0.8 |

That's about +29 every ten generations, half the +55–103 from 10 to 80. So on 2026-11-08 the trial from generation 80 was repeated at checkpoint 130: the run was copied to `runs/long-130-lr1e-4`, outside git and not synced, with only the learning rate changed to 1e-4. Both trained 10 generations side by side from the same seed, at about 16,500 simulations per second each.

| generation | 3e-4 draws | 3e-4 policy loss | 3e-4 value loss | 1e-4 draws | 1e-4 policy loss | 1e-4 value loss |
|---|---|---|---|---|---|---|
| 131 | 24% | 1.991 | 0.425 | 24% | 1.985 | 0.436 |
| 133 | 25% | 1.992 | 0.427 | 25% | 1.966 | 0.451 |
| 135 | 29% | 1.976 | 0.430 | 23% | 1.947 | 0.450 |
| 137 | 26% | 1.968 | 0.430 | 23% | 1.953 | 0.452 |
| 139 | 25% | 1.962 | 0.418 | 20% | 1.952 | 0.444 |

The two generation 140 networks against each other, 512 games at 50 simulations per move without root noise: 1e-4 won 174, drew 234 (4 at the ply limit) and lost 104, a score of 0.568 or +48 Elo, 4.2 standard deviations from an even split in decisive games.

- **This time the lower learning rate was clearly better.** As at generation 80, its policy loss fell a little further, its games drew less, and its value loss was higher. Yet head to head it gained as much in ten generations as 90 to 100, the best ten at 3e-4 since generation 80, and four times what 110 to 120 gained.
- So `runs/long` continues at 1e-4, but from its own checkpoint 140, trained at 3e-4, not the copy's. The script that played the match and restarted the run only changed the learning rate, which threw away the trial's ten generations at 1e-4. Next time the winner's checkpoints should carry on.
- By generation 177 the policy loss had fallen from 1.95 at generation 140 to 1.84, and its gap to the targets' entropy from 0.48 to 0.41.

### The run at 1e-4, and 3e-5 from generation 210

Each ten generations of `runs/long` against the ten before, 256 games at 50 simulations per move:

| match | learning rate | wins | draws | losses | score | Elo |
|---|---|---|---|---|---|---|
| 130 against 120 | 3e-4 | 85 | 115 | 56 | 0.557 | +40 |
| 140 against 130 | 3e-4 | 60 | 124 | 72 | 0.477 | −16 |
| 150 against 140 | 1e-4 | 85 | 122 | 49 | 0.570 | +49 |
| 160 against 150 | 1e-4 | 97 | 116 | 43 | 0.605 | +74 |
| 170 against 160 | 1e-4 | 99 | 113 | 44 | 0.607 | +76 |
| 180 against 170 | 1e-4 | 108 | 101 | 47 | 0.619 | +84 |
| 190 against 180 | 1e-4 | 74 | 124 | 58 | 0.531 | +22 |
| 200 against 190 | 1e-4 | 90 | 104 | 62 | 0.555 | +38 |

The drop to 1e-4 at generation 140 brought back gains of +49–84 every ten generations, but they slowed again after 180. So at checkpoint 210 the run was split once more, into itself at 1e-4 and `runs/long-210-lr3e-5` at 3e-5, the same in everything else.
- The split came 35 games into generation 210's self-play. Both lines finished and trained on that generation separately, so checkpoint 211 is the first that differs.
- Both trained side by side, at about 15,000–16,500 simulations per second each. They were paused at checkpoint 211 from 2026-11-08 to 11-14.

| generation | 1e-4 draws | 1e-4 policy loss | 1e-4 value loss | 3e-5 draws | 3e-5 policy loss | 3e-5 value loss |
|---|---|---|---|---|---|---|
| 211 | 22% | 1.894 | 0.495 | 24% | 1.901 | 0.530 |
| 213 | 25% | 1.903 | 0.511 | 22% | 1.911 | 0.564 |
| 215 | 20% | 1.892 | 0.495 | 24% | 1.892 | 0.562 |
| 217 | 21% | 1.891 | 0.491 | 24% | 1.900 | 0.574 |
| 219 | 21% | 1.885 | 0.486 | 22% | 1.908 | 0.578 |

The two generation 220 networks against each other, 512 games at 50 simulations per move: 3e-5 won 127, drew 192 (none at the ply limit) and lost 193, a score of 0.436 or −45 Elo, 3.7 standard deviations from an even split in decisive games.

- **Lowering the learning rate again was clearly worse.** At 3e-5 the value loss rose from 0.50 to 0.58 over the ten generations, while at 1e-4 it stayed near 0.49. The policy loss held level instead of falling. The lower rate left the value head behind as each generation's games changed, and the network lost about as much in ten generations as 1e-4 gains.
- `runs/long` continues at 1e-4 from its own checkpoint 220. The 3e-5 line was deleted.

### Generations 220 to 290

Each ten generations against the ten before, 256 games at 50 simulations per move:

| match | wins | draws | losses | score | Elo |
|---|---|---|---|---|---|
| 230 against 220 | 134 | 58 | 64 | 0.637 | +97 |
| 240 against 230 | 76 | 147 | 33 | 0.584 | +59 |
| 250 against 240 | 51 | 118 | 87 | 0.430 | −49 |
| 260 against 250 | 80 | 131 | 45 | 0.568 | +48 |
| 270 against 260 | 128 | 70 | 58 | 0.637 | +97 |
| 280 against 270 | 61 | 134 | 61 | 0.500 | +0 |
| 290 against 280 | 70 | 95 | 91 | 0.459 | −29 |
| 290 against 220 | 125 | 66 | 65 | 0.617 | +83 |
| 290 against 270 | 107 | 101 | 48 | 0.615 | +82 |

- **The steps don't add up.** The ten-generation matches chain to about +220 Elo, but 290 scored only +83 against 220 directly, and as much against 270. Matches between a run's own networks can't say how strong it is, so the run needs a scale from outside it.
- The run was paused at checkpoint 300 on 2026-11-15, to find out why it plays so badly.

### Against Stockfish, at generation 300

`scripts/stockfish-match.sh` plays a generation against Stockfish 19 over UCI with fastchess (1.8.2 alpha). Each game starts from one of the 160 balanced 8-ply openings in `scripts/openings.epd`, each opening is played with both colours, and games are played out without adjudication. Cinder searched 800 nodes a move with the batched UCI search, on the desktop's RTX 4090.

- Generation 290 against Stockfish limited to 1320 Elo, the lowest rating it offers, at 60+0.6: 1 win, 1 draw and 18 losses.
- Generation 300 against Stockfish at a fixed number of nodes a move, 10 games each: it lost every game at 1, 10, 30, 100, 300, 1,000 and 3,000 nodes. Some games were over in 17–21 plies. Stockfish at one node a move plays little more than its evaluation, which counts material, so it collects whatever Cinder leaves hanging.

### The material blind spot

Generation 300 barely values material:

- **Value head:** taking the opponent's queen off the start position raises its value by about 70 centipawns, under a pawn, and a knight by about 16. Generation 100 valued the queen at about 24.
- **Policy and search:** it misses free pawn-takes-knight captures for either colour, even at 3,200 nodes, though it does take a hanging queen with a knight.
- **Not a bug:** FEN parsing, the value targets' signs, the move encoding and the batched UCI search all checked out. The older search, which evaluates one position at a time as self-play does, plays the same moves.

The cause is in its own games. In generation 299's self-play:

- **Material doesn't win.** A side a piece up with more than 20 pieces on the board wins 54% and loses 25%. A side 9 or more points up with 10 or fewer pieces left still draws 19%.
- **It stopped improving.** The mean result for a side 5 or more points up rose from +0.13 at generation 1 to +0.76 at 299, but has been flat since about 200.
- **Captures are skipped.** When a winning capture, a piece taking one worth more, is available, it's the most visited move only 51% of the time.
- **Big leads swing back and forth.** In one game White was 23 points up with 9 pieces left from move 48 to move 89, and drew after 193 plies. In another White was 10 points up at move 19, and lost.
- **The value head is right about these games.** Its mean in each material bucket matches the games' mean result. For example, 9 or more points up with more than 10 pieces left: the games score +0.73 and the network +0.71.

So it's a loop. The games don't convert material, so the value head learns material is worth little, so the search doesn't play for it, so the games don't convert material.

### Search fixes on generation 300, without training

Two changes to the search, on the branch `blind-exp`:

- **A mate solver.** A node is marked won once one of its moves mates or leads to a lost node, and lost once every move leads to a won node; a proven win at the root is played.
- **First-play urgency**, as Leela does it. An untried move scores the parent's value minus 0.3 × the square root of the prior share of the moves already tried, instead of a draw.

Both were measured with the batched UCI search in two tests:

- **Won endgames:** 100 positions from generation 299's games, with 10 or fewer pieces left and the side to move 9 or more points up, played out against itself at 200 nodes a move.
- **Blunders:** 400 positions with more than 10 pieces left, from generation 299's games. Stockfish at depth 12 scores the position before and after Cinder's move, capped at ±1,000 centipawns. A blunder loses 200 centipawns or more.

| search | won endgames won | blunders at 200 nodes |
|---|---|---|
| unchanged | 75 | 18.5% |
| mate solver | 74 | 18.5% |
| first-play urgency | 78 | 17.2% |
| both | 77 | 17.0% |

- **Little changes.** Both together shortened the median win from 69 plies to 53. The other differences are within noise.
- **Draws are lack of progress.** The unchanged search's 25 draws were 14 by repetition, 6 by the 50-move rule, 3 stalemates and 2 by insufficient material. Of the 13 positions the network scored under a pawn up, it drew 10.
- **More search barely helps.** The search that evaluates one position at a time blundered 19.2% of the time at 50 nodes and 17.2% at 800. The batched search blundered 18.8% at 50 and 19.0% at 800. A deeper search still trusts the same values. (400 positions were too few to tell: on 1,600, generation 340 blundered 19.5% at 50, 16.8% at 200 and 14.8% at 800.)
- **The fix has to change what training sees.** Next is ten generations from checkpoint 300 with both changes in self-play, against `runs/long` itself. After that, a moves-left head, or the search's value mixed into the value target. Tablebases stay out of training, so the run still learns from the rules alone.

### Finishing won games, on generation 300

Run on 2026-12-29 on the laptop, looking for something better in endgames than a moves-left head. In generation 299's self-play, 1,434 games reached a won endgame (10 or fewer pieces left and the side to move 9 or more points up), and 223 of those were drawn. In 174 of the draws the side was still 9 or more points up at the last recorded position.

**Why won games stall:** a search scored moves it hadn't tried as draws, 0, while the moves it had tried scored about 0.95. At 50 simulations a move needed about 9% of the priors to be tried even once, so the search kept to the network's favourites, mostly king moves, and training on those searches made them favourites again. One side with a queen and two rooks against a bare king walked its king for 100 plies. In generations 290–297 the side ahead won 87% of these endgames from positions with the 50-move counter under 10, and 34% from 90 or more.

Earlier networks showed the same. Generation 130, with a queen, a rook and four pawns against two pawns, at 400 simulations a move against Stockfish's defence, had a mate in two or three on the board for 15 moves running without playing one, and gave a queen away twice. It mated a lone king with a queen or a rook in about twice the moves needed. Generation 220, against a 1300-rated bot, pushed pawns and walked its king about in won endgames with rooks or a queen on the board.

Four changes to the search, all needing no training (`SearchOptions` in `src/engine/mcts.rs`):

- **Repetitions:** a position's second occurrence scores as a draw.
- **Mate solver**, as above.
- **Untried moves** score as the parent's value, first-play urgency without a reduction.
- **Boredom:** a winning side spreads up to half of its moves' priors evenly over all of them, growing over the 20 plies after a capture or pawn move.

The moves-left head was trained on generations 282–289 with the rest of the network frozen, and used as Leela does, at its default strength. Each search played won endgames from generations 295–299 against the unchanged search, with generation 300 on both sides, and whole games from both sides of the 160 openings in `scripts/openings.epd`:

| search | won, 50 simulations (256) | won, 200 simulations (128) | median win at 200 | whole games, 50 simulations (320) |
|---|---|---|---|---|
| unchanged | 80.5% | 89.1% | 59 plies | |
| repetitions | 88.3% | | | |
| repetitions + moves-left head | 88.7% | | | |
| repetitions, mate solver, untried moves | 90.2% | 97.7% | 37 plies | 0.725, +168 Elo |
| the same + moves-left head | 89.8% | 99.2% | 31 plies | |
| **the same + boredom** | **94.9%** | **98.4%** | **21 plies** | **0.753, +194 Elo** |

- **The four together win most.** At 50 simulations they gained 39 endgames and lost 2 against the unchanged search. Boredom's own share is +4.7 ± 1.5 points in endgames and +2.8 ± 1.2 in whole games; the other three bring most of the gain.
- **A moves-left head adds nothing measurable** to the wins at 50 simulations, where boredom beats it by 5.1 ± 1.6 points. At 200 the two win about as often, and boredom about 19 plies sooner. At five times Leela's strength, on the endgames of the last point below, the head alone halved the median win but won 3.5 points less than the unchanged search, by running into repetitions.
- **What else didn't work**, on another 256 endgames, from generations 290–294: a head predicting the result and when it comes, 3.5 points worse than the unchanged search; and showing the network a higher 50-move counter, 7.4 points worse at 40 and no better at 70.
- **Elo between the same network's searches** says little about other opponents, and none of this was measured against Stockfish.

The version in the code searches kept trees and batches too, which the experiment didn't. With the four options off it chose the same moves as before in 22,166 searches. With them on:

| search | unchanged | with the four changes |
|---|---|---|
| a position at a time, 50 simulations, 256 won endgames | 80.5% | 93.4% |
| batched as over UCI, 200 nodes, 128 won endgames | 84.4%, median win 42 plies | 96.1%, median win 11 plies |

In self-play as a run plays it, with noise, kept trees and a quarter of moves searched in full, generation 300 played 256 games each way, without any training:

| self-play | unchanged | with the four changes |
|---|---|---|
| won endgames won | 83.9% of 174 | 94.1% of 152 |
| median plies from there to the win | 93 | 44 |
| games drawn | 24% | 15% |
| plies a game | 188 | 144 |
| mean result once 5 or more points up with more than 10 pieces left | +0.44 ± 0.05 | +0.36 ± 0.06 |
| policy targets' entropy, more than 20 pieces left | 1.59 | 1.71 |
| policy targets' entropy, won endgames | 1.01 | 1.85 |

- **The games finish**, and are about a quarter shorter, so a generation takes fewer simulations.
- **The policy targets are much less sharp** in won endgames. That's partly the point, since the old targets were sure of moves that led nowhere, but most of it comes before boredom is at full strength, and it could teach the network a vaguer policy. Only training can tell.
- **Material with many pieces left converts no better.** The changes finish won endgames; they don't fix the blind spot above by themselves.

Whether training on such games makes a stronger network is measured below.

### Training with the search changes, from generation 300

Run on 2026-12-30 and 31 on the laptop. Each copy of checkpoint 300 trained ten generations at the long run's settings and from the same seed, differing only in the settings below. The first two are `scripts/search-trial.sh`.

`pruned_visits` was added after the first two. The untried-move score gives many moves a single visit, and the counts taught the network to like each of them a little. Pruning takes one visit off every move in the recorded samples, so those moves drop out of the targets, while the games are played as before.

Self-play in the last of the ten generations:

| copy | won endgames won | draws | targets' entropy |
|---|---|---|---|
| old: AlphaZero's search | 83.7% | 22% | 1.40 |
| four: the four changes, boredom 0.5 | 95.7% | 8% | 2.08 |
| pruned: `pruned_visits` 1, boredom 0 | 96.9% | 9% | 1.61 |
| pruned + boredom: `pruned_visits` 1, boredom 0.5 | 96.1% | 9% | 1.67 |

Matches between the final networks, at 50 simulations a move, from both sides of the 160 openings (`match --openings scripts/openings.epd`, 320 games each). Elo with 95% ranges, with both sides using the old search and then the four changes:

| match | both with the old search | both with the four changes |
|---|---|---|
| four against old | −21 (−51 to +9) | +32 (−4 to +68) |
| pruned against old | +30 (0 to +61) | +88 (+51 to +126) |
| pruned against four | +38 (+7 to +70) | +48 (+12 to +85) |
| pruned + boredom against four | +83 (+52 to +115) | +16 (−20 to +53) |
| pruned + boredom against pruned | +8 (−25 to +40) | −18 (−55 to +17) |

- **The four changes alone didn't make a measurably stronger network**, though their games finish. Their targets got vaguer every generation, from an entropy of 1.85 to 2.08.
- **Pruning carries the gain:** +49 (+25 to +73) over both matches where it's the only difference.
- **Boredom makes no measurable difference to training:** −5 (−30 to +19) over both matches. So the defaults are `pruned_visits` 1 and `boredom` 0. Its gain in play, above, was with a network trained without any of the changes, and hasn't been measured with these.
- **The untried-move score makes most of the vagueness.** In generation 300's self-play the entropy is 1.40 with all four off and 1.85 with all on. With one of them off it's 1.45 without the untried-move score, 1.75 without boredom, 1.81 without the mate solver and 1.84 without the repetition fix.
- **A partial `fpu_reduction` isn't a way out.** With boredom off, 0.1, 0.2 and 0.4 brought the entropy to 1.64, 1.55 and 1.39, but won only 89–92% of won endgames, against 97% at 0.
- **Each copy was trained once**, so the ranges cover luck in the matches but not in training, and none of these networks has played Stockfish.
- **Matches from the start position repeat themselves.** In two of the trial's first matches, only 63 and 150 of 256 games were different. The long run's ten-generation matches above started there too, so their Elo is less certain than it looks.

### Generations 300 to 370

The run continued on 2026-12-31 on the laptop, with the defaults of the last section and a new seed. From generation 330, recorded moves are searched at 800 simulations instead of 200 (next section). Each ten generations against the ten before, from the 160 openings with the run's own search, 320 games at 50 simulations a move and, from 330, another 320 at 100. Elo with 95% ranges:

| match | Elo |
|---|---|
| 310 against 300 | +115 (+78 to +154) |
| 320 against 310 | +46 (+10 to +83) |
| 330 against 320 | +49 (+24 to +75) |
| 340 against 330 | +72 (+46 to +99) |
| 350 against 340 | +43 (+17 to +70) |
| 360 against 350 | +64 (+38 to +91) |
| 370 against 360 | +67 (+41 to +94) |

Blunders give a scale from outside the run. They're counted as above, by Stockfish at depth 12, at 200 simulations a move, on 8,000 positions from generations 299, 309, 329 and 339:

| network | blunders |
|---|---|
| 330 | 16.6% |
| 340 | 15.4% |
| 350 | 15.2% |
| 360 | 14.4% |
| 370 | 13.8% |
| Stockfish at 1 node | 5.4% |

- **It improves, but more slowly than its matches say.** From 330 to 370 blunders fell by 2.8 ± 0.8 points. On half of the positions, the new defaults' ten generations from 300 to 310 took 2.3 ± 1.1 points off.
- **Won endgames are won.** Generation 349 won 98.8% of them in self-play, and drew under 8% of its games.

### Deeper searches, from generation 330

Run on 2027-01-01. Generations 330 to 340 were trained twice, with 200 and with 800 simulations for the recorded moves, everything else the same.

| network 340, trained with | against 330 | blunders | ten generations took |
|---|---|---|---|
| 200 simulations | +9 (−16 to +35) | 16.2% | about 2 hours |
| 800 simulations | +72 (+46 to +99) | 15.4% | 5.5 hours |

- **800 made the stronger network:** +40 (+15 to +67) in 640 games against each other, and 0.8 ± 0.75 points fewer blunders. So the run continued from it.
- **It isn't known to be worth its time.** 200 simulations could have trained about 28 generations in those 5.5 hours, which wasn't tried.

### The value learned results by heart

Found and fixed on 2027-01-02. The value's loss on a generation's games falls each time the network trains on them: 0.73 before, 0.46 after one generation, 0.36 after two and 0.30 after three. On games it hadn't trained on it had barely moved since generation 310, while the policy kept improving: on generation 369's it was 0.71 for network 310 and 0.69 for 369. With more than 20 pieces on the board it was worse than always guessing the average result, 1.03 against 0.92, and it was about twice as sure of itself as it should have been.

**Why:** a game has about 33 recorded positions and one result, and training draws each position about four times. A window of four generations holds 270,000 positions but only 8,192 results, few enough to remember.

Each fix retrained generation 340 to 350 on the run's own saved games, so nothing new was played. Value loss is on 32,590 positions of games from generations 350–353, which none of them trained on, and matches are 320 games at 100 simulations from the openings:

| copy | value loss | with more than 20 pieces | blunders | against no fix |
|---|---|---|---|---|
| no fix | 0.736 | 1.02 | 15.2% | |
| a quarter of the weight on the value loss | 0.721 | 0.99 | 14.7% | +20 (−18 to +57) |
| `mirror` | 0.658 | 0.97 | 14.4% | +99 (+62 to +139) |
| `window_generations` 16 | 0.654 | 0.90 | 14.6% | +129 (+91 to +171) |
| **`value_lambda` 0.85** | **0.584** | **0.84** | **12.7%** | **+209 (+168 to +256)** |

`value_lambda` 0.85 then served as the comparison for a second round:

| copy | value loss | blunders | against `value_lambda` 0.85 |
|---|---|---|---|
| `value_lambda` 0.7 | 0.574 | 12.3% | +22 (−15 to +59) |
| 0.85 + `mirror` | 0.575 | 11.8% | +46 (+10 to +83) |
| 0.85 + window 16 | 0.581 | 12.0% | +51 (+15 to +89) |
| **0.85 + both** | **0.570** | **11.3%** | **+65 (+28 to +103)** |

- **The better a fix predicts unseen games, the better it plays.** Blended targets also bring the value's confidence about right.
- **With all three, 340 to 350 on old games beat what the run gained by 370:** 11.3% blunders against 13.8%, 2.5 ± 0.7 points fewer.
- **The policy pays a little.** Its loss on unseen games is 0.016 higher with all three than without, mostly from the longer window.
- **Each copy was trained once**, as above.

With all three, generations 340 to 370 were then retrained on the same saved games, in 47 minutes:

| network 370 | blunders | against the run's own 370 |
|---|---|---|
| the run's own | 13.8% | |
| retrained | 10.0% | +371 (+333 to +418), 640 games |

- **It's far more than the run had gained from the same games.** Its own thirty generations took 1.6 points off the blunders, 15.4% to 13.8%, and retraining took off another 3.8. The games held much more than the network was learning from them.
- **The value now learns from game to game.** Its loss on each generation's games before training on them fell from 0.75 to about 0.56, where the run's own networks stayed near 0.7.
- The long run continues from the retrained 370, with `window_generations` 16.

Generations 370 to 380 were the first played by a network trained this way, in 5 hours:

| network 380 | blunders | against the retrained 370 |
|---|---|---|
| with the fixes, on new games | 9.5% | +99 (+72 to +126), 640 games |

- **It keeps improving, at about the old pace.** 0.5 ± 0.4 points fewer blunders; from 330 to 370, before the fixes, ten generations took off 0.7 on average. The large gain came once, from games already played.
- **Results are no longer learned by heart.** On generation 375's games the value loss is 0.592 for network 380, which trained on them for five generations, and 0.604 for network 370, which never did. Before the fixes, three generations of training took it from 0.73 to 0.30.
