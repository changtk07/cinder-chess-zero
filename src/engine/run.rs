//! A training run: generation after generation of self-play and training, kept in one directory so
//! it can stop at any point and continue later, on the same machine or another.
//!
//! - `config.json`: the run's settings, written when it's created. They can be edited between
//!   sessions, except for the network size, which the checkpoints must match.
//! - `checkpoints/NNNNN/`: the network after NNNNN generations of training, with its optimizer
//!   state, at full precision whatever backend wrote it. The latest two are kept whole, and the
//!   networks of generation 0 and every `keep_every`-th generation stay without their optimizer
//!   state, as references to measure progress against with `cinder match`.
//! - `samples/NNNNN.bin`: the games generation NNNNN's network played, in the format described in
//!   `samples.rs`. The file is complete once checkpoint NNNNN + 1 exists, and never changes after.
//! - `values/NNNNN.bin`: what generation NNNNN's network expected of each of those samples' games
//!   before it trained on them, as little-endian f32 win, draw and loss probabilities for the side
//!   to move, in the samples' order. The value's targets blend them in.
//! - `history.csv`: a line per generation trained: its games' results, its training losses, and
//!   how the network it trained did against it.
//!
//! Games keep their slots across generations, so every batch of positions stays full: once a
//! generation has finished its games, the games still going wait while the network trains, and the
//! next generation's network finishes them. A game is recorded under the generation it finished in.
//!
//! Stopping the process at any point leaves the directory usable: games are appended whole, and
//! checkpoints are written under a temporary name and then renamed. Stopping loses the games still
//! going and at most the training of the generation in progress; the generation's finished games
//! are kept, and it plays only the rest when the run continues.

use crate::{
    chess::State,
    engine::{
        mcts::{MctsConfig, SearchOptions},
        model::TransformerModel,
        model::TransformerModelConfig,
        samples::{read_samples, RecordedGame, Sample, SampleWriter},
        self_play::{
            play_match, progress_line, MatchScore, SelfPlay, SelfPlayConfig, SelfPlayStats,
        },
        training::{
            certain, load_model, predict_results, remove_optimizer_state, value_targets, Losses,
            Trainer, WinDrawLoss,
        },
    },
};
use burn::{
    config::Config,
    tensor::backend::{AutodiffBackend, Backend},
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const CONFIG_FILE: &str = "config.json";
const HISTORY_FILE: &str = "history.csv";
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// A run's settings, fixed when it's created.
#[derive(Config, Debug)]
pub(crate) struct RunConfig {
    pub(crate) model: TransformerModelConfig,
    /// Games each generation's network plays before it's trained on them. With a quarter of
    /// moves searched in full, 2,048 games give about as many samples as 512 searched in full.
    #[config(default = 2048)]
    pub(crate) games_per_generation: usize,
    /// Simulations per move in self-play
    #[config(default = 200)]
    pub(crate) n_sims: usize,
    /// Playout cap randomization: the chance each move gets a full search of `n_sims`, which
    /// becomes a training sample, rather than a fast one of `fast_sims` that only keeps the game
    /// going. 1 searches every move in full. For the same GPU time, a quarter made a clearly
    /// stronger network than 1 in a trial (`docs/training.md`).
    #[config(default = 0.25)]
    pub(crate) full_search_share: f64,
    #[config(default = 50)]
    pub(crate) fast_sims: usize,
    /// Taken off every move's visit count in the recorded samples, so moves a search looked at
    /// once and dropped don't become policy targets. It doesn't change how games are played. Taking
    /// off 1 made a stronger network in a trial (`docs/training.md`); 0 records the counts as they
    /// are.
    #[config(default = 1)]
    pub(crate) pruned_visits: usize,
    /// How every search of the run's networks works, in self-play, matches and UCI
    #[config(default = "SearchOptions::new()")]
    pub(crate) search: SearchOptions,
    /// Games still going after this many plies are stopped and count as draws
    #[config(default = 512)]
    pub(crate) max_plies: usize,
    /// Optimizer steps per generation, each on positions drawn at random from the window
    #[config(default = 1000)]
    pub(crate) steps_per_generation: usize,
    /// Positions per optimizer step
    #[config(default = 256)]
    pub(crate) batch_size: usize,
    /// Training draws from the games of this many latest generations. 16 made a stronger network
    /// than 4 late in the long run (`docs/training.md`); early on, such old games are much weaker.
    #[config(default = 4)]
    pub(crate) window_generations: usize,
    /// How much of the value's targets comes from the game's result rather than from what the
    /// network expected at the game's later samples (see `value_targets`). 1 uses only the result,
    /// which the value learned by heart; 0.85 made a much stronger network (`docs/training.md`).
    #[config(default = 0.85)]
    pub(crate) value_lambda: f32,
    /// Mirrors a position left to right half the times training draws it, unless either side may
    /// still castle
    #[config(default = true)]
    pub(crate) mirror: bool,
    #[config(default = 3e-4)]
    pub(crate) learning_rate: f64,
    /// The learning rate rises linearly from zero over the run's first steps
    #[config(default = 500)]
    pub(crate) warmup_steps: usize,
    #[config(default = 1e-4)]
    pub(crate) weight_decay: f32,
    /// Games each newly trained network plays against the one it was trained from, to measure
    /// progress; 0 to skip. Early networks draw nearly all such games, so it's off by default.
    #[config(default = 0)]
    pub(crate) eval_games: usize,
    /// Simulations per move in those games, fewer than in self-play to keep them cheap
    #[config(default = 50)]
    pub(crate) eval_sims: usize,
    /// The network of every this many generations is kept for good, as a reference to measure
    /// later ones against; 0 keeps only generation 0's
    #[config(default = 10)]
    pub(crate) keep_every: usize,
    /// Fixes the initial weights, and with the generation, every game's random choices
    #[config(default = 0)]
    pub(crate) seed: u64,
    /// An rclone path, such as `gdrive:cinder-runs`, to keep a copy of the run under, in a folder
    /// named like its directory, so it can continue on another machine (see `src/sync.rs`)
    pub(crate) sync_to: Option<String>,
}

impl RunConfig {
    /// The run's searches, with `n_sims` simulations a move.
    pub(crate) fn mcts(&self, n_sims: usize) -> MctsConfig {
        MctsConfig::new()
            .with_n_sims(n_sims)
            .with_options(self.search.clone())
    }
}

pub(crate) struct Run {
    dir: PathBuf,
    pub(crate) config: RunConfig,
}

impl Run {
    /// Whether `dir` holds a run.
    pub(crate) fn exists(dir: &Path) -> bool {
        dir.join(CONFIG_FILE).exists()
    }

    /// Starts a run in `dir`, with untrained weights from the seed as generation 0.
    pub(crate) fn create<B: AutodiffBackend>(
        dir: &Path,
        config: RunConfig,
        device: &B::Device,
    ) -> io::Result<Self> {
        if Self::exists(dir) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} already holds a run", dir.display()),
            ));
        }
        fs::create_dir_all(dir)?;

        B::seed(device, config.seed);
        let trainer = Trainer::<B>::new(config.model.init(device), config.weight_decay, device);
        let run = Self {
            dir: dir.to_path_buf(),
            config,
        };
        run.save_checkpoint(&trainer, 0)?;
        // Written last, so a run that failed to start can be started again
        run.config.save(dir.join(CONFIG_FILE))?;
        Ok(run)
    }

    /// Opens the run in `dir`. Settings added since its `config.json` was written take their
    /// defaults.
    pub(crate) fn open(dir: &Path) -> io::Result<Self> {
        let invalid = |error: serde_json::Error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("can't read {CONFIG_FILE}: {error}"),
            )
        };
        let saved =
            serde_json::from_str(&fs::read_to_string(dir.join(CONFIG_FILE))?).map_err(invalid)?;
        let defaults = RunConfig::new(TransformerModelConfig::new());
        let mut config = serde_json::to_value(&defaults).map_err(invalid)?;
        overlay(&mut config, saved);

        Ok(Self {
            dir: dir.to_path_buf(),
            config: serde_json::from_value(config).map_err(invalid)?,
        })
    }

    /// The generation of the latest checkpoint, whose network plays next.
    pub(crate) fn latest_generation(&self) -> io::Result<usize> {
        latest_checkpoint(self.checkpoint_names()?.iter().map(String::as_str))
            .ok_or_else(|| io::Error::other("the run has no checkpoints"))
    }

    // The latest generation up to `generation` whose network is still kept. It hasn't trained on
    // `generation`'s games.
    fn kept_generation_up_to(&self, generation: usize) -> io::Result<Option<usize>> {
        let names = self.checkpoint_names()?;
        let kept = names.iter().filter_map(|name| name.parse().ok());
        Ok(kept.filter(|&kept: &usize| kept <= generation).max())
    }

    fn checkpoint_names(&self) -> io::Result<Vec<String>> {
        fs::read_dir(self.dir.join("checkpoints"))?
            .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
            .collect()
    }

    /// Loads generation `generation`'s network, if its checkpoint is still kept.
    pub(crate) fn load_network<B: Backend>(
        &self,
        generation: usize,
        device: &B::Device,
    ) -> io::Result<TransformerModel<B>> {
        load_model::<B>(&self.config.model, &self.checkpoint_dir(generation), device).map_err(
            |error| {
                io::Error::other(format!(
                    "can't load generation {generation}'s checkpoint: {error:?}"
                ))
            },
        )
    }

    fn checkpoint_dir(&self, generation: usize) -> PathBuf {
        self.dir
            .join("checkpoints")
            .join(format!("{generation:05}"))
    }

    fn samples_path(&self, generation: usize) -> PathBuf {
        self.dir.join("samples").join(samples_file_name(generation))
    }

    fn values_path(&self, generation: usize) -> PathBuf {
        self.dir.join("values").join(format!("{generation:05}.bin"))
    }

    // Writes the checkpoint under a temporary name and renames it, so a checkpoint either exists
    // whole or not at all. Then deletes older checkpoints but the latest two, keeping the networks
    // of reference generations without the optimizer state they no longer need.
    fn save_checkpoint<B: AutodiffBackend>(
        &self,
        trainer: &Trainer<B>,
        generation: usize,
    ) -> io::Result<()> {
        let dir = self.checkpoint_dir(generation);
        let temporary = dir.with_extension("tmp");
        if temporary.exists() {
            fs::remove_dir_all(&temporary)?;
        }
        fs::create_dir_all(&temporary)?;
        trainer
            .save(&temporary)
            .map_err(|error| io::Error::other(format!("can't save checkpoint: {error:?}")))?;
        fs::rename(&temporary, &dir)?;

        let keep_every = self.config.keep_every;
        for old in 0..generation.saturating_sub(1) {
            let dir = self.checkpoint_dir(old);
            if !dir.exists() {
                continue;
            }
            if old == 0 || (keep_every > 0 && old.is_multiple_of(keep_every)) {
                remove_optimizer_state(&dir)?;
            } else {
                fs::remove_dir_all(dir)?;
            }
        }
        Ok(())
    }
}

/// The latest generation among the names in a run's `checkpoints` directory. The temporary
/// directories of interrupted saves don't count.
pub(crate) fn latest_checkpoint<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<usize> {
    names.into_iter().filter_map(|name| name.parse().ok()).max()
}

/// The name of a generation's file in a run's `samples` directory.
pub(crate) fn samples_file_name(generation: usize) -> String {
    format!("{generation:05}.bin")
}

// Replaces `defaults`' values with those in `saved`, object by object, keeping defaults that
// `saved` lacks
fn overlay(defaults: &mut serde_json::Value, saved: serde_json::Value) {
    match (defaults, saved) {
        (serde_json::Value::Object(defaults), serde_json::Value::Object(saved)) => {
            for (key, value) in saved {
                match defaults.get_mut(&key) {
                    Some(default) => overlay(default, value),
                    None => {
                        defaults.insert(key, value);
                    }
                }
            }
        }
        (default, saved) => *default = saved,
    }
}

/// Plays and trains `n_generations` generations, or until stopped if `None`: each generation's
/// network plays its games on backend `P`, then trains on backend `T`, which should be full
/// precision, to become the next generation. `n_parallel` sets how many games play at once.
/// `on_checkpoint` gets each new generation once its checkpoint and history line are written.
pub(crate) fn train<P: Backend, T: AutodiffBackend>(
    run: &Run,
    n_parallel: usize,
    n_generations: Option<usize>,
    play_device: &P::Device,
    train_device: &T::Device,
    mut on_checkpoint: impl FnMut(usize),
) -> io::Result<()> {
    let config = &run.config;
    let first = run.latest_generation()?;
    let end = n_generations.map(|n| first + n);

    // The games already played count towards the seed, so a resumed generation plays new games
    let n_played = count_games(&run.samples_path(first))?;
    let seed = derive_seed(config.seed, &[SELF_PLAY, first as u64, n_played as u64]);
    let mut games = SelfPlay::new(
        &config.mcts(config.n_sims),
        &SelfPlayConfig::new()
            .with_n_parallel(n_parallel)
            .with_n_games(usize::MAX)
            .with_max_plies(config.max_plies)
            .with_full_search_share(config.full_search_share)
            .with_fast_sims(config.fast_sims)
            .with_pruned_visits(config.pruned_visits)
            .with_seed(seed),
    );

    let mut generation = first;
    while end.is_none_or(|end| generation < end) {
        play_generation::<P>(run, generation, &mut games, play_device)?;
        let mut summary = train_generation::<T>(run, generation, train_device)?;
        if config.eval_games > 0 {
            summary.eval = Some(evaluate::<P>(run, generation + 1, n_parallel, play_device)?);
        }
        append_history(run, &summary)?;
        generation += 1;
        on_checkpoint(generation);
    }

    Ok(())
}

// Plays with `generation`'s network until it has finished its share of games, appending each to
// its sample file. The last step can finish a few more.
fn play_generation<P: Backend>(
    run: &Run,
    generation: usize,
    games: &mut SelfPlay,
    device: &P::Device,
) -> io::Result<()> {
    let config = &run.config;
    let path = run.samples_path(generation);
    let n_played = count_games(&path)?;
    let n_games = config.games_per_generation.saturating_sub(n_played);
    if n_games == 0 {
        return Ok(());
    }

    let searches = if config.full_search_share >= 1.0 {
        format!("{} simulations per move", config.n_sims)
    } else {
        format!(
            "{:.0}% of moves searched at {} simulations and the rest at {}",
            config.full_search_share * 100.0,
            config.n_sims,
            config.fast_sims
        )
    };
    println!(
        "\nGeneration {generation}: playing {n_games} games, {searches}{}",
        if n_played > 0 {
            format!(" ({n_played} already played)")
        } else {
            String::new()
        }
    );
    let model = run.load_network::<P>(generation, device)?;
    let mut writer = SampleWriter::open(&path)?;

    let mut previous = SelfPlayStats::default();
    let stats = games.play(
        &model,
        n_games,
        device,
        |record, samples| {
            let game = RecordedGame {
                generation: generation as u32,
                white_result: record.result.for_white(),
                plies: u16::try_from(record.plies).expect("games are shorter than 65,536 plies"),
                samples,
            };
            writer.write_game(&game).expect("writing samples");
        },
        |stats| {
            println!("{}", progress_line(stats, &previous));
            previous = stats.clone();
        },
    );
    println!(
        "Played: {}",
        progress_line(&stats, &SelfPlayStats::default())
    );
    Ok(())
}

/// What a generation played and how its training went, for `history.csv`.
struct GenerationSummary {
    generation: usize,
    games: GameCounts,
    losses: Losses,
    /// The entropy of the window's results: the value loss of predicting the same win, draw and
    /// loss shares for every position, which the network has to beat by telling positions apart
    result_entropy: f32,
    /// The trained network's score against the one it was trained from
    eval: Option<MatchScore>,
}

#[derive(Default)]
struct GameCounts {
    white_wins: usize,
    black_wins: usize,
    draws: usize,
    plies: usize,
}

impl GameCounts {
    fn total(&self) -> usize {
        self.white_wins + self.black_wins + self.draws
    }
}

// What a network that hadn't trained on `generation`'s games expects of each of their samples: the
// network that played them, or if it's gone and didn't leave its predictions, as in a run from
// before they were kept, the latest one before it. `None` if the run keeps none that early.
fn predictions<B: Backend>(
    run: &Run,
    generation: usize,
    samples: &[&Sample],
    device: &B::Device,
) -> io::Result<Option<Vec<WinDrawLoss>>> {
    let path = run.values_path(generation);
    let Some(predictor) = run.kept_generation_up_to(generation)? else {
        return read_predictions(&path, samples.len());
    };
    // While the network is there it predicts afresh, as the generation may have gained games
    if predictor < generation {
        if let Some(predictions) = read_predictions(&path, samples.len())? {
            return Ok(Some(predictions));
        }
        println!(
            "Predicting generation {generation}'s results with generation {predictor}'s network"
        );
    }

    let model = run.load_network::<B>(predictor, device)?;
    let predictions = predict_results(&model, samples, device);
    let bytes: Vec<u8> = predictions
        .as_flattened()
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    fs::create_dir_all(run.dir.join("values"))?;
    fs::write(path, bytes)?;
    Ok(Some(predictions))
}

// The predictions saved for a generation's samples, or `None` if there are none, or not one for
// each, as when the process was stopped while writing them
fn read_predictions(path: &Path, n_samples: usize) -> io::Result<Option<Vec<WinDrawLoss>>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if bytes.len() != n_samples * size_of::<WinDrawLoss>() {
        return Ok(None);
    }
    let numbers: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&number| f32::from_le_bytes(number))
        .collect();
    Ok(Some(numbers.as_chunks::<3>().0.to_vec()))
}

// Trains `generation`'s network on the window's games, saving the result as the next generation
fn train_generation<T: AutodiffBackend>(
    run: &Run,
    generation: usize,
    device: &T::Device,
) -> io::Result<GenerationSummary> {
    let config = &run.config;
    let mut samples = vec![];
    let mut targets = vec![];
    let mut games = GameCounts::default();
    let window = (generation + 1).saturating_sub(config.window_generations)..=generation;
    for window_generation in window.clone() {
        let path = run.samples_path(window_generation);
        if !path.exists() {
            continue;
        }
        let recorded = read_samples(&path)?.games;
        let recorded_samples: Vec<&Sample> = recorded.iter().flat_map(|g| &g.samples).collect();
        let predictions = if config.value_lambda < 1.0 {
            predictions::<T::InnerBackend>(run, window_generation, &recorded_samples, device)?
        } else {
            None
        };
        if let Some(predictions) = predictions
            .as_ref()
            .filter(|_| window_generation == generation)
        {
            println!(
                "Generation {generation}: value loss {:.3} on its own games before training on them",
                result_loss(&recorded_samples, predictions)
            );
        }

        let mut rest = predictions.as_deref();
        for game in recorded {
            if window_generation == generation {
                count_game(&mut games, &game);
            }
            targets.extend(match &mut rest {
                Some(rest) => {
                    let predictions = rest.split_off(..game.samples.len()).expect("one a sample");
                    value_targets(&game.samples, predictions, config.value_lambda)
                }
                None => game.samples.iter().map(|s| certain(s.result)).collect(),
            });
            samples.extend(game.samples);
        }
    }
    if samples.is_empty() {
        return Err(io::Error::other("no games to train on"));
    }

    println!(
        "Generation {generation}: training {} steps on {} positions from generations {}-{}",
        config.steps_per_generation,
        samples.len(),
        window.start(),
        window.end()
    );
    let mut trainer = Trainer::<T>::load(
        &config.model,
        config.weight_decay,
        &run.checkpoint_dir(generation),
        device,
    )
    .map_err(|error| io::Error::other(format!("can't load checkpoint: {error:?}")))?;

    let seeded =
        |stream| StdRng::seed_from_u64(derive_seed(config.seed, &[stream, generation as u64]));
    let mut rng = seeded(TRAINING);
    let mut mirror_rng = seeded(MIRRORING);
    let first_step = generation * config.steps_per_generation;
    let mut losses = Vec::with_capacity(config.steps_per_generation);
    let start = Instant::now();
    let mut last_report = (start, 0);

    for step in 0..config.steps_per_generation {
        let drawn: Vec<usize> = (0..config.batch_size)
            .map(|_| rng.random_range(0..samples.len()))
            .collect();
        let mirrored: Vec<Option<Sample>> = drawn
            .iter()
            .map(|&i| {
                if config.mirror && mirror_rng.random() {
                    samples[i].mirrored()
                } else {
                    None
                }
            })
            .collect();
        let batch: Vec<&Sample> = drawn
            .iter()
            .zip(&mirrored)
            .map(|(&i, mirrored)| mirrored.as_ref().unwrap_or(&samples[i]))
            .collect();
        let batch_targets: Vec<WinDrawLoss> = drawn.iter().map(|&i| targets[i]).collect();
        let warmup = (first_step + step + 1) as f64 / config.warmup_steps.max(1) as f64;
        let learning_rate = config.learning_rate * warmup.min(1.0);
        losses.push(trainer.step(&batch, &batch_targets, learning_rate));

        let (report_time, report_step) = last_report;
        if report_time.elapsed() >= PROGRESS_INTERVAL || step + 1 == config.steps_per_generation {
            let recent = Losses::mean(&losses[report_step..]);
            println!(
                "{:>5.0}s  step {:>5}/{}  {}  {:.1} steps/s",
                start.elapsed().as_secs_f64(),
                step + 1,
                config.steps_per_generation,
                describe(&recent),
                (step + 1 - report_step) as f64 / report_time.elapsed().as_secs_f64(),
            );
            last_report = (Instant::now(), step + 1);
        }
    }

    run.save_checkpoint(&trainer, generation + 1)?;
    let result_entropy = [1, 0, -1]
        .map(|result| {
            let share = samples
                .iter()
                .filter(|sample| sample.result == result)
                .count() as f32
                / samples.len() as f32;
            if share > 0.0 {
                -share * share.ln()
            } else {
                0.0
            }
        })
        .iter()
        .sum();
    Ok(GenerationSummary {
        generation,
        games,
        losses: Losses::mean(&losses),
        result_entropy,
        eval: None,
    })
}

// The mean cross-entropy of `predictions` against the samples' results
fn result_loss(samples: &[&Sample], predictions: &[WinDrawLoss]) -> f32 {
    let losses = samples.iter().zip(predictions).map(|(sample, predicted)| {
        let right = predicted[(1 - sample.result) as usize];
        -right.max(f32::MIN_POSITIVE).ln()
    });
    losses.sum::<f32>() / samples.len().max(1) as f32
}

/// Sampling plies in evaluation games: enough for games to differ, few enough for both networks
/// to play their best moves after the opening
pub(crate) const EVAL_SAMPLING_PLIES: usize = 8;

/// Plays `games` games between generations `first` and `second`, without root noise, returning the
/// first's score. With `openings`, the games start from those instead of sampling their first
/// moves.
pub(crate) fn play_generations<P: Backend>(
    run: &Run,
    [first, second]: [usize; 2],
    games: usize,
    n_sims: usize,
    n_parallel: usize,
    openings: &[State],
    device: &P::Device,
) -> io::Result<MatchScore> {
    let sampling_plies = if openings.is_empty() {
        EVAL_SAMPLING_PLIES
    } else {
        0
    };
    let networks = [
        run.load_network::<P>(first, device)?,
        run.load_network::<P>(second, device)?,
    ];
    let config = SelfPlayConfig::new()
        .with_n_parallel(n_parallel)
        .with_n_games(games)
        .with_max_plies(run.config.max_plies)
        .with_sampling_plies(sampling_plies)
        .with_noise_fraction(0.0)
        .with_seed(derive_seed(
            run.config.seed,
            &[EVALUATION, first as u64, second as u64],
        ));
    Ok(play_match(
        [&networks[0], &networks[1]],
        &run.config.mcts(n_sims),
        &config,
        openings,
        device,
    ))
}

// Plays the newly trained `generation` against the one before it
fn evaluate<P: Backend>(
    run: &Run,
    generation: usize,
    n_parallel: usize,
    device: &P::Device,
) -> io::Result<MatchScore> {
    let config = &run.config;
    let start = Instant::now();
    let score = play_generations::<P>(
        run,
        [generation, generation - 1],
        config.eval_games,
        config.eval_sims,
        n_parallel.min(config.eval_games),
        &[],
        device,
    )?;
    println!(
        "Generation {generation} against {}: {} wins, {} draws ({} at the ply limit), {} losses \
         at {} simulations per move, {:+.0} Elo; {:.0} plies on average, in {:.0}s",
        generation - 1,
        score.wins,
        score.draws,
        score.stopped,
        score.losses,
        config.eval_sims,
        score.elo(),
        score.average_plies(),
        start.elapsed().as_secs_f64()
    );
    Ok(score)
}

fn describe(losses: &Losses) -> String {
    format!(
        "policy loss {:.3} (targets' entropy {:.3}), value loss {:.3}",
        losses.policy, losses.target_entropy, losses.value
    )
}

fn count_games(path: &Path) -> io::Result<usize> {
    if path.exists() {
        Ok(read_samples(path)?.games.len())
    } else {
        Ok(0)
    }
}

fn count_game(counts: &mut GameCounts, game: &RecordedGame) {
    match game.white_result {
        1 => counts.white_wins += 1,
        -1 => counts.black_wins += 1,
        _ => counts.draws += 1,
    }
    counts.plies += game.plies as usize;
}

fn append_history(run: &Run, summary: &GenerationSummary) -> io::Result<()> {
    let path = run.dir.join(HISTORY_FILE);
    // Each line goes in a single write, so a copy taken meanwhile holds whole lines
    let mut lines = String::new();
    if !path.exists() {
        lines.push_str(
            "generation,games,white_wins,black_wins,draws,average_plies,\
             policy_loss,target_entropy,value_loss,result_entropy,\
             eval_wins,eval_draws,eval_losses,eval_elo\n",
        );
    }

    let GenerationSummary {
        generation,
        games,
        losses,
        result_entropy,
        eval,
    } = summary;
    let average_plies = games.plies as f64 / games.total().max(1) as f64;
    let eval = eval.map_or(",,,".to_string(), |score| {
        format!(
            "{},{},{},{:.0}",
            score.wins,
            score.draws,
            score.losses,
            score.elo()
        )
    });
    lines.push_str(&format!(
        "{generation},{},{},{},{},{average_plies:.1},{:.4},{:.4},{:.4},{result_entropy:.4},{eval}\n",
        games.total(),
        games.white_wins,
        games.black_wins,
        games.draws,
        losses.policy,
        losses.target_entropy,
        losses.value,
    ));
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(lines.as_bytes())?;

    println!(
        "Generation {generation} done: {} white wins, {} black wins, {} draws, {average_plies:.0} \
         plies on average; {}, results' entropy {result_entropy:.3}",
        games.white_wins,
        games.black_wins,
        games.draws,
        describe(losses)
    );
    Ok(())
}

// Streams of random numbers the seed is split into
const SELF_PLAY: u64 = 0;
const TRAINING: u64 = 1;
const EVALUATION: u64 = 2;
const MIRRORING: u64 = 3;

// A seed for one part of the run, mixing in `parts` with SplitMix64's finalizer, so that no two
// generations or parts share a stream
fn derive_seed(seed: u64, parts: &[u64]) -> u64 {
    parts.iter().fold(seed, |hash, &part| {
        let mut z = (hash ^ part).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{model::tiny_model_config, samples::read_samples};
    use burn::backend::{Autodiff, NdArray};

    type T = Autodiff<NdArray>;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cinder-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn tiny_config() -> RunConfig {
        RunConfig::new(tiny_model_config())
            .with_games_per_generation(3)
            .with_n_sims(4)
            .with_fast_sims(2)
            .with_max_plies(30)
            .with_steps_per_generation(2)
            .with_batch_size(8)
            .with_window_generations(2)
            .with_warmup_steps(1)
            .with_eval_games(2)
            .with_eval_sims(4)
            .with_keep_every(5)
    }

    // Trains `n` generations, checking each is reported once its checkpoint exists
    fn train_generations(run: &Run, n: usize) {
        let device = Default::default();
        let first = run.latest_generation().unwrap();
        let mut reported = vec![];
        train::<NdArray, T>(run, 2, Some(n), &device, &device, |generation| {
            assert_eq!(run.latest_generation().unwrap(), generation);
            reported.push(generation);
        })
        .unwrap();
        assert_eq!(reported, (first + 1..=first + n).collect::<Vec<_>>());
    }

    fn checkpoints(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir.join("checkpoints"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    // At least the generation's 3 games, all recorded as its own; the last step can finish more
    fn assert_generation(path: &Path, generation: u32) {
        let games = read_samples(path).unwrap().games;
        assert!(games.len() >= 3, "{} games", games.len());
        assert!(games.iter().all(|game| game.generation == generation));
    }

    #[test]
    fn a_run_continues_after_stopping() {
        let dir = temp_dir("run");
        let run = Run::create::<T>(&dir, tiny_config(), &Default::default()).unwrap();
        assert_eq!(checkpoints(&dir), ["00000"]);
        train_generations(&run, 1);

        assert_eq!(checkpoints(&dir), ["00000", "00001"]);
        assert_generation(&dir.join("samples/00000.bin"), 0);

        // As if started again later, maybe on another machine
        let run = Run::open(&dir).unwrap();
        assert_eq!(run.latest_generation().unwrap(), 1);
        train_generations(&run, 2);

        // Generation 0 stays as a reference, without the optimizer state it no longer needs
        assert_eq!(checkpoints(&dir), ["00000", "00002", "00003"]);
        let reference: Vec<_> = fs::read_dir(dir.join("checkpoints/00000"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(reference, ["model.mpk"]);
        assert!(run.load_network::<NdArray>(0, &Default::default()).is_ok());
        // Each generation's network left its predictions for the games it played
        for generation in 0..3 {
            let games = read_samples(&run.samples_path(generation)).unwrap().games;
            let n_samples = games.iter().map(|game| game.samples.len()).sum();
            let path = run.values_path(generation);
            let predictions = read_predictions(&path, n_samples).unwrap().unwrap();
            assert!(predictions
                .iter()
                .all(|p| (p.iter().sum::<f32>() - 1.0).abs() < 1e-5));
            // and a file without one for each sample isn't used
            assert!(read_predictions(&path, n_samples + 1).unwrap().is_none());
        }
        assert_generation(&dir.join("samples/00001.bin"), 1);
        assert_generation(&dir.join("samples/00002.bin"), 2);
        let history = fs::read_to_string(dir.join(HISTORY_FILE)).unwrap();
        let lines: Vec<&str> = history.lines().collect();
        assert_eq!(lines.len(), 4);
        for (generation, line) in lines[1..].iter().enumerate() {
            assert!(line.starts_with(&format!("{generation},")), "{line}");
            // Each generation's evaluation played its 2 games
            let eval: Vec<usize> = line
                .split(',')
                .skip(10)
                .take(3)
                .map(|n| n.parse().unwrap())
                .collect();
            assert_eq!(eval.iter().sum::<usize>(), 2, "{line}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_interrupted_generation_plays_only_its_missing_games() {
        let dir = temp_dir("interrupted");
        let run = Run::create::<T>(&dir, tiny_config(), &Default::default()).unwrap();

        // As if stopped during generation 0's second game: one game, then part of another
        let path = run.samples_path(0);
        let start = crate::chess::State::new();
        let game = RecordedGame {
            generation: 0,
            white_result: 0,
            plies: 1,
            samples: vec![Sample {
                fen: start.to_fen(),
                visits: start.generate_moves().iter().map(|&mv| (mv, 1)).collect(),
                result: 0,
            }],
        };
        let mut writer = SampleWriter::open(&path).unwrap();
        writer.write_game(&game).unwrap();
        writer.write_game(&game).unwrap();
        let len = fs::metadata(&path).unwrap().len();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 2)
            .unwrap();
        // and while a checkpoint was being written
        fs::create_dir_all(dir.join("checkpoints/00001.tmp")).unwrap();
        assert_eq!(run.latest_generation().unwrap(), 0);

        train_generations(&run, 1);

        let file = read_samples(&path).unwrap();
        assert!(file.games.len() >= 3);
        assert_eq!(file.games[0], game);
        assert_eq!(file.truncated_bytes, 0);
        assert_eq!(checkpoints(&dir), ["00000", "00001"]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn predictions_come_from_a_network_that_has_not_trained_on_the_games() {
        let dir = temp_dir("predictions");
        let run = Run::create::<T>(&dir, tiny_config(), &Default::default()).unwrap();
        train_generations(&run, 3);
        assert_eq!(checkpoints(&dir), ["00000", "00002", "00003"]);
        let games = read_samples(&run.samples_path(1)).unwrap().games;
        let samples: Vec<&Sample> = games.iter().flat_map(|game| &game.samples).collect();
        let predict = || predictions::<NdArray>(&run, 1, &samples, &Default::default()).unwrap();
        let with_network = |generation| {
            let model = run.load_network::<NdArray>(generation, &Default::default());
            predict_results(&model.unwrap(), &samples, &Default::default())
        };

        // Generation 1's network is gone, but left its predictions
        let saved = predict().unwrap();
        assert_ne!(saved, with_network(0));
        // Without them, generation 0's network stands in, since 2 and 3 trained on these games
        fs::remove_file(run.values_path(1)).unwrap();
        assert_eq!(predict().unwrap(), with_network(0));
        assert!(run.values_path(1).exists());
        // and with no network from before them there's nothing to blend in
        fs::remove_file(run.values_path(1)).unwrap();
        fs::remove_dir_all(run.checkpoint_dir(0)).unwrap();
        assert!(predict().is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn training_on_bare_results_needs_no_predictions() {
        let dir = temp_dir("results");
        let config = tiny_config().with_value_lambda(1.0).with_mirror(false);
        let run = Run::create::<T>(&dir, config, &Default::default()).unwrap();
        train_generations(&run, 1);
        assert!(!dir.join("values").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn games_are_counted_from_their_records_not_their_samples() {
        let mut counts = GameCounts::default();
        // With searches in full only by chance, a game may have no samples, or start with black's
        let no_samples = RecordedGame {
            generation: 0,
            white_result: -1,
            plies: 30,
            samples: vec![],
        };
        let after_e4 = crate::chess::State::from_fen(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        );
        let black_sample = RecordedGame {
            generation: 0,
            white_result: 1,
            plies: 20,
            samples: vec![Sample {
                fen: after_e4.to_fen(),
                visits: after_e4
                    .generate_moves()
                    .iter()
                    .map(|&mv| (mv, 1))
                    .collect(),
                result: -1,
            }],
        };
        count_game(&mut counts, &no_samples);
        count_game(&mut counts, &black_sample);

        assert_eq!(counts.white_wins, 1);
        assert_eq!(counts.black_wins, 1);
        assert_eq!(counts.draws, 0);
        assert_eq!(counts.plies, 50);
    }

    #[test]
    fn settings_missing_from_an_older_config_take_their_defaults() {
        let dir = temp_dir("older");
        Run::create::<T>(&dir, tiny_config().with_eval_games(5), &Default::default()).unwrap();
        let path = dir.join(CONFIG_FILE);
        let mut saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        // As if written before these settings existed
        saved.as_object_mut().unwrap().remove("eval_sims");
        saved.as_object_mut().unwrap().remove("pruned_visits");
        saved.as_object_mut().unwrap().remove("value_lambda");
        saved.as_object_mut().unwrap().remove("mirror");
        saved["search"] = serde_json::json!({ "fpu_reduction": null, "boredom": 0.5 });
        saved["model"]
            .as_object_mut()
            .unwrap()
            .remove("attention_dropout");
        fs::write(&path, saved.to_string()).unwrap();

        let config = Run::open(&dir).unwrap().config;
        assert_eq!(
            config.eval_sims,
            RunConfig::new(tiny_model_config()).eval_sims
        );
        assert_eq!(config.eval_games, 5);
        assert_eq!(config.pruned_visits, 1);
        assert_eq!(config.value_lambda, 0.85);
        assert!(config.mirror);
        assert_eq!(config.model.n_blocks, 1);
        assert_eq!(config.search.fpu_reduction, None);
        assert_eq!(config.search.boredom, 0.5);
        assert!(config.search.solve_mates && config.search.twofold_draws);

        // As runs created before the search had options, which take all but boredom on
        saved.as_object_mut().unwrap().remove("search");
        fs::write(&path, saved.to_string()).unwrap();
        let search = Run::open(&dir).unwrap().config.search;
        assert_eq!(search.fpu_reduction, Some(0.0));
        assert_eq!(search.boredom, 0.0);
        assert!(search.solve_mates && search.twofold_draws);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_run_is_not_created_twice() {
        let dir = temp_dir("twice");
        Run::create::<T>(&dir, tiny_config(), &Default::default()).unwrap();
        assert!(Run::create::<T>(&dir, tiny_config(), &Default::default()).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn seeds_differ_by_every_part() {
        let seeds = [
            derive_seed(0, &[SELF_PLAY, 0, 0]),
            derive_seed(0, &[SELF_PLAY, 0, 1]),
            derive_seed(0, &[SELF_PLAY, 1, 0]),
            derive_seed(0, &[TRAINING, 0]),
            derive_seed(1, &[SELF_PLAY, 0, 0]),
        ];
        for (i, a) in seeds.iter().enumerate() {
            for b in &seeds[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
