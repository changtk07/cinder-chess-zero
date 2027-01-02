#!/bin/bash
# Tests whether a network learns more from games played with the search changes that finish won
# games (`search` in a run's config.json, docs/training.md). It copies one checkpoint of a run
# twice, trains one copy with the old search and one with the new, side by side on the same GPU
# and from the same seed, then plays the two final networks against each other.
#
# The run it starts from is only read, and the copies don't sync. They get the checkpoint and the
# games of the generations before it that training still draws from, but none of the checkpoint's
# own games, so each plays all of those with its own search.
#
# `cinder match` gives both sides the same search, so the matches are played twice, with each
# search, or a network could win only by suiting the search it trained with.
#
# Usage: scripts/search-trial.sh [setup]
#        Does everything that's left to do: copies, trains, then plays the matches. Stop it any
#        time and run it again to continue. `setup` stops once the copies are made.
# Environment: SOURCE (default gdrive:cinder-runs/long; an rclone path or a directory),
#        START (300), GENERATIONS (10), GAMES (512, between the final networks, and half as many
#        for each against the start), PARALLEL (512), BACKEND (cuda-bf16), TRIAL
#        (runs/search-trial)
# Build first with cargo build --release. Needs rclone and python3. Training logs to
# $TRIAL/old.log and $TRIAL/new.log, and the results go to $TRIAL/results.txt.

cd "$(dirname "$0")/.." || exit 1

source=${SOURCE:-gdrive:cinder-runs/long}
start=${START:-300}
generations=${GENERATIONS:-10}
games=${GAMES:-512}
parallel=${PARALLEL:-512}
backend=${BACKEND:-cuda-bf16}
trial=${TRIAL:-runs/search-trial}
end=$((start + generations))
cinder=${CARGO_TARGET_DIR:-target}/release/cinder
[ -x "$cinder" ] || { echo "build it first: cargo build --release" >&2; exit 1; }
# An older build would ignore the search settings and train both copies alike
grep -q twofold_draws "$cinder" || {
  echo "$cinder is from before the search settings; run cargo build --release" >&2
  exit 1
}

checkpoint() { printf 'checkpoints/%05d' "$1"; }

latest() {
  local names
  names=$(ls "$1/checkpoints" | grep -E '^[0-9]+$' | sort | tail -1)
  echo $((10#$names))
}

# Writes the settings in $1 to $2 for the search $3, old or new
write_config() {
  python3 - "$@" <<'PY'
import json, sys
source, target, search = sys.argv[1:]
config = json.load(open(source))
config["sync_to"] = None
# Keeps the network halfway through the trial as well
config["keep_every"] = 5
# Both record the visit counts as they are, as when this trial was run
config["pruned_visits"] = 0
config["value_lambda"] = 1.0
config["mirror"] = False
new = search == "new"
config["search"] = {
    "twofold_draws": new,
    "solve_mates": new,
    "fpu_reduction": 0.0 if new else None,
    "boredom": 0.5 if new else 0.0,
}
json.dump(config, open(target, "w"), indent=2)
PY
}

# Made under a temporary name, so an interrupted copy is never taken for a whole one
if [ ! -d "$trial" ]; then
  echo "Copying checkpoint $start of $source"
  rm -rf "$trial.tmp"
  mkdir -p "$trial.tmp/start"
  rclone copy "$source" "$trial.tmp/start" --include /config.json \
    --include "/$(checkpoint "$start")/**" || exit 1
  for file in config.json "$(checkpoint "$start")/model.mpk" \
              "$(checkpoint "$start")/optimizer.mpk"; do
    [ -s "$trial.tmp/start/$file" ] || { echo "$source has no $file" >&2; exit 1; }
  done
  window=$(python3 -c 'import json, sys
print(json.load(open(sys.argv[1])).get("window_generations", 4))' "$trial.tmp/start/config.json")
  for ((i = start - window + 1; i < start; i++)); do
    [ "$i" -lt 0 ] && continue
    file=$(printf 'samples/%05d.bin' "$i")
    rclone copyto "$source/$file" "$trial.tmp/start/$file" || exit 1
  done
  for search in old new; do
    cp -r "$trial.tmp/start" "$trial.tmp/$search"
    write_config "$trial.tmp/start/config.json" "$trial.tmp/$search/config.json" "$search" || exit 1
  done
  mv "$trial.tmp" "$trial"
fi
echo "The trial is in $trial: old at generation $(latest "$trial/old"), new at $(latest "$trial/new")"
[ "$1" = setup ] && exit

pids=()
trap 'kill "${pids[@]}" 2>/dev/null; wait; echo "Stopped; run it again to continue"; exit 130' INT TERM
for search in old new; do
  left=$((end - $(latest "$trial/$search")))
  [ "$left" -le 0 ] && continue
  echo "Training $left generations with the $search search, logging to $trial/$search.log"
  "$cinder" train "$trial/$search" --generations "$left" --parallel "$parallel" --no-sync \
    --backend "$backend" >> "$trial/$search.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
for search in old new; do
  if [ "$(latest "$trial/$search")" -lt "$end" ]; then
    echo "training with the $search search stopped early; see $trial/$search.log" >&2
    exit 1
  fi
done

# In the matches, generation 0 is the start, 1 the final old network and 2 the final new one. Each
# plays few positions at a time, so all six share the GPU.
echo "Playing the matches, logging to $trial/match-*.log"
pids=()
for search in old new; do
  scratch=$trial/match-$search
  mkdir -p "$scratch/$(checkpoint 0)" "$scratch/$(checkpoint 1)" "$scratch/$(checkpoint 2)"
  cp "$trial/$search/config.json" "$scratch/config.json"
  cp "$trial/start/$(checkpoint "$start")/model.mpk" "$scratch/$(checkpoint 0)/"
  cp "$trial/old/$(checkpoint "$end")/model.mpk" "$scratch/$(checkpoint 1)/"
  cp "$trial/new/$(checkpoint "$end")/model.mpk" "$scratch/$(checkpoint 2)/"
  for pair in "2 1 $games" "2 0 $((games / 2))" "1 0 $((games / 2))"; do
    read -r first second n <<< "$pair"
    "$cinder" match "$scratch" "$first" "$second" --games "$n" --parallel 256 \
      --backend "$backend" > "$scratch-$first-$second.log" 2>&1 &
    pids+=($!)
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" = 1 ]; then
  echo "a match failed, see $trial/match-*.log; run it again to replay them" >&2
  exit 1
fi

for search in old new; do
  echo "Trained with the $search search:"
  awk -F, -v end="$end" 'NR > 1 && $1 < end {
    printf "  generation %d: %2.0f%% drawn, %3.0f plies a game, policy loss %.3f (targets\x27 " \
           "entropy %.3f), value loss %.3f\n", $1, 100 * $5 / $2, $6, $7, $8, $9
  }' "$trial/$search/history.csv"
done > "$trial/results.txt"
for search in old new; do
  echo "Both sides using the $search search (0: start, 1: trained with old, 2: trained with new):"
  grep -h '^Generation' "$trial/match-$search"-{2-1,2-0,1-0}.log | sed 's/^/  /'
done >> "$trial/results.txt"
cat "$trial/results.txt"
echo "Results are in $trial/results.txt"
