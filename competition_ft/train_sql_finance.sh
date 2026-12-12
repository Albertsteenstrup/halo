#!/usr/bin/env bash
# Trains the submitted adapter in three stages on one GPU, from public data only, with W&B off:
#   bash competition_ft/train_sql_finance.sh [SEED] [OUT_DIR] [DATA_DIR]   (defaults: 1001, /tmp/sql-finance-s<SEED>)
# Stage 1: the 036 config (SQL hints of failed tries, rehearsal) with SQL row scales and the confidence gate.
# Stage 2: options spliced into stage 1's own failed SQL answers on unseen real schemas: fresh AdamW, peak 6e-6, linear
#          decay, 32 rows per update, 2 passes.
# Stage 3: TAT-QA rows and 036's SQL rehearsal, answered by the stage-2 model; finance row scales, the confidence gate
#          and the opening-tag mask; the anchor's reference is the stage-2 model merged.
# Row files and the stage-2 and stage-3 rows of SEED come from the dataset repo below (competition_ft/data_gen and
# competition_ft/uncloc wrote them), or from DATA_DIR, a folder with the same file names. The adapter is the last
# checkpoint under OUT_DIR/stage3.
set -euo pipefail
seed="${1:-1001}"; out="${2:-/tmp/sql-finance-s$seed}"; data="${3:-}"
data_repo=AlbertSteenstrup/dualdb-sql-finance-stages
config=competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml
mkdir -p "$out"
[[ -n "$data" ]] || data="$(python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], repo_type="dataset", allow_patterns=["*.npz", f"*_s{sys.argv[2]}.jsonl"]))' "$data_repo" "$seed")"
for file in sql_row_scales.npz finance_row_scales.npz "stage2_rows_s$seed.jsonl" "stage3_rows_s$seed.jsonl"; do
  [[ -f "$data/$file" ]] || { echo "[train_sql_finance] $data has no $file" >&2; exit 1; }
done
last_checkpoint() { ls -d "$1"/checkpoint-* | awk -F'checkpoint-' '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-; }
# Halo takes the dataset from the config file only, so stages 2 and 3 get a copy with their own dataset line.
with_dataset() {
  sed "s|^dataset: .*|dataset: \"$1\"|" "$config" > "$2"
  grep -q "^dataset: \"$1\"$" "$2" || { echo "[train_sql_finance] no dataset line in $config" >&2; exit 1; }
}
train() { torchrun --nproc_per_node=1 competition_ft/uncloc/train_routed.py "$@" --seed="$seed" --report_to=none; }

echo "[train_sql_finance] $(date -u +%T) stage 1"
train drop:0.1 "$data/sql_row_scales.npz" "$config" --output_dir="$out/stage1"
stage1="$(last_checkpoint "$out/stage1")"

echo "[train_sql_finance] $(date -u +%T) stage 2 from $stage1"
with_dataset "$data/stage2_rows_s$seed.jsonl" "$out/stage2.yaml"
train drop:0.1,splice "$data/sql_row_scales.npz" "$out/stage2.yaml" --output_dir="$out/stage2" \
  --start_from="$stage1" --sdpg_beta_warmup_steps=0 --sdpg_beta_decay_steps=0 --learning_rate=6e-6 \
  --lr_scheduler_type=linear --gradient_accumulation_steps=32 --num_train_epochs=2
stage2="$(last_checkpoint "$out/stage2")"

echo "[train_sql_finance] $(date -u +%T) stage 3 from $stage2"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$stage2" --output_dir "$out/stage2-merged"
with_dataset "$data/stage3_rows_s$seed.jsonl" "$out/stage3.yaml"
train drop:0.1,opening "$data/finance_row_scales.npz" "$out/stage3.yaml" --output_dir="$out/stage3" \
  --start_from="$stage2" --reference_model_name_or_path="$out/stage2-merged" --max_length=6144
rm -rf "$out/stage2-merged"
echo "[train_sql_finance] $(date -u +%T) adapter $(last_checkpoint "$out/stage3")"
