#!/usr/bin/env bash
# Trains the submitted model in three stages on one GPU, from public data only, with W&B off:
#   bash competition_ft/train_sql_finance.sh [SEED] [OUT_DIR] [DATA_DIR]   (defaults: 1001, /tmp/sql-finance-s<SEED>)
# Stage 1: the 036 config (SQL hints of failed tries, rehearsal) with SQL row scales and the confidence gate.
# Stage 2: options spliced into stage 1's own failed SQL answers on unseen real schemas: fresh AdamW, peak 6e-6, linear
#          decay, 32 rows per update, 2 passes.
# Stage 3: TAT-QA rows and 036's SQL rehearsal, answered by the stage-2 model, with the confidence gate and the
#          opening-tag mask. The stage-2 model is merged; 2,785,280 random weight entries of its 238 attention and MLP
#          matrices (a rank-1 LoRA's size, drawn from SEED) train from 0 (LiT, arXiv:2611.41224): AdamW, 1e-3 constant,
#          no warm-up, no weight decay, clip 1.0. The anchor's reference is the stage-2 model merged.
# The SQL row file and the stage-2 and stage-3 rows of SEED come from the dataset repo below (competition_ft/data_gen
# and competition_ft/uncloc wrote them), or from DATA_DIR, a folder with the same file names. The model is
# OUT_DIR/model: the stage-2 model merged with the trained entries added. MAX_STEPS set in the environment stops every
# stage after that many updates: a check of the path, not the model.
set -euo pipefail
seed="${1:-1001}"; out="${2:-/tmp/sql-finance-s$seed}"; data="${3:-}"
data_repo=AlbertSteenstrup/dualdb-sql-finance-stages
config=competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml
mkdir -p "$out"
[[ -n "$data" ]] || data="$(python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], repo_type="dataset", allow_patterns=["sql_row_scales.npz", f"*_s{sys.argv[2]}.jsonl"]))' "$data_repo" "$seed")"
for file in sql_row_scales.npz "stage2_rows_s$seed.jsonl" "stage3_rows_s$seed.jsonl"; do
  [[ -f "$data/$file" ]] || { echo "[train_sql_finance] $data has no $file" >&2; exit 1; }
done
last_checkpoint() { ls -d "$1"/checkpoint-* | awk -F'checkpoint-' '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-; }
# Halo takes the dataset from the config file only, so stages 2 and 3 get a copy with their own dataset line.
with_dataset() {
  sed "s|^dataset: .*|dataset: \"$1\"|" "$config" > "$2"
  grep -q "^dataset: \"$1\"$" "$2" || { echo "[train_sql_finance] no dataset line in $config" >&2; exit 1; }
}
train() {
  torchrun --nproc_per_node=1 competition_ft/uncloc/train_routed.py "$@" --seed="$seed" --report_to=none \
    ${MAX_STEPS:+--max_steps=$MAX_STEPS --save_strategy=steps --save_steps=$MAX_STEPS}
}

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
train drop:0.1,opening,lit none "$out/stage3.yaml" --output_dir="$out/stage3" --max_length=6144 \
  --model_name_or_path="$out/stage2-merged" --reference_model_name_or_path="$out/stage2-merged" \
  --learning_rate=1e-3 --lr_scheduler_type=constant --warmup_steps=0 --weight_decay=0 --max_grad_norm=1.0 \
  --lora_dropout=0 --bf16_optimizer=false
stage3="$(last_checkpoint "$out/stage3")"
python -m competition_ft.uncloc.lit export "$out/stage2-merged" "$stage3/lit_coordinates.safetensors" "$out/model"
rm -rf "$out/stage2-merged"
echo "[train_sql_finance] $(date -u +%T) model $out/model"
