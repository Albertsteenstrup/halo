"""Run Halo's self-distillation script with uncertainty-weighted tokens and uncertainty-scaled weight rows (052).

    torchrun --nproc_per_node=1 competition_ft/uncloc/train_routed.py LOSS_PARTS ROWS_NPZ CONFIG [Halo overrides]
LOSS_PARTS: parts joined by commas. A number is the share of each token's weight that comes from its uncertainty, 0
for plain token means. `drop:0.1` drops the tenth of the responses on which the hint teacher is least confident.
`length:0.5` weights a response by the square root of its length. `own:0.1` gives rows that hold the model's own
failed answer (`competition_ft/data_gen/build_own_rollout_rows.py`) their loss, with inverse temperature 0.1.
`splice` trains rows that end in a spliced option (`competition_ft/uncloc/splice.py`) on the option's tokens only.
`opening` trains a response that opens with the answer tag on the answer, not on the tag.
`lit` trains a random sparse set of base weight entries (`competition_ft/uncloc/lit.py`, drawn from the run's seed) and
keeps the LoRA at zero and frozen; the row file is then `none`, and no start adapter is given.
ROWS_NPZ: the row file of `python -m competition_ft.uncloc.localize`, or `none` for unscaled rows; `FILE@rms` scales
the rows to a root mean square of 1 in place of a mean of 1, which keeps the size of the whole update;
`FILE@mean@matrix` gives every row the mean scale of its matrix and `FILE@mean@within` only the scale within its
matrix. `--start_from=CHECKPOINT` among the overrides starts from a trained adapter; `--start_from_plain=CHECKPOINT`
from one that no row scales trained, such as an exported 059 adapter. Single GPU.
"""

import sys
from pathlib import Path

import torch

_HALO_PRIVATE = Path(__file__).resolve().parents[2]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.uncloc import lit, routed  # noqa: E402
from halo.model_loading.tokenizer_setup import resolve_tokenizer  # noqa: E402
from halo.trainers.distillation import self_distillation  # noqa: E402
from scripts.training.distillation import self_distill  # noqa: E402


def main() -> None:
    parts, rows_npz = routed.loss_parts(sys.argv.pop(1)), sys.argv.pop(1)
    starts = [arg for arg in sys.argv if arg.startswith(("--start_from=", "--start_from_plain="))]
    sys.argv = [arg for arg in sys.argv if arg not in starts]
    if len(starts) > 1:
        raise ValueError(f"one start adapter, got {starts}")
    start_from = Path(starts[0].split("=", 1)[1]) if starts else None
    plain = bool(starts) and starts[0].startswith("--start_from_plain=")
    drop, token_share = parts.get("drop", 0.0), parts.get("tokens", 0.0)
    if drop and token_share:
        raise ValueError("the token weights and the confidence gate are not run together")
    if "own" in parts and "splice" in parts:
        raise ValueError("own-rollout rows and option rows are not run together: each reads its own mark")
    if "lit" in parts and (rows_npz != "none" or starts):
        raise ValueError(
            "`lit` trains base weight entries with the LoRA at zero: give the row file `none` and no start"
        )
    run_trainer = self_distill.run_trainer

    def run_routed(trainer, *args, **kwargs):
        own = None
        if "own" in parts:
            tokenizer = resolve_tokenizer(trainer.processing_class)
            own = routed.install_own_rollouts(self_distillation, trainer, tokenizer, parts["own"])
        weights = routed.install_token_weights(self_distillation, trainer, token_share) if token_share else None
        gate = routed.install_confidence_gate(self_distillation, trainer, drop) if drop else None
        length = (
            routed.install_length_weight(self_distillation, trainer, parts["length"]) if "length" in parts else None
        )
        if own is not None:
            routed.install_own_rollout_marks(self_distillation, own)
        opening = None
        if "opening" in parts:
            opening = routed.install_opening_tags(
                self_distillation, trainer, resolve_tokenizer(trainer.processing_class)
            )
        option_rows = None
        if "splice" in parts:
            option_rows = routed.install_option_rows(
                self_distillation, trainer, resolve_tokenizer(trainer.processing_class)
            )
        coordinates = None
        if "lit" in parts:
            coordinates = lit.install_coordinates(trainer.model, trainer.args.seed)
            trainer.add_callback(lit.SaveCoordinates(coordinates, trainer.args.seed))
            entries = sum(len(index) for index in coordinates.indices.values())
            sys.stderr.write(
                f"[train_routed] lit: {entries} entries of {len(coordinates.values)} matrices train from seed "
                f"{trainer.args.seed}; their LoRA layers are frozen at zero\n"
            )
        scales = scaled_runs = None
        if rows_npz != "none":
            path, *options = rows_npz.split("@")
            unit, level = (options + ["mean", "row"][len(options) :])[:2]
            scales = routed.load_row_scales(Path(path), trainer.model, unit, level)
            scaled_runs = routed.install_row_scales(trainer.model, scales)
            every = [value for values in scales.values() for value in (values.min(), values.max())]
            sys.stderr.write(
                f"[train_routed] row scales on {len(scales)} matrices, {min(every):.3g} to {max(every):.3g}\n"
            )
        if start_from is not None:
            loaded = routed.load_adapter(trainer.model, start_from, scales, plain)
            sys.stderr.write(f"[train_routed] started from the {loaded} adapter matrices of {start_from}\n")
        result = run_trainer(trainer, *args, **kwargs)
        if weights is not None:
            if not weights.tokens:
                raise RuntimeError("the token weights never ran: the trainer did not call the patched loss terms")
            sys.stderr.write(
                f"[train_routed] token weights (share {token_share}) on {weights.tokens} tokens of {weights.rows} rows, "
                f"mean uncertainty {weights.total / weights.tokens:.4g}\n"
            )
        if gate is not None:
            if not gate.rows:
                raise RuntimeError("the confidence gate never ran: the trainer did not call the patched loss terms")
            sys.stderr.write(
                f"[train_routed] confidence gate (drop {drop}) dropped {gate.dropped} of {gate.rows} rows\n"
            )
        if length is not None:
            if not length.share.count:
                raise RuntimeError("the length weight never ran: the trainer did not call the patched loss terms")
            sys.stderr.write(
                f"[train_routed] length weight (power {length.alpha}) on {length.share.count} responses, "
                f"mean length to that power {length.share.mean:.2f}\n"
            )
        if own is not None:
            if not own.rows:
                raise RuntimeError("no own-rollout row was seen: the data holds none, or the mark was not read")
            later = max(own.later, 1)
            sys.stderr.write(
                f"[train_routed] own rollouts (beta {own.beta}): {own.rows} row visits, {own.suppressed} with the "
                f"suppression loss on {len(own.first)} answers; on the {own.later} later visits the mean weighted "
                f"log-ratio to the first visit is {own.later_ratio / later:.2f} and the mean pull "
                f"{own.later_pull / later:.3f} (1 at the first visit)\n"
            )
        if opening is not None:
            if not opening.rows:
                raise RuntimeError("the opening tags never ran: the trainer did not call the patched loss terms")
            sys.stderr.write(
                f"[train_routed] opening tags: {opening.opened} of {opening.rows} responses opened with the answer tag; "
                f"{opening.tag_tokens} tag tokens took the anchor alone\n"
            )
        if option_rows is not None:
            if not option_rows.rows or option_rows.unmarked:
                raise RuntimeError(
                    f"{option_rows.rows} row visits ended in an option mark and {option_rows.unmarked} did not: the stage "
                    "trains option rows only, so a mark was not read or the data holds other rows"
                )
            sys.stderr.write(
                f"[train_routed] option rows: {option_rows.rows} row visits, {option_rows.option_tokens} option tokens "
                f"trained, {option_rows.history_tokens} tokens before them not trained, mean weight "
                f"{option_rows.weight / option_rows.rows:.3f}\n"
            )
        if coordinates is not None:
            if not coordinates.calls:
                raise RuntimeError("the trained entries never ran: no base matrix called its hook")
            saved = sorted(Path(trainer.args.output_dir).glob("checkpoint-*"), key=lambda path: int(path.name[11:]))
            if not saved or not (saved[-1] / lit.COORDINATES_FILE).exists():
                raise RuntimeError("the last checkpoint holds no trained entries: the trainer did not call on_save")
            values = torch.cat([value.detach().float().flatten() for value in coordinates.values.values()])
            sys.stderr.write(
                f"[train_routed] lit: {int(values.count_nonzero())} of {values.numel()} entries moved, mean |v| "
                f"{float(values.abs().mean()):.3g}, largest {float(values.abs().max()):.3g}\n"
            )
        if scales is not None:
            if not scaled_runs():
                raise RuntimeError("the row scales never ran: no adapter called its scaled B matrix")
            for checkpoint in sorted(Path(trainer.args.output_dir).glob("checkpoint-*")):
                folded = routed.fold_row_scales(checkpoint, scales)
                sys.stderr.write(f"[train_routed] folded the row scales into {folded} B matrices of {checkpoint}\n")
        return result

    self_distill.run_trainer = run_routed
    self_distill.with_distributed_teardown(self_distill.main)()


if __name__ == "__main__":
    main()
