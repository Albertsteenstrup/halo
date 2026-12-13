# Results of the submitted model

All scores use eval seeds 42, 123 and 456 at temperature 0.2, with vLLM 0.32.0 on one B200.

- `v4-s1001/`: the published model (training seed 1001), scored on Modal. `scores.json` holds the SQL sets (`m1@heldout`, `m1@fresh_v1` to `m1@fresh_v5`). `f1001@tatqa.json` and `f1001@finqa.json` hold the finance summaries, `compare-f1001@*.json` the math scores (`accuracy_model`), and `f1001-general.json` MMLU-Pro, IFBench and BIRD Mini-Dev. `stage3-modal.log` is the Modal job that trained stage 3 and exported the model.
- `base-modal/`: the base model, scored on Modal in its own job with the same image, items and harness.
- `clean-check-96c584d6/job.log`: `run.command` from a clean clone of commit `96c584d6` on a Modal B200 with `MAX_STEPS=3`.
- `x064-clean2/job.log`: a GPU cluster job, the run of stages 1 and 2 that the manifest's `minutes` uses.
- `x063o-060-s1001/`: an earlier GPU cluster job. `p1001` is the stage-2 model of seed 1001 that stage 3 trains from.
