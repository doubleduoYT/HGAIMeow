# v11.9.9-ml-pipeline-check

**Pre-release. Not approved for deployment.** training.succeeded=True, quality.approved=False, deploy_allowed=False.

- profile `pi-ml`, preset `pi`, vocab 32000, model {'vocab_size': 32000, 'block_size': 512, 'n_embd': 384, 'n_layer': 8, 'n_head': 6} (multilingual experiment: NOT compatible with pi checkpoints or tokenizer)
- SFT step 40, tokens seen 25895, best val 8.00602867603302
- measured: `{"heldout_loss": 7.6732, "facts": {"pass": 144, "total": 230, "neural_share": 0.0}, "abstain": {"pass": 5, "total": 5}, "regression": {"pass": 16, "total": 18}, "free_chat": {"n": 30, "neural_share": 0.0, "distinct1": 0.5526, "distinct2": 0.601, "lang_match": 0.8, "persona_rate": 0.8, "unique_reply_rate": 0.533, "avg_chars": 28.7}}`

Raspberry Pi: `hgai11_int8.npz` runs with numpy only (`deploy/pi/install_v11.sh --model ...`). Do not switch the service before `run_hgai11.py approve` passes.

Data: Korean Wikipedia (CC BY-SA 4.0), project-written dialogues and knowledge cards, and the open datasets listed in `external_manifest.json` (see `data/SOURCES.md`). Weights are shared under CC BY-SA 4.0.
