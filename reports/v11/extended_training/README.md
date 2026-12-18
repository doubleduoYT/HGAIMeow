# Extended pi-ml CPU training
This run starts a fresh 32K pi-ml checkpoint on the existing multilingual data; the interrupted cloud session's local checkpoint was not present in the repository or the earlier pipeline-check artifacts. No pi/tiny checkpoint is used for initialization.
- Real corpus: 25% of the registered source quotas, up to 100,000 Wikipedia articles; this is a CPU-sized candidate, not the full GPU corpus.
- Pretraining target: 10,000 steps × 8 × 512 = 40,960,000 tokens. Three independently checkpointed CPU sessions; actual progress is reported, not assumed. SFT target: 3,000 steps, batch 8, max expected repetition 6.
- The data and optimizer/step/RNG checkpoints are carried between jobs as artifacts. If the CPU budget is exhausted the remaining candidate is explicitly unapproved; no release is created.
- Raw diagnostic records first token probabilities, special stop tokens, uncleaned decoded generation, and SFT assistant-label counts. Skills, multilingual regression, FLORES and quantization reports are generated separately.
- The screening threshold is a preliminary automatic screen, not a substitute for the project's existing human approval requirement. No server is modified and no forced approval is used.
- A full GPU training run remains recommended for hundreds of millions of tokens. For continuation, download ml-training-data and the last ml-pretrain artifact into the same work folder; retain the same tokenizer, packed data and training schedule.
