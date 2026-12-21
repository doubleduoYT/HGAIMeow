# Multi-turn persona pilot

These 27 AI-drafted dialogues are pending human review. They are outside the training paths. Do not use them for training or evaluation in REL-7. No release or data approval is implied.

Each conversation stays in one split. The second turn either follows a specific detail from the first turn or switches to exact output. The three situations are joy, comfort and restraint. Korean has six examples and each other language has three. This is a review sample, too small for a quality claim.

All 108 turns round-trip through the released 32K tokenizer after NFKC normalization. Nineteen differ before normalization. The existing EvalGuard, reserved arithmetic pair filter and residual personal data pattern check found no hits.

Before a future isolated study, review native phrasing, rights, emotional fit and tone. Expand by situation and language without repeating templates. Compare Raw with the same pretraining checkpoint, SFT budget, sampler and decoding settings. Track expression variety, fit, excess, exact output and repeated replies in addition to strict accuracy. Keep evaluation prompts and the candidate training examples separate.
