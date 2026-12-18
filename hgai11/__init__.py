"""HGAI v11: standalone Korean/English conversational language model.

Pipeline: corpus -> SentencePiece tokenizer -> causal LM pretraining ->
chat SFT (persona, multi-turn, grounded context, abstention) -> int8 runtime.
No external LLM is needed at runtime.
"""
VERSION = "hgai-v11"
