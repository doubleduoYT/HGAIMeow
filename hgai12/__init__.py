"""HGAIM next-generation track (Track B, ~100M parameters, trained from scratch).

Independent of the deployed 26.45M v11/v12 track (package hgai11): nothing in
hgai11 imports this package, and its checkpoints are never loaded by the Pi
service. It reuses hgai11's tokenizer format (32K SentencePiece), tensor names
and npz export so tooling stays shared, and adds grouped-query attention
(n_kv_head < n_head) and a 1,024-token native context.
"""
