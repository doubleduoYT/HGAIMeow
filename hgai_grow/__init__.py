"""HGAI Grow: community-assisted training data for HGAIM.

Collect -> automatic checks -> human moderation -> versioned JSONL export ->
periodic continued SFT on external infrastructure. Nothing a visitor submits
reaches training without an explicit training-data consent, a license
confirmation, passing the automatic checks and an administrator's approval.
The model is never updated online from submissions.

Standard library only (sqlite3, wsgiref), so the collector can run on the
Raspberry Pi next to the inference service without PyTorch.
"""
VERSION = "1"
