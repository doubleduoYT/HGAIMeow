# HGAI website: conversation-memory notice and API notes (as implemented)

Source of truth: `hgai11/server.py`, `hgai11/engine.py`, `run_hgai11.py serve`,
`deploy/pi/hgaim-v11.conf.example` (branch `ccr-f27b1a57-lk8ug6`). The website code is not
in this repository; this page gives the text and the request fields it should use so the
notices describe what the service actually does. Nothing here changes the site's design,
navigation, translations or statistics.

## 1. Conversation memory: what is true

- A conversation is remembered **only when the request carries a session key**
  (`session`, `session_id`, `conversation_id`, `chat_id`, `user`, `user_id`, ...).
  A request without one is answered on its own: no earlier message is used.
- Different session keys never see each other's messages (tested with simultaneous users).
- The model sees **at most the last 4 exchanges** of a conversation (fewer when they do not
  fit the model's context or the `--max-prompt-tokens` limit). Older messages are not used.
- Memory is **in RAM only**: nothing is written to disk. A conversation is forgotten after
  **30 minutes without a message**, when more than **64 conversations** are open (the least
  recent goes first), when the server needs memory (soft limit), and on every restart.
- A reply that copies an earlier reply, carries an earlier unrelated subject or claims
  someone else's identity is kept out of later prompts (it is still shown and logged as a
  diagnostic event).
- `{"cmd": "reset", "session": KEY}` clears one conversation; other users are unaffected.

### Suggested notice text (replace the old memory notice)

ko:
> HGAIM은 같은 대화창 안에서 최근 대화 몇 개(최대 4번의 주고받기)만 참고해요. 대화 내용은 서버 메모리에만
> 잠시 보관되고 디스크에 저장되지 않으며, 30분 동안 메시지가 없거나 서버가 다시 시작되면 사라져요.
> 다른 사람의 대화는 섞이지 않아요. "새 대화"를 누르면 이 대화의 기억이 지워져요.

en:
> HGAIM only looks at the last few messages (up to 4 exchanges) of the current chat. They are
> kept briefly in server memory, never written to disk, and are forgotten after 30 minutes of
> silence or when the server restarts. Other people's chats are never mixed in. "New chat"
> clears this conversation's memory.

Do **not** say that HGAIM remembers users across visits, learns from conversations, or keeps
a long-term history: it does none of these. Conversations are not used for training
(HGAI Grow submissions are separate, opt-in, consented and moderated).

## 2. API notes (Unix socket, JSON)

Request (one JSON object; newline- or length-framed with `--keep-alive`):

| field | meaning |
|---|---|
| `message` (or `text`, `prompt`, `content`, ...) | the user's message, up to 65,536 characters |
| `session` (or `session_id`, `conversation_id`, ...) | conversation key; omit for a stateless request |
| `mode` | `hybrid` (default), `guarded`, or `raw` (the model's output unchanged) |
| `stream` | `true`: newline-delimited events `{"delta", "done", "source", "validated"}` |
| `max_tokens` | fewer new tokens than the server limit (never more) |
| `lang` / `locale` | the interface language (`ko`, `en`, `ja`, `zh-CN`, `zh-TW`, `ru`, `es`, `pt-BR`, ...): used only for messages that carry no language of their own (random letters, symbols, code) |
| `cmd` | `ping`, `info`, `reset` |
| `id` / `request_id` | echoed back |

Reply: `{"reply", "response", "answer", "text", "ok": true, ...}` plus the echoed ids.
Limits on the Pi (defaults in `/etc/hgaim-v11.conf`): `HGAIM_MAX_NEW_TOKENS=80`,
`HGAIM_MAX_SECONDS=12` for the neural part; one request is generated at a time, and while
the model is busy, Hybrid-mode greetings, arithmetic and identity questions are answered
immediately (other requests wait up to the request timeout).

### Things the old API page may state that are no longer true

- "Every request shares one conversation": only with `--shared-default-session`, which is off.
- "Raw mode may be replaced by a fallback": Raw returns the model's output unchanged.
- Any model size, context length or training claim: check `{"cmd": "info"}`, which reports the
  loaded file, its quantization, parameter count and the runtime limits.
