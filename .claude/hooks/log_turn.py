#!/usr/bin/env python3
"""Claude Code Stop hook: append the latest prompt and Claude's final response to
logs/claude-log.md (newest entry at the bottom).

- Standard library only; meant to run under the system python3.
- Reads the hook's JSON input from stdin and parses the session transcript
  (`transcript_path`, JSONL). Logs only text: no tool calls, tool output or thinking.
- Redacts anything that looks like an API key or secret before writing.
- Never blocks or breaks the session: every error is swallowed and it always exits 0.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))  # Asia/Kolkata (no DST)
PROJECT_DIR = Path(
    os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]
)
LOG_PATH = PROJECT_DIR / "logs" / "claude-log.md"

# Transcript rows that are slash-command / shell echoes rather than turn starts.
_ECHO_PREFIXES = (
    "<command-name>",
    "<command-message>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<local-command-caveat>",
    "<bash-stdout>",
    "<bash-stderr>",
)

_REDACTIONS = [
    # Groq, OpenAI / Anthropic style keys
    (re.compile(r"\bgsk_[A-Za-z0-9]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_KEY]"),
    # other common token formats
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_KEY]"),
    # NAME_KEY=value / NAME_TOKEN: value style assignments
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:API_KEY|APIKEY|SECRET|TOKEN|PASSWORD)[A-Z0-9_]*)"
            r"(\s*[=:]\s*[\"']?)([^\s\"'`]{8,})"
        ),
        r"\1\2[REDACTED]",
    ),
]


def redact(text):
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and not row.get("isSidechain"):
                rows.append(row)
    return rows


def content_blocks(row):
    content = (row.get("message") or {}).get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def user_text(row):
    parts = []
    for b in content_blocks(row):
        if b.get("type") == "text":
            parts.append(b.get("text") or "")
        elif b.get("type") == "image":
            parts.append("[image]")
    return "\n".join(parts).strip()


def is_turn_start(row):
    """A user row that started a turn: a typed prompt, `!` command, or notification."""
    if row.get("type") != "user" or row.get("isMeta"):
        return False
    blocks = content_blocks(row)
    if not blocks or all(b.get("type") == "tool_result" for b in blocks):
        return False
    text = user_text(row)
    return bool(text) and not text.lstrip().startswith(_ECHO_PREFIXES)


def typed_prompt(row):
    """The user's own text for a turn start, or None if the turn wasn't typed by them."""
    origin = row.get("origin") or {}
    kind = origin.get("kind") if isinstance(origin, dict) else None
    text = user_text(row)
    m = re.match(r"\s*<bash-input>(.*?)</bash-input>", text, re.S)
    if m:
        return "! " + m.group(1).strip()
    if kind == "human" or (kind is None and not text.startswith("<")):
        return text
    return None


def trigger_note(row):
    origin = row.get("origin") or {}
    kind = origin.get("kind") if isinstance(origin, dict) else None
    if kind == "task-notification" or user_text(row).startswith("<task-notification>"):
        return "_(This response followed a background task notification, not a new prompt.)_"
    return "_(This response was triggered by: %s, not a new prompt.)_" % (kind or "system")


def final_response(rows, start):
    """Text Claude wrote after its last tool call in the turn (the final message)."""
    blocks = []
    for row in rows[start + 1 :]:
        if row.get("type") == "assistant":
            blocks.extend(content_blocks(row))
    last_tool = max(
        (i for i, b in enumerate(blocks) if b.get("type") == "tool_use"), default=-1
    )
    texts = [
        (b.get("text") or "").strip()
        for b in blocks[last_tool + 1 :]
        if b.get("type") == "text"
    ]
    return "\n\n".join(t for t in texts if t)


def fence(text):
    """Wrap text in a code fence longer than any backtick run inside it."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return "%s\n%s\n%s" % (ticks, text, ticks)


def main():
    raw = sys.stdin.read()
    data = json.loads(raw) if raw.strip() else {}
    transcript = data.get("transcript_path")
    if not transcript or not os.path.isfile(transcript):
        return

    # The final message can land in the transcript a moment after Stop fires.
    prompt, note, response = None, "", ""
    for _ in range(8):
        rows = read_rows(transcript)
        starts = [i for i, r in enumerate(rows) if is_turn_start(r)]
        if not starts:
            return
        turn = rows[starts[-1]]
        prompt = typed_prompt(turn)
        note = ""
        if prompt is None:  # show the user's latest real prompt, plus what triggered this turn
            typed = [typed_prompt(rows[i]) for i in starts]
            prompt = next((p for p in reversed(typed) if p), "(no prompt found)")
            note = "\n\n" + trigger_note(turn)
        response = final_response(rows, starts[-1])
        if response:
            break
        time.sleep(0.25)

    hook_msg = data.get("last_assistant_message")
    if isinstance(hook_msg, str) and hook_msg.strip():
        response = hook_msg.strip()
    if not response:
        response = "_(no text response)_"

    stamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    entry = "## %s\n\n**Prompt**\n\n%s%s\n\n**Response**\n\n%s\n\n---\n\n" % (
        stamp,
        fence(redact(prompt or "")),
        note,
        redact(response),
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(entry)


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # never block or break the session
        pass
    sys.exit(0)
