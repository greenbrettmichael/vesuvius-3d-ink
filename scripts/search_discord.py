#!/usr/bin/env python3
"""Fast zero-dependency CLI to search the project's Vesuvius Challenge Discord archive.

Searches both:
  - docs/discord_archive/recent_since_2026_10_20.jsonl     (2026-10-20 .. latest export)
  - docs/discord_archive/archive_2023_02_to_2026_10.jsonl.gz (2023-02-27 .. 2026-10-20)

Examples:
  python scripts/search_discord.py --query "dinovol|atlas-mini" --after 2026-10-20
  python scripts/search_discord.py --thread "3D Ink Prize rules" --full
  python scripts/search_discord.py --author pmh47 --after 2026-11-01 --limit 30
  python scripts/search_discord.py --list-threads --after 2026-11-15
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Iterator

ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "docs" / "discord_archive"
RECENT_FILE = ARCHIVE_DIR / "recent_since_2026_10_20.jsonl"
HIST_FILE = ARCHIVE_DIR / "archive_2023_02_to_2026_10.jsonl.gz"


def iter_messages(recent_only: bool = False) -> Iterator[dict]:
    if not recent_only and HIST_FILE.exists():
        with gzip.open(HIST_FILE, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    if RECENT_FILE.exists():
        with open(RECENT_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser(description="Search Vesuvius Challenge Discord records.")
    ap.add_argument("-q", "--query", help="Case-insensitive regex to match message content or thread name.")
    ap.add_argument("--thread", help="Case-insensitive substring/regex to filter channel/thread name.")
    ap.add_argument("--category", help="Case-insensitive substring to filter channel category (e.g. ink-detection, show-and-tell).")
    ap.add_argument("--author", help="Case-insensitive substring to filter author username.")
    ap.add_argument("--id", dest="msg_id", help="Exact Discord message ID to fetch (with optional --context).")
    ap.add_argument("--after", help="ISO date/timestamp lower bound (inclusive), e.g. 2026-10-20.")
    ap.add_argument("--before", help="ISO date/timestamp upper bound (inclusive), e.g. 2026-12-10.")
    ap.add_argument("--recent-only", action="store_true", help="Only search 2026-10-20..2026-12-10 export.")
    ap.add_argument("--list-threads", action="store_true", help="List matching threads with message counts and date spans.")
    ap.add_argument("--full", action="store_true", help="Print full message text instead of truncated single-line preview.")
    ap.add_argument("--limit", type=int, default=40, help="Max messages/threads to print (0 = unlimited, default 40).")
    args = ap.parse_args()

    q_rx = re.compile(args.query, re.I) if args.query else None
    t_rx = re.compile(args.thread, re.I) if args.thread else None
    cat_sub = args.category.lower() if args.category else None
    auth_sub = args.author.lower() if args.author else None

    recent_only = args.recent_only or (args.after is not None and args.after >= "2026-10-21")

    hits = []
    for m in iter_messages(recent_only=recent_only):
        ts = m.get("ts", "")
        if args.after and ts < args.after:
            continue
        if args.before and ts[:10] > args.before:
            continue
        if args.msg_id and m.get("id") != args.msg_id:
            continue
        if cat_sub and cat_sub not in (m.get("cat") or "").lower():
            continue
        if t_rx and not t_rx.search(m.get("ch") or ""):
            continue
        if auth_sub and auth_sub not in (m.get("author") or "").lower():
            continue
        if q_rx:
            hay = f"{m.get('ch', '')}\n{m.get('content', '')}"
            if not q_rx.search(hay):
                continue
        hits.append(m)

    if args.list_threads:
        threads: dict[str, dict] = {}
        for m in hits:
            cid = m.get("ch_id") or m.get("ch")
            t = threads.get(cid)
            if t is None:
                t = {
                    "cat": m.get("cat", ""),
                    "ch": m.get("ch", ""),
                    "ch_id": cid,
                    "count": 0,
                    "first": m["ts"][:10],
                    "last": m["ts"][:10],
                }
                threads[cid] = t
            t["count"] += 1
            d = m["ts"][:10]
            if d < t["first"]:
                t["first"] = d
            if d > t["last"]:
                t["last"] = d
        ordered = sorted(threads.values(), key=lambda x: (x["last"], x["count"]), reverse=True)
        print(f"Matched {len(ordered)} threads ({len(hits)} messages).")
        shown = ordered if args.limit <= 0 else ordered[: args.limit]
        for t in shown:
            print(f"{t['last']} (from {t['first']}) | {t['count']:4d} msgs | [{t['cat']}] {t['ch']} ({t['ch_id']})")
        return

    hits.sort(key=lambda m: (m["ts"], m["id"]))
    print(f"Matched {len(hits)} messages.")
    shown = hits if args.limit <= 0 else hits[-args.limit:]
    for m in shown:
        cat = m.get("cat") or ""
        ch = m.get("ch") or ""
        loc = f"{cat}/{ch}" if cat else ch
        header = f"[{m['ts'][:10]}] [{loc}] {m.get('author','')} (DC-{m['id']})"
        content = (m.get("content") or "").strip()
        if args.full or args.msg_id:
            print(header)
            if content:
                print(content)
            for url in m.get("attachments", []):
                print(f"  [attachment] {url}")
            print()
        else:
            one_line = " ".join(content.split())
            if len(one_line) > 260:
                one_line = one_line[:257] + "..."
            print(f"{header}: {one_line}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
