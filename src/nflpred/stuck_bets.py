"""Stuck-bet watchdog (2026-12-18, Tyler: "make sure that failure or any like it never happens again").

Any bet that is still open (or a filled Kalshi order) a day after its game started means a grader could not find the
result. That happened silently twice: college bowls listed home/away the other way round (two shop overs and a Kalshi
order stayed open for days, and the Kalshi one slowed every hourly run). This scans EVERY paper ledger (NFL and college)
and your placed bets each hourly run, whatever track wrote them, so a new grader bug shows up within a day:

  history/stuck_bets.json   {checked_at, stuck: [...]}  -> a red banner on both pages listing each bet
  one phone alert per stuck bet (history/stuck_bets_state.json), so it is never silent

  python -m nflpred.stuck_bets           (run as the last step of the hourly workflow)
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "history"
GRACE = timedelta(hours=24)          # graders run hourly; finals arrive within hours (college: <= 12 h, props: nightly)
OPEN = ("open", "filled")


def _ts(s) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def started(b: dict) -> datetime | None:
    """When the bet's game started: kickoff fields, else the game day (late night US = next day 06:00 UTC)."""
    for k in ("kickoff_utc", "commence_time", "kickoff", "start_date"):
        t = _ts(b.get(k)) if b.get(k) else None
        if t:
            return t
    g = b.get("game") or {}
    if g.get("kickoff_utc"):
        return _ts(g["kickoff_utc"])
    day = b.get("gameday")
    if day:
        t = _ts(f"{str(day)[:10]}T06:00:00+00:00")
        return t + timedelta(days=1) if t else None
    return None


def scan(history_dir: Path = HIST, now: datetime | None = None, placed_scored: list[dict] | None = None) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    out = []
    files = sorted(history_dir.glob("paper_bets*.json")) + sorted((history_dir / "cfb").glob("paper_bets*.json"))
    for f in files:
        try:
            led = json.loads(f.read_text())
        except Exception:
            continue
        for b in led if isinstance(led, list) else []:
            if b.get("status") not in OPEN:
                continue
            t = started(b)
            if t and now - t > GRACE:
                out.append({"ledger": str(f.relative_to(history_dir)), "id": b.get("id"), "status": b.get("status"),
                            "what": " ".join(str(x) for x in (b.get("team") or b.get("pick") or "",
                                                              b.get("opponent") or (f"{b.get('away', '')}@{b.get('home', '')}"
                                                                                   if b.get("home") else "")) if x),
                            "started": t.isoformat(timespec="minutes"),
                            "hours_since": round((now - t).total_seconds() / 3600, 1)})
    for s in placed_scored or []:
        if s.get("status") not in OPEN:
            continue
        t = started(s) or started(s.get("paper") or {})
        if t and now - t > GRACE:
            out.append({"ledger": "placed_bets.json (My bets)", "id": s.get("bet_id") or s.get("pick"), "status": s.get("status"),
                        "what": f"{s.get('pick')} at {s.get('book')}", "started": t.isoformat(timespec="minutes"),
                        "hours_since": round((now - t).total_seconds() / 3600, 1)})
    return out


def _placed_scored() -> list[dict]:
    try:
        from . import placed
        L = placed.load_ledgers()
        recs = json.loads((HIST / "placed_bets.json").read_text())
        out = []
        for r in recs:
            s = placed.score(r, L)
            twin = None
            for led in L.values() if isinstance(L, dict) else []:
                for b in led if isinstance(led, list) else []:
                    if b.get("id") == r.get("bet_id"):
                        twin = b
            out.append(dict(s, game=r.get("game"), paper=twin or {}))
        return out
    except Exception as e:
        print("stuck_bets: could not score My bets:", e)
        return []


def main(now: datetime | None = None, send=None) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    stuck = scan(HIST, now, _placed_scored())
    (HIST / "stuck_bets.json").write_text(json.dumps({"checked_at": now.isoformat(timespec="minutes"), "grace_hours": 24,
                                                      "stuck": stuck}, indent=1))
    sp = HIST / "stuck_bets_state.json"
    st = json.loads(sp.read_text()) if sp.exists() else {"alerted": []}
    fresh = [s for s in stuck if f"{s['ledger']}|{s['id']}" not in st["alerted"]]
    if fresh:
        if send is None:
            from .notify import send
        lines = "\n".join(f"• {s['what']} ({s['ledger']}, {s['hours_since']:.0f} h after kickoff)" for s in fresh[:10])
        send("Bets not grading", f"{len(fresh)} bet(s) still open a day after the game started. A grader can't find the "
             f"result; nothing is lost, but it needs a fix.\n{lines}", priority=4, tags=["warning"])
        st["alerted"] = (st["alerted"] + [f"{s['ledger']}|{s['id']}" for s in fresh])[-500:]
        sp.write_text(json.dumps(st, indent=1))
    print(f"stuck_bets: {len(stuck)} stuck ({len(fresh)} new)")
    for s in stuck:
        print("  ", s)
    return stuck


if __name__ == "__main__":
    main()
