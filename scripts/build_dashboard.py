"""Render output/*.json into a static dashboard.

Writes:
  site/index.html      full HTML document (GitHub Pages)
  site/artifact.html   body-only version (for publishing as a Claude artifact)

    python scripts/build_dashboard.py [--predictions PATH] [--news PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nflpred.model import clean_json  # noqa: E402

NEWS_DAYS = 7
NEWS_PER_GAME = 3
NEWS_FIELDS = ("seen_at", "published", "source", "outlet", "link", "title", "player", "team", "position",
               "signal", "is_starting_qb_news", "game_week_relevant", "certainty", "source_weight")


def news_team(s: dict) -> str | None:
    """Team a signal belongs to on the dashboard: the roster-checked team when there is one (roster.py),
    else the AI's team (unchecked, or team unclear)."""
    return s.get("team_verified") or s.get("team")


def news_check(s: dict) -> str:
    """'verified' (roster match), 'unclear' (team mismatch / not found / ambiguous) or 'unchecked'."""
    st = (s.get("verify") or {}).get("roster")
    return "unchecked" if st is None else "verified" if st == "match" else "unclear"


def _ts(s: str | None) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _since(g: dict) -> dict:
    """Team -> end of that team's previous game (pipeline.attach_prev_game_ends); news from before it is last week's."""
    return {g.get("home_team"): _ts(g.get("home_prev_end")), g.get("away_team"): _ts(g.get("away_prev_end"))}


def _after(s: dict, since: dt.datetime | None) -> bool:
    if since is None:
        return True
    t = _ts(s.get("published")) or _ts(s.get("seen_at"))
    return t is not None and t >= since


def load_news_signals(path: Path) -> list[dict]:
    """AI-read news signals (history/news_llm.jsonl, one JSON object per line). Bad lines are skipped."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("team") and _ts(r.get("seen_at")) and not r.get("source_muted"):  # muted: news_sources.py
            out.append(r)
    return out


def news_by_game(signals: list[dict], upcoming: list[dict], now: dt.datetime | None = None,
                 days: int = NEWS_DAYS, per_game: int = NEWS_PER_GAME) -> dict[str, list[dict]]:
    """For each upcoming game, up to 3 signals about either team seen in the last `days`,
    preferring starting-QB news, then game-week relevance, certainty and recency. One entry per
    (team, player): the most recently seen one (higher certainty breaks ties)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=days)
    recent = [s for s in signals if cutoff <= _ts(s["seen_at"]) <= now + dt.timedelta(hours=1)]
    out = {}
    for g in upcoming:
        teams = {g.get("home_team"), g.get("away_team")}
        since = _since(g)
        latest: dict[tuple, dict] = {}
        for s in recent:
            if news_team(s) not in teams or not _after(s, since.get(news_team(s))):
                continue
            k = (news_team(s), (s.get("verify") or {}).get("gsis_id") or s.get("player") or s.get("title"))
            rank = (_ts(s["seen_at"]), float(s.get("certainty") or 0))
            if k not in latest or rank > (_ts(latest[k]["seen_at"]), float(latest[k].get("certainty") or 0)):
                latest[k] = s
        ranked = sorted(latest.values(), key=lambda s: (
            news_check(s) != "unclear", bool(s.get("is_starting_qb_news")), bool(s.get("game_week_relevant")),
            float(s.get("certainty") or 0), _ts(s["seen_at"])), reverse=True)[:per_game]
        if ranked:
            out[g["game_id"]] = [{**{k: s.get(k) for k in NEWS_FIELDS}, "team": news_team(s), "check": news_check(s),
                                  "team_ai": s.get("team") if news_team(s) != s.get("team") else None}
                                 for s in ranked]
    return out


def context_by_game(items: list[dict], upcoming: list[dict], now: dt.datetime | None = None,
                    days: int = 7, per_game: int = 2) -> dict[str, list[dict]]:
    """Team-level AI context (history/news_context.jsonl): play-caller changes, snap limits, illness...
    Up to 2 per game from the last 7 days, game-week relevant and most certain first."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=days)
    recent = [c for c in items if c.get("team") and _ts(c.get("seen_at")) and cutoff <= _ts(c["seen_at"]) <= now + dt.timedelta(hours=1)]
    out = {}
    for g in upcoming:
        teams = {g.get("home_team"), g.get("away_team")}
        since = _since(g)
        cs = sorted((c for c in recent if c["team"] in teams and _after(c, since.get(c["team"]))), key=lambda c: (
            bool(c.get("game_week_relevant")), float(c.get("certainty") or 0), _ts(c["seen_at"])), reverse=True)
        seen, keep = set(), []
        for c in cs:
            k = (c["team"], c.get("category"), c.get("player"))
            if k not in seen:
                seen.add(k)
                keep.append({k2: c.get(k2) for k2 in ("team", "category", "summary", "player", "direction", "source",
                                                       "link", "seen_at", "certainty")})
        if keep:
            out[g["game_id"]] = keep[:per_game]
    return out


def load_news_audit(path: Path) -> dict | None:
    """Compact accuracy summary of the AI news reader (history/news_audit.json, written by full runs) plus the
    per-source record (history/news_sources.json, news_sources.py)."""
    try:
        a = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    out = {k: a.get(k) for k in ("generated_at", "overall", "qb", "rule_population", "promotion",
                                 "lead_vs_report_hours", "roster_check")}
    try:
        src = json.loads(path.with_name("news_sources.json").read_text()).get("sources", {})
        out["sources"] = [dict(v, name=k) for k, v in list(src.items())[:15]]
    except (OSError, json.JSONDecodeError):
        pass
    try:   # team-context news audit (context_audit.py)
        out["context"] = json.loads(path.with_name("context_audit.json").read_text()).get("categories")
    except (OSError, json.JSONDecodeError):
        pass
    return out


RULE_FILES = {"ml_v1": "betting_rules.json", "spread": "spread_rules.json", "ml_v2": "moneyline_v2_rules.json",
              "ml_v3": "moneyline_v3_rules.json", "ml_v4": "moneyline_v4_rules.json",
              "totals": "totals_wind_rules.json", "night": "night_west_rules.json",
              "totals_eu": "totals_early_under_rules.json", "props_rec": "props_receptions_rules.json", "props_un": "props_unders_rules.json", "props_news": "props_news_rules.json",
              "aplus_ml": "grade_aplus_ml_rules.json", "aplus_sp": "grade_aplus_spread_rules.json",
              "aplus_tot": "grade_aplus_totals_rules.json", "exch": "exchange_value_rules.json",
              "pre": "preseason_prior_rules.json", "tue": "tuesday_move_rules.json",
              "q1o": "q1_over_rules.json", "q1u": "q1_under_model_rules.json"}


def load_rule_limits(root: Path = ROOT) -> dict:
    """Display-only facts from the (read-only) rules files: each track's allowed price range and,
    for window-based tracks, their betting windows (UTC) and hours-before-kickoff limits. Missing/bad files
    are skipped."""
    out = {}
    for key, name in RULE_FILES.items():
        try:
            q = json.loads((root / name).read_text()).get("qualify") or {}
        except (OSError, json.JSONDecodeError):
            continue
        r = {"min_odds": q.get("min_american_odds"), "max_odds": q.get("max_american_odds")}
        if q.get("windows_utc"):
            r["windows_utc"] = q["windows_utc"]
            r["window_tolerance_minutes"] = q.get("window_tolerance_minutes", 0)
        if q.get("bet_within_hours_of_kickoff") is not None:
            r["bet_within_hours"] = q["bet_within_hours_of_kickoff"]
        if q.get("min_hours_before_kickoff") is not None:
            r["min_hours_before"] = q["min_hours_before_kickoff"]
            r["max_hours_before"] = q.get("max_hours_before_kickoff")
        if q.get("friday_window_utc"):
            r["window_tolerance_minutes"] = q.get("window_tolerance_minutes", 0)
        out[key] = r
    return out


def build_payload(predictions: dict, backtest: dict, vs_vegas: dict | None,
                  news_signals: list[dict] | None, now: dt.datetime | None = None,
                  rules: dict | None = None, news_audit: dict | None = None,
                  news_context: list[dict] | None = None) -> dict:
    return {"predictions": predictions, "backtest": backtest, "vs_vegas": vs_vegas,
            "news_ai": news_by_game(news_signals or [], predictions.get("upcoming", []), now),
            "news_audit": news_audit,
            "news_context": context_by_game(news_context or [], predictions.get("upcoming", []), now),
            "rules": load_rule_limits() if rules is None else rules,
            "placed": load_placed(), "placed_index": load_placed_index(), "log_urls": log_urls(predictions), "slip_urls": slip_urls(predictions), "claude_budget": claude_budget_view(), "my_books": load_my_books(),
            "picks": picks_view("nfl"), "picks_audit": _json_or_none(ROOT / "history" / "picks_audit.json"),
            "stuck_bets": _json_or_none(ROOT / "history" / "stuck_bets.json")}


def load_my_books() -> list:
    try:
        return json.loads((ROOT / "my_books.json").read_text()).get("allowed_books", [])
    except (OSError, ValueError):
        return []


def _json_or_none(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_placed_index() -> dict:
    try:
        from nflpred import placed
        return placed.placed_index(ROOT / "history")
    except Exception as e:
        print("placed index: skipped:", e)
        return {}


def load_placed() -> dict | None:
    """Real bets you logged (history/placed_bets.json), scored against their paper bets."""
    try:
        from nflpred import placed
        return placed.summary(ROOT / "history", "nfl")
    except Exception as e:
        print("placed bets: skipped:", e)
        return None


def claude_budget_view() -> dict | None:
    """Claude credit spend since the last top-up (claude_budget.json); fail-safe None."""
    try:
        from nflpred import claude_budget
        s = claude_budget.status(ROOT / "history")
        st = claude_budget._state(ROOT / "history")
        if s and st.get("topup_at") == s["topup_at"] and st.get("empty_at"):
            s["empty_seen_at"] = st["empty_at"]
        return s
    except Exception as e:
        print("claude budget skipped:", e)
        return None


def slip_urls(predictions: dict) -> dict:
    """paper bet id -> link that opens the bet at its book (bet slip when the book supports it); fail-safe {}."""
    try:
        from nflpred import betslip
        return betslip.urls(predictions, predictions, college=False)
    except Exception as e:
        print("slip links skipped:", e)
        return {}


def log_urls(predictions: dict) -> dict:
    """bet id -> pre-filled 'I placed a bet' form, for every open paper bet."""
    try:
        from nflpred.placed import log_url
    except Exception:
        return {}
    out = {}
    for k, block in predictions.items():
        if (k == "bets" or k.endswith("_bets")) and isinstance(block, dict):   # "bets" = Moneyline v1
            for b in block.get("open") or []:
                if b.get("id"):
                    out[b["id"]] = log_url(b)
    return out


def PICKERS_JS() -> str:
    """The pickers section's script, shared by both pages (one copy: scripts/pickers.js)."""
    return (ROOT / "scripts" / "pickers.js").read_text()


def picks_view(sport: str) -> dict | None:
    """Only this page's league from picks_scores.json (the file holds both), plus the pooled hot test and the checks."""
    P = _json_or_none(ROOT / "history" / "picks_scores.json")
    if not P:
        return None
    keep = ("generated_at", "rules_version", "hot_test", "not_picks_skipped", "audit", "late_picks_dropped")
    return {**{k: P.get(k) for k in keep}, "by_sport": {sport: (P.get("by_sport") or {}).get(sport) or {}}}


def render(payload: dict, template: str | None = None) -> str:
    tpl = template if template is not None else (ROOT / "scripts" / "dashboard_template.html").read_text()
    tpl = tpl.replace("__PICKERS_JS__", PICKERS_JS())
    return tpl.replace("__DATA__", json.dumps(clean_json(payload), allow_nan=False).replace("</", "<\\/"))


def write_site(body: str, site: Path) -> Path:
    site.mkdir(parents=True, exist_ok=True)
    (site / "artifact.html").write_text(body)
    (site / "index.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
        + body + "</body></html>")
    return site / "index.html"


def add_prior_versions(pred: dict, history: Path = ROOT / "history") -> dict:
    """For each paper track, summarize bets placed under EARLIER rules versions (they are not counted toward the
    current version's validation, so the track record would otherwise look empty after a version bump).
    Ledger = history/paper_bets_<key without _bets>.json (paper_bets.json for the v1 moneyline 'bets')."""
    for key, B in pred.items():
        if not ((key == "bets" or key.endswith("_bets")) and isinstance(B, dict) and B.get("rules_version") is not None):
            continue
        path = history / ("paper_bets.json" if key == "bets" else f"paper_bets_{key[:-5]}.json")
        try:
            ledger = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        cur, out = B["rules_version"], {}
        for b in ledger:
            v = b.get("rules_version")
            if v is None or v == cur:
                continue
            x = out.setdefault(v, {"version": v, "bets": 0, "open": 0, "graded": 0, "wins": 0, "losses": 0, "pushes": 0,
                                   "profit_units": 0.0, "clv": []})
            x["bets"] += 1
            if b.get("status") == "open":
                x["open"] += 1
            elif b.get("status") == "graded":
                x["graded"] += 1
                res = b.get("result")
                x["wins"] += res == "win"; x["losses"] += res == "loss"; x["pushes"] += res == "push"
                x["profit_units"] += float(b.get("profit_units") or 0)
                if isinstance(b.get("clv"), (int, float)):
                    x["clv"].append(b["clv"])
        if out:
            B["prior_versions"] = [dict({k: v for k, v in x.items() if k != "clv"}, profit_units=round(x["profit_units"], 2),
                                        avg_clv=round(sum(x["clv"]) / len(x["clv"]), 4) if x["clv"] else None)
                                   for _, x in sorted(out.items())]
    return pred


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=str(ROOT / "output" / "predictions.json"))
    ap.add_argument("--news", default=str(ROOT / "history" / "news_llm.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "site"))
    a = ap.parse_args(argv)
    vv = ROOT / "output" / "vs_vegas.json"
    payload = build_payload(
        add_prior_versions(json.loads(Path(a.predictions).read_text())),
        json.loads((ROOT / "output" / "backtest.json").read_text()),
        json.loads(vv.read_text()) if vv.exists() else None,
        load_news_signals(Path(a.news)),
        news_audit=load_news_audit(Path(a.news).with_name("news_audit.json")),
        news_context=load_news_signals(Path(a.news).with_name("news_context.jsonl")))
    print("wrote", write_site(render(payload), Path(a.out)))
    cfb = build_cfb(Path(a.out))
    if cfb:
        print("wrote", cfb)
    return 0


def _cfb_games(seasons) -> list[dict]:
    import gzip
    out = []
    for s in seasons:
        for kind in ("regular", "postseason"):
            p = ROOT / "data" / "cfb" / "raw" / f"games_{s}_{kind}.json.gz"
            try:
                for g in json.load(gzip.open(p)):
                    t = _ts(g.get("startDate"))
                    if t and g.get("homeTeam") and g.get("awayTeam"):
                        out.append({"id": str(g.get("id")), "t": t, "home": g["homeTeam"], "away": g["awayTeam"],
                                    "week": g.get("week"), "post": kind == "postseason"})
            except (OSError, ValueError):
                continue
    return out


def add_cfb_weeks(data: dict, games: list[dict] | None = None) -> dict:
    """College paper bets carry no week (odds-feed ids): add `week` (CFBD week number, 'Bowl' in the postseason) to
    every open/graded bet, like the NFL board's Wk column. Match: CFBD game id, else the same two teams (the feed's
    full names start with CFBD's school names, longest school name wins) kicking off within a day."""
    bets = [b for k, v in data.items() if k.startswith("cfb_") and isinstance(v, dict)
            for b in (v.get("open") or []) + (v.get("recent_graded") or [])]
    if not bets:
        return data
    if games is None:
        yrs = {(_ts(b.get("kickoff_utc")) or dt.datetime.now(dt.timezone.utc)).year for b in bets}
        games = _cfb_games(sorted(yrs | {y - 1 for y in yrs}))
    by_id = {g["id"]: g for g in games}
    norm = lambda s: " ".join(str(s or "").lower().replace("&", "and").replace("(", "").replace(")", "").replace(".", "").split())
    starts = lambda full, school: norm(full) == norm(school) or norm(full).startswith(norm(school) + " ")
    for b in bets:
        g = by_id.get(str(b.get("game_id")))
        t = _ts(b.get("kickoff_utc"))
        if not g and t:
            near = [x for x in games if abs((x["t"] - t).total_seconds()) <= 86400
                    and starts(b.get("home"), x["home"]) and starts(b.get("away"), x["away"])]
            near.sort(key=lambda x: -(len(x["home"]) + len(x["away"])))
            g = near[0] if near else None
        if not g and t:     # names the feed spells differently (Hawai'i, San José State, UMass): the week of that day
            same = [x for x in games if abs((x["t"] - t).total_seconds()) <= 12 * 3600]
            if same:
                wk = collections.Counter(("Bowl" if x["post"] else x["week"]) for x in same).most_common(1)[0][0]
                b["week"] = wk
                continue
        if g:
            b["week"] = "Bowl" if g["post"] else g["week"]
        elif not isinstance(b.get("week"), int):
            b.pop("week", None)
    return data


def build_cfb(site: Path) -> Path | None:
    """College football page (site/cfb/index.html) from output/cfb_predictions.json; shares the NFL page's styles."""
    src = ROOT / "output" / "cfb_predictions.json"
    if not src.exists():
        return None
    nfl = (ROOT / "scripts" / "dashboard_template.html").read_text()
    style = nfl.split("<style>", 1)[1].split("</style>", 1)[0]
    tpl = (ROOT / "scripts" / "cfb_template.html").read_text().replace("__STYLE__", style).replace("__PICKERS_JS__", PICKERS_JS())
    data = json.loads(src.read_text())
    try:   # college Kalshi resting orders (the maker test runs in the NFL step and covers both leagues)
        km = (json.loads((ROOT / "output" / "predictions.json").read_text()).get("kalshi_maker_bets") or {}).get("cfb")
        if km:
            data["cfb_kalshi_maker_bets"] = km
    except Exception as e:
        print("cfb kalshi view skipped:", e)
    try:   # week of each college paper bet (the NFL board shows Wk)
        add_cfb_weeks(data)
    except Exception as e:
        print("cfb weeks skipped:", e)
    try:   # your real college bets, and published college pickers
        from nflpred import placed
        data["placed"] = placed.summary(ROOT / "history", "cfb")
        data["placed_index"] = placed.placed_index(ROOT / "history")
    except Exception as e:
        print("cfb placed bets skipped:", e)
    data["picks"] = picks_view("cfb")
    data["picks_audit"] = _json_or_none(ROOT / "history" / "picks_audit.json")
    data["stuck_bets"] = _json_or_none(ROOT / "history" / "stuck_bets.json")
    try:  # pre-filled "I placed it" forms for open college paper bets
        from nflpred.placed import log_url
        data["log_urls"] = {b["id"]: log_url(b) for k in ("cfb_shop_bets", "cfb_aplus_bets", "cfb_shop_v3_bets", "cfb_ml_bets", "cfb_body_clock_bets", "cfb_kalshi_maker_bets", "cfb_picker_follow_bets", "cfb_cfp_bets")
                            for b in ((data.get(k) or {}).get("open") or []) if b.get("id")}
    except Exception as e:
        print("cfb log links skipped:", e)
    try:  # 'Bet at <book>' links (bet-slip deep links from the newest college odds snapshot)
        from nflpred import betslip
        data["slip_urls"] = betslip.urls({k: v for k, v in data.items() if k.startswith("cfb_")}, None, college=True)
    except Exception as e:
        print("cfb slip links skipped:", e)
    body = tpl.replace("__DATA__", json.dumps(clean_json(data), allow_nan=False).replace("</", "<\\/"))
    return write_site(body, site / "cfb")


if __name__ == "__main__":
    sys.exit(main())
