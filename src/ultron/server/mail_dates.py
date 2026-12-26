"""Resolve single calendar days from user turns, never from model output."""

import re
from datetime import date, datetime, timedelta

TODAY = r"today|இன்று|இன்னைக்கு|இன்னிக்கு|innaiku|inniku|indru"
YESTERDAY = r"yesterday|நேற்று|நேத்து|nethu|neththu|netru"
DAY = rf"{TODAY}|{YESTERDAY}|\d{{4}}[-/]\d{{2}}[-/]\d{{2}}"
FOLLOWUP = re.compile(
    rf"(?:(?:what|how) about |and |for )?(?:{DAY})"
    r"(?:\s+(?:mattum|மட்டும்|pathi|பற்றி|enna|என்ன))?[?.! ]*", re.I,
)
MAIL = re.compile(r"\b(?:gmail|inbox|e-?mails?|mails?|check_email)\b|மின்னஞ்ச|மெயில்", re.I)
COUNT = re.compile(r"\b(?:count|count_only|how many|ethana|ethanai|ethuna)\b|எத்தனை|எவ்வளவு", re.I)
_FILTER = re.compile(r"(?<!\S)(?:after|before|older|newer|older_than|newer_than):\S+", re.I)


def resolve(text: str, today: date) -> date | None:
    # Leave ranges, comparisons and quoted subject text to the ordinary search path.
    text = re.sub(r'"[^"]*"', "", text)
    if re.search(r"\b(?:since|until|before|after|through|between|from yesterday)\b", text, re.I):
        return None
    days = set()
    for token in re.findall(rf"(?<!\w)(?:{DAY})(?!\w)", text, re.I):
        if re.fullmatch(TODAY, token, re.I):
            days.add(today)
        elif re.fullmatch(YESTERDAY, token, re.I):
            days.add(today - timedelta(days=1))
        else:
            try:
                days.add(date.fromisoformat(token.replace("/", "-")))
            except ValueError:
                return None
    return days.pop() if len(days) == 1 else None


def arguments(args: dict, topic: str, day: date) -> dict:
    # Convert each local midnight separately so a DST change can give a 23/25-hour day.
    start = datetime.combine(day, datetime.min.time())
    end = start + timedelta(days=1)
    bounds = f"after:{int(start.timestamp())} before:{int(end.timestamp())}"
    query = _FILTER.sub("", args.get("query", "")).strip()
    result = {**args, "query": f"{query} {bounds}".strip()}
    if COUNT.search(topic) and not re.search(r"\b(?:summari[sz]e|list|show|read out)\b", topic, re.I):
        result["count_only"] = True
    if re.search(r"\b(?:read and unread|unread and read)\b", topic, re.I):
        result["unread_only"] = False
        result["query"] = re.sub(r"(?i)(?<!\S)is:(?:unread|read)\b", "", result["query"]).strip()
    elif re.search(r"\bunread\b", topic, re.I):
        result["unread_only"] = True
    return result
