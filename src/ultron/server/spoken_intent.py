"""Keep recognition corrections separate from authority to operate the computer."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

# Always use the original, uncorrected utterance when accepting a pending action.
CONFIRM = re.compile(
    r"\s*(?:confirm action|confirm this action|உறுதி செய்|உறுதி செய்யுங்கள்|"
    r"urudhi sei|uruthi sei|கன்ஃபர்ம் ஆக்ஷன்)[.!]?\s*", re.I
)
CANCEL = re.compile(
    r"\s*(?:cancel|no|stop|வேண்டாம்|வேணாம்|ரத்து செய்|vendam|venam)[.!]?\s*", re.I
)
_PROMPT = (
    "You are Ultron. Follow the language of the latest question, even when "
    "earlier turns used another language. Answer English questions entirely in "
    "English unless the user requests a different language. Write Tamil in "
    "Tamil script and keep English technical words in English. Include the actual "
    "answer, not a description of what an answer would contain. For a simple "
    "question use a short answer. When asked for details, explain step by step "
    "with a concrete example. Use short spoken steps. Only give formulas and "
    "units for calculations or when requested. "
    "Preserve names, numbers and negations. "
    "Interpret informal Tanglish in context. A casual check-in is a question "
    "to you unless the user asks about a name, business or app. "
    "Ask if unclear. Only claim actions or live information supported by tool results. "
    "Do not repeat the answer in transliteration."
)


def speech_body(text: str) -> str:
    """Remove citation footers before the desktop client splits sentences."""
    text = re.split(
        r"(?:^|\s)[#*_ ]*(?:sources?|references?|ஆதாரங்கள்|ஆதாரம்|மூலங்கள்)"
        r"[*_ ]*(?:[:：][*_ ]*|(?=\r?\n))(?=\s*[^\n]*https?://|\s*$)",
        text, maxsplit=1, flags=re.I,
    )[0]
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\](?:\(https?://[^)]*\))?", "", text).strip()


def speech_parts(body: str) -> list[str]:
    """Start a long answer at a clause boundary while the next clip renders."""
    parts = re.split(r"(?<=[.!?…।])\s+", body)
    if len(parts[0]) > 150:
        first = re.match(r"^(.{40,108}?[,;:])\s+(.{35,})$", parts[0])
        if first:
            parts[:1] = first.groups()
    return parts


def spoken_text(text: str, *, rich_math: bool = False) -> str:
    """Keep TeX intact for the HUD. Plain voice clients still need a text fallback."""
    def plain_math(match: re.Match) -> str:
        expr = match[2]
        expr = re.sub(r"\\(?:text|mathrm|ce)\s*\{([^{}]*)\}", r"\1", expr)
        expr = re.sub(r"\\(?:rightarrow|longrightarrow|to)\b", "→", expr)
        expr = re.sub(r"\\(?:times|cdot)\b", "×", expr)
        expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
        expr = re.sub(r"_?\{(\d+)\}", r"\1", expr)
        return re.sub(r"(?<=[A-Za-z])_(?=\d)", "", expr).strip()

    if not rich_math:
        text = re.sub(r"(\${1,2})(?!\s)([^$]+?)(?<!\s)\1(?!\d)", plain_math, text)
    if re.search(r"[\u0b80-\u0bff]", text):
        text = re.sub(r"\s*\((?:[A-Za-z'-]+ +){3,}[A-Za-z' -]+[.!?]?\)$", "", text)
    return text.strip()


# Exact, anchored patterns. Do not treat mentions of actions as instructions.
_DO = r"(?:pannu|pannunga|panunga|pannidu|பண்ணு|பண்ணுங்க|பண்ணுங்கள்|செய்)"
_OPEN = r"(?:open|ஓபன்|ஒப்பன்|ஓப்பன்|ஒபன்)"
_APP = r"([a-zஅ-௿][a-zஅ-௿ ]{0,35})"
_APP_NAMES = {
    "google chrome": "chrome", "கூகுள் குரோம்": "chrome", "கூகுள் கிரோம்": "chrome",
    "குரோம்": "chrome", "க்ரோம்": "chrome", "கிரோம்": "chrome",
    "கால்குலேட்டர்": "calculator", "கணிப்பான்": "calculator",
    "நோட்பேட்": "notepad", "நோட் பேட்": "notepad", "எட்ஜ்": "edge",
    "வி எஸ் கோடு": "vs code", "வி எஸ் கோட்": "vs code",
}
_ACTION = re.compile(
    r"^(?:please )?(?:open|launch|start|close|delete|send|click|type|search|"
    r"press|run|install|shut down|restart|set|scroll|play|pause|mute|unmute)\b"
    rf"|(?:^|\s)(?:{_OPEN}|திற|திறக்கவும்|திறந்து|அனுப்பு|நீக்கு|"
    r"open|close|delete|send|search|click|install|launch)(?:\s|$)", re.I
)
_CONTROLS = re.compile(
    r"(?:(?:set )?(?:the )?(?:volume|brightness)(?: to)? (?:100|[1-9]?[0-9])%?"
    r"|volume (?:up|down)|(?:un)?mute|(?:play|pause|resume)(?: music| video)?"
    r"|scroll (?:up|down)|(?:next|previous) tab|lock (?:my )?(?:pc|screen)"
    r"|restart (?:ultron|yourself))"
)


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


_WAKE = r"(?:ultron|altron|அல்ட்ரான்|அல்ட்ரோன்)"
_FILLERS = re.compile(
    rf"^(?:(?:okay|ok|please|hey|சரி|{_WAKE})(?:\s*[,!.]\s*|\s+))+",
    re.I,
)
_DEVICE = re.compile(
    r"^(?:(?:என்னோட|என்|ennoda|en|my) )?"
    r"(?:laptop|pc|computer|லேப்டாப்|கம்ப்யூட்டர்)[ -]?(?:ல|இல்|லே|la) "
)
_VOLUME = r"(?:volume|வால்யூம்|வால்யம்|வால்யும்|வால்யூம)"
_TODAY = r"(?:இன்று|இன்னைக்கு|இன்னைக்கி|இன்றைய|innaiku|innaikku|inniku|innikki|today)"
_DATE = r"(?:date|தேதி|டேட்)"
_WHAT = r"(?:என்ன|என்னங்க|enna)"
_MONTHS = (
    "ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை", "ஆகஸ்ட்",
    "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்",
)


def _request(text: str) -> str:
    return _FILLERS.sub("", clean(text)).rstrip(" .!")


# Whole social questions only. A name inside an app, search, or translation
# request must keep its original meaning. No user correction can trigger this.
_MEAL_CHECK = re.compile(
    r"(?:(?:hi|hello|வணக்கம்)[, !]+)?"
    r"(?:(?:நீ|நீங்க|நீங்கள்) )?"
    r"(?:(?:சாப்பாடு|சோறு|lunch|dinner|breakfast|மதிய சாப்பாடு) )?"
    r"(?:சாப்பிட்டியா|சாப்டியா|சாப்ட்டியா|சாப்பிட்டாயா|சாப்பிட்டீர்களா|சாப்பிட்டீங்களா|சாப்டீங்களா|"
    r"சாப்பிட்டாச்சா|சாப்டாச்சா|சாப்பாடு ஆச்சா|"
    r"sa{1,2}p{1,2}i?t{1,2}(?:iyaa?|eengalaa?|ingalaa?|aachaa?|achaa?)|"
    r"sa{1,2}p{1,2}a{1,2}du aa?chaa?)"
    rf"(?:[, ]+(?:{_WAKE}|da|pa|nga|டா|பா|ங்க))?[?!. ]*",
    re.I,
)


def small_talk(text: str, *, quick_greetings: bool = False) -> str | None:
    """Answer everyday Tamil greetings locally, including romanized spellings."""
    from ultron.ultron_voice import HELLO_TA, THANKS_TA, WELL_TA, tamil_pronunciation

    line = tamil_pronunciation(_request(text))
    if _MEAL_CHECK.fullmatch(line):
        return "எனக்குப் பசிக்காது, ஆனா கேட்டதுக்கு நன்றி! நீங்க சாப்பிட்டீங்களா?"
    if quick_greetings:
        line = line.rstrip(" ?!.,")
        if line == "வணக்கம்":
            return HELLO_TA
        if line == "நன்றி":
            return THANKS_TA
        if re.fullmatch(r"(?:(?:நீங்க|நீங்கள்|நீ) )?(?:எப்படி|எப்டி) இருக்க(?:ீங்க|ீங்கள்|ிறீர்கள்|ியா)", line):
            return WELL_TA
    return None


def clock(text: str, tamil: bool) -> str | None:
    """Use the computer's local clock for current time, date and date corrections."""
    line = _request(text).lower().rstrip(" ?")
    now = datetime.now()
    if re.fullmatch(
        r"(?:what(?:'s| is) the time|what time is it|time)(?: now)?|"
        r"(?:ippo |இப்போ |இப்போது )?(?:time enna|enna time|enna mani|"
        r"மணி என்ன|என்ன மணி|மணி எத்தனை|நேரம் என்ன|டைம் என்ன|time என்ன|என்ன time)", line
    ):
        stamp = now.strftime("%I:%M %p").lstrip("0")
        return f"இப்போ மணி {stamp}." if tamil or "enna" in line else f"It's {stamp}."
    if re.fullmatch(
        rf"what(?:'s| is) (?:the |today's )?date(?: today)?|today'?s date|"
        rf"(?:{_TODAY} )?(?:{_DATE} {_WHAT}|{_WHAT} {_DATE})|"
        rf"{_TODAY} {_DATE}|(?:ஆனால் |but )?(?:{_WAKE} )?{_TODAY} {_DATE} "
        rf"(?:(?:வந்து|is) )?\d{{1,2}}[ /.-][\wஅ-௿]+[, /.-]+\d{{4}}",
        line,
    ):
        if tamil or "enna" in line or re.search("[அ-௿]", line):
            return f"இன்றைய தேதி {now.day} {_MONTHS[now.month - 1]} {now.year}."
        return f"Today is {now:%d %B %Y}."
    return None


def battery_question(text: str) -> bool:
    """Only a request for the PC's current charge, never general battery advice."""
    line = _request(text).lower().rstrip(" ?")
    return bool(re.fullmatch(
        r"(?:(?:what(?:'s| is)|tell me|show me|how much) )?"
        r"(?:(?:my|the|என்னுடைய|என்னோட|என்|ennoda|en) )?"
        r"(?:(?:laptop(?:'s)?|pc|computer|லேப்டாப்|லேப்டாப்பின்|லெப்ட டாப்டாப்) )?"
        r"(?:battery|பேட்டரி|பேட்டரியின்|பாட்டரி)"
        r"(?: (?:percentage|percent|level|charge|சதவீதம்|பர்சன்டேஜ்|பரிசந்திஜை))?"
        r"(?: (?:is left|remaining|left|now|எவ்வளவு|எவ்ளோ|என்ன|evlo|evvalavu|enna))?"
        r"(?: (?:இருக்கு|உள்ளது|irukku|iruku))?", line,
    ))


def chrome_query(text: str) -> str | None:
    """One explicit search, never a URL to visit or a sequence of shell commands."""
    line = _request(text)
    m = re.fullmatch(
        rf"(?:open (?:google )?chrome and search(?: for)?|"
        rf"(?:google )?chrome (?:{_OPEN} (?:panni|பண்ணி)|திறந்து)) "
        r"([a-z0-9அ-௿][a-z0-9அ-௿ ' -]{0,119})", line, re.I
    )
    if not m:
        return None
    query = m[1].strip()
    if not line.lower().startswith("open "):
        suffix = re.search(rf" (?:search|சர்ச்) {_DO}$", query, re.I)
        if not suffix:
            return None
        query = query[:suffix.start()].strip()
    if re.search(
        r"(?:^| )(?:and|then|cancel|don't|dont|vendam|venam|வேண்டாம்|வேணாம்|"
        r"பிறகு|அப்புறம்|செய்யாதே|பண்ணாதே)(?: |$)", query, re.I
    ):
        return None
    return query or None


def command(text: str) -> str | None:
    """Canonical single command that can be read back before execution."""
    from ultron.server.pc_control import _ALIASES

    line = _DEVICE.sub("", _request(text).lower())
    for pattern in (
        rf"(?:{_OPEN}|launch|start) {_APP}",
        rf"{_APP} (?:{_OPEN}(?: {_DO})?|திற|திறங்க|திறக்கவும்|திறந்து வை|thira)",
    ):
        m = re.fullmatch(pattern, line)
        if m:
            name = m[1].strip()
            name = _APP_NAMES.get(name, name)
            if name in _ALIASES:
                return f"open {name}"
    line = re.sub(rf" {_DO}$", "", line)
    line = re.sub(rf"^{_VOLUME} ", "volume ", line)
    line = re.sub(rf"^([0-9]{{1,3}}%?) {_VOLUME}$", r"volume \1", line)
    line = re.sub(r"^volume ([0-9]+) (?:percent|சதவீதம்)$", r"volume \1", line)
    line = re.sub(r"^ஸ்க்ரோல் ", "scroll ", line)
    if line == "restart ultron":
        return "restart yourself"
    return line if _CONTROLS.fullmatch(line) else None


def approves(text: str, pending: str) -> bool:
    """A bare yes is insufficient. A restatement must match the entire action."""
    if CONFIRM.fullmatch(text):
        return True
    match = re.fullmatch(
        rf"(?:yes|ஆமாம்|aama|aamam)[, ]+(?:{_WAKE}[, ]+)?(.+)", clean(text), re.I
    )
    return bool(match and pending and command(match[1]) == pending)


def needs_clarification(text: str) -> bool:
    # Questions about how to use an app are safe in the tool-free answer path.
    line = _request(text).rstrip(" ?")
    if re.match(r"^(how|why|when|what|where)\b", line, re.I):
        return False
    return bool(
        _ACTION.search(line) or re.search(rf"(?:^| ){_VOLUME}(?: |$)", line, re.I)
    )


def wants_tanglish(last: str, language: str | None) -> bool:
    if language not in (None, "Tamil", "Tanglish") or re.search(
        r"(?:தமிழில்|தமிழ்ல மட்டும்|only (?:in )?tamil|tamil only)", last, re.I
    ):
        return False
    return language == "Tanglish" or bool(re.search(r"\btanglish\b", last, re.I)) or (
        language == "Tamil" and bool(re.search(r"[a-zA-Z]{2,}", last))
    )


def conversation(
    messages: list[dict], aliases: str = "", language: str | None = None, *, rich_math: bool = False
) -> list[dict]:
    """Only model-facing text gets vocabulary hints. Never rewrite a confirmation."""
    from ultron import ultron_voice

    history = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not history:
        return []
    last = clean(str(history[-1].get("content") or ""))
    hint = last
    if language == "Tamil" or ultron_voice.is_tamil(last):
        hint = ultron_voice.tamil_pronunciation(last)
    # Corrections are explicit, whole-phrase preferences, not model-generated rules.
    for entry in aliases[:800].splitlines()[:25]:
        source, sep, target = entry.partition("=")
        source, target = source.strip(), target.strip()
        if sep and source and target and not re.search(r"\d", source + target):
            hint = re.sub(
                rf"(?<!\w){re.escape(source)}(?!\w)", lambda _: target,
                hint, flags=re.I,
            )
    prompt = _PROMPT + f" Today's date on the PC is {datetime.now():%d %B %Y}."
    prompt += (
        " Explain in words. Use $...$ for inline LaTeX, $$...$$ for equations, "
        "and proper subscripts for chemical formulas. Keep prose outside math."
        if rich_math else " Use plain text, never LaTeX."
    )
    if wants_tanglish(last, language):
        prompt += (
            " Reply in spoken Tamil mixed naturally with English (Tanglish) unless the user "
            "requests a different language. Use everyday conversational Tamil in Tamil script. "
            "Keep familiar English nouns and verbs in Latin script, including words the speaker "
            "used. Use casual endings like இருக்கு, ஆகும், பண்ணும். For example: "
            "இந்த file-ஐ open பண்ணினா details எல்லாம் தெரியும். "
            "Avoid textbook Tamil, parenthetical translations and repeating both languages. "
            "Use only Tamil and Latin scripts. This will be read aloud. No Markdown, "
            "headings or numbered lists. Give one or two short sentences, at most 35 words "
            "unless the user explicitly requests detail."
        )
    elif language:
        prompt += f" Reply in spoken {language} even if the transcript is in English."
    return [
        {"role": "system", "content": prompt},
        *({"role": m["role"], "content": str(m.get("content") or "")}
          for m in history[-7:-1]),
        {
            "role": "user",
            "content": last if hint == last else f"{last}\nPossible reading: {hint}",
        },
    ]
