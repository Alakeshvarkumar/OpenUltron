"""Local, explicit fact commands. Only a server-side proposal can be committed."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
from contextlib import closing
from dataclasses import dataclass

from ultron.server import spoken_intent, ultron_safety as safety

_THIS = r"(?:this|that|it|this fact|that fact|idha[i]?|itha[i]?|adha[i]?|atha[i]?|இதை|அதை|இத|அத)"
_MEM = r"(?:memory(?:[ -]?(?:la|le|il|lendhu|la irundhu))?|மெமரி(?:ல|லே|யில்|லிருந்து)?|நினைவில்|நினைவிலிருந்து)"
_DO = r"(?:pann?i?k+(?:o+|a)|pannu|sei|பண்ணி?க்?கோ|பண்ணு|செய்)"
_END = re.compile(
    rf"(?:^|\s)(?:(?P<memory>{_MEM})\s+)?(?:"
    rf"(?P<forget>forget(?:\s+{_DO})?|(?:delete|remove)\s+{_DO}|maran(?:thu|dhu)(?:vidu|du|tu)|மறந்(?:துவிடு|துடு)|நீக்கு)|"
    rf"(?P<update>(?:update|அப்டேட்)\s*{_DO}|maathu|மாற்று)|"
    rf"(?P<save>(?:save|remember|add|சேவ்)\s*{_DO}|"
    r"(?:nyabagam|gnabagam|nyabagathula|ஞாபகம்|ஞாபகத்தில்|நினைவில்|நினைவுல)\s*"
    r"(?:vech+[uia]k+o+|vach+[uia]k+o+|vai|வை|வச்சுக்கோ|வெச்சுக்கோ|வைத்துக்கொள்)))$", re.I,
)
_SENSITIVE = re.compile(
    r"\b(?:password|passcode|otp|pin code|api[ _-]?key|access token|private key|credit card|"
    r"secret key|kadavuchol)\b|கடவுச்சொல்|பாஸ்வேர்ட்|ஓடிபி|ரகசிய எண்|[\x00-\x1f\u202a-\u202e\u2066-\u2069]", re.I,
)
_NEGATIVE = re.compile(
    r"\b(?:do not|don['’]?t|never)\s+(?:save|remember|forget|update|store)|"
    r"\b(?:venam|vendam|pannatha|pannadhe)\b|வேண்டாம்|வேணாம்|பண்ணாத", re.I,
)
_SUBJECT = r"(?:my|en|ennoda|என்|என்னோட|எனது)"
_KEYS = {
    "favorite color": r"(?:favou?rite|fav|pidich[ae]|பிடித்த|பிடிச்ச|விரும்பும்)\s+(?:colou?r|நிறம்|கலர்)",
    "name": r"name|peyar|peru|பெயர்|பேரு",
    "city": r"(?:home )?city|ooru|ஊர்|நகரம்",
    "birthday": r"birthday|பிறந்தநாள்",
}
_FIELD = re.compile(
    rf"^(?:{_SUBJECT}|நான்|எனக்கு)?\s*(?P<key>{'|'.join(_KEYS.values())})"
    r"(?:\s+(?:(?:is now|is|now|ஆக)\s+)?(?P<value>.+))?$", re.I,
)
_GENERIC = re.compile(rf"^{_SUBJECT}\s+(.{{1,60}}?)\s+(?:is|=|:)\s+(?:now\s+)?(.+)$", re.I)


def safe(text: str) -> bool:
    return bool(text.strip()) and not _SENSITIVE.search(text) and not safety.looks_secret(text)


def clean(text: str) -> str:
    return " ".join(text.split()).strip(" ,;:.!?")


def norm(text: str) -> str:
    return clean(unicodedata.normalize("NFKC", text)).casefold()


def field(text: str) -> tuple[str, str]:
    text = norm(text)
    if m := re.fullmatch(r"i (?:now )?live in (.+)", text):
        return "city", m[1]
    if m := _FIELD.fullmatch(text):
        key = next(k for k, p in _KEYS.items() if re.fullmatch(p, m["key"]))
        return key, m["value"] or ""
    if m := _GENERIC.fullmatch(text):
        return m[1], m[2]
    return "", text


def identity(text: str) -> tuple[str, str]:
    key, value = field(text)
    return (key, value) if value else ("", norm(text))


@dataclass(frozen=True)
class Command:
    verb: str
    subject: str
    value: str = ""


def parse(text: str) -> Command | None:
    """Recognize user imperatives, never search a document for embedded instructions."""
    if len(text) > 2000:
        return Command("unsafe", "") if re.match(r"(?:remember|forget|update memory)\b", text, re.I) else None
    s = re.sub(r"^(?:ultron[ ,]+)?(?:please\s+)?", "", text.strip(), flags=re.I).rstrip(".!? ")
    if not s or re.fullmatch(r"(?:remember|forget) my voice(?: please)?", s, re.I):
        return None
    if _NEGATIVE.search(s) and re.search(r"remember|forget|memory|மெமரி|நினைவ|nyabagam|ஞாபக", s, re.I):
        return Command("cancelled", "")
    if re.fullmatch(r"(?:what do you remember about me|recall(?: all| everything)?|(?:list|show) (?:my )?(?:saved )?(?:facts|memories))", s, re.I):
        return Command("list", "")
    if m := re.fullmatch(r"(?:what(?:'s| is)|tell me) (my .+)", s, re.I):
        key, value = field(m[1])
        if key and not value:
            return Command("lookup", m[1])
    if m := re.fullmatch(rf"((?:{_SUBJECT}|எனக்கு) .+?)\s+(?:enna|என்ன)", s, re.I):
        if field(m[1])[0]:
            return Command("lookup", m[1])
    if m := re.fullmatch(r"(?:change|update) (my .+?|this|that|it) to (.+)", s, re.I):
        if not field(m[1])[0] and s.lower().startswith("change my "):
            return None
        return Command("update", m[1], clean(m[2]))
    if m := re.fullmatch(r"update (my .+? is .+)", s, re.I):
        return Command("save", m[1])
    if m := re.fullmatch(r"(?:remember this|save this|keep in mind|note down|note that|yaad rakh)[ ,:]+(.+)", s, re.I):
        return Command("save", clean(m[1]))
    if re.fullmatch(r"(?:save|update)(?: this)? (?:in |to )?(?:your |my )?memory", s, re.I):
        return Command("save", "")
    if m := re.fullmatch(r"(?:save|store|update|add|delete|remove)\s+(.+?)\s+(?:in|to|from) (?:your |my )?memory", s, re.I):
        return Command("forget" if s.lower().startswith(("delete", "remove")) else "save", clean(m[1]))
    if m := re.fullmatch(r"(?:can you |could you )?(remember|forget|bhool|update (?:your |my )?memory)(?:[ ,:]+(?:that |with )?(.+))?", s, re.I):
        return Command("forget" if m[1].lower() in {"forget", "bhool"} else "save", clean(m[2] or ""))
    if m := re.fullmatch(r"(.+?)[.,! ]+(?:please )?(remember|forget) (?:this|that)", s, re.I):
        return Command("forget" if m[2].lower() == "forget" else "save", clean(m[1]))
    if m := _END.search(s):
        subject = clean(s[:m.start()])
        # Require a memory cue for generic actions such as deleting a file.
        if not m["memory"] and not field(subject)[0]:
            if m["update"] or re.search(r"delete|remove|நீக்கு|add|save|சேவ்", m[0], re.I):
                return None
        subject = re.sub(rf"(?:^|[ ,.!]+)(?:(?:nu|என்று|ன்னு)|{_THIS})$", "", subject, flags=re.I)
        if m["update"] and re.search(r"\s+(?:ah|aa|ஆக|ஆ)$", subject, re.I):
            key, value = field(subject)
            if key and value:
                subject = re.sub(r"\s+(?:ah|aa|ஆக|ஆ)$", "", subject, flags=re.I)
        return Command("forget" if m["forget"] else "save", clean(subject))
    return None


def language(text: str) -> int:
    if re.search(r"[\u0b80-\u0bff]", text):
        return 1
    return 2 if re.search(r"\b(?:en|ennoda|idha|itha|adha|atha|nyabagam|gnabagam|urudhi|uruthi|"
                          r"vech\w+|vach\w+|maran\w+|pann\w*|maathu|enna)\b", text, re.I) else 0


_MESSAGES = {
    "saved": ("Memory saved.", "நினைவில் சேமித்தேன்.", "Memory la save panniten."),
    "updated": ("Memory updated.", "நினைவைப் புதுப்பித்தேன்.", "Memory update panniten."),
    "forgotten": ("Memory removed.", "நினைவிலிருந்து நீக்கிட்டேன்.", "Memory la irundhu remove panniten."),
    "duplicate": ("Already saved. No changes.", "ஏற்கனவே நினைவில் இருக்கு.", "Already memory la irukku."),
    "cancelled": ("No memory changed.", "நினைவில் மாற்றம் செய்யவில்லை.", "Memory la edhuvum maathala."),
    "missing": ("Which fact do you mean? Please say the full detail.", "எந்தத் தகவல்? முழுசாகச் சொல்லுங்க.", "Endha detail? Muzhusa sollunga."),
    "ambiguous": ("Several memories match. Say the exact fact.", "பல தகவல்கள் இருக்கு. எது என்று தெளிவா சொல்லுங்க.", "Neraya matches irukku. Exact detail sollunga."),
    "unsafe": ("Use one short fact without secrets.", "ரகசியம் இல்லாமல் சுருக்கமாகச் சொல்லுங்க.", "Secrets illama short ah sollunga."),
    "blocked": ("Memory unavailable. Check owner access and tools on this PC.", "நினைவக அனுமதிகளைச் சரிபாருங்க.", "PC la memory permissions check pannunga."),
    "stale": ("Memory changed or expired. Please ask again.", "மறுபடியும் கேளுங்க. நினைவு மாறியிருக்கலாம்.", "Memory change aayirukku. Thirumba kelunga."),
    "full": ("Saved facts are full. Remove one first.", "முதலில் ஒரு நினைவை நீக்குங்க.", "Oru memory remove pannunga."),
    "error": ("I couldn't access memory. Try again.", "நினைவகத்தை அணுக முடியவில்லை.", "Memory access aagala. Thirumba try pannunga."),
}


@dataclass(frozen=True)
class Result:
    status: str
    text: str
    reference: tuple[int, float] | None = None

    def event(self) -> dict:
        event = {"type": "memory", "status": self.status}
        if self.status in {"saved", "updated", "forgotten", "duplicate", "cancelled"}:
            event["notice"] = self.text
        return event


def result(status: str, lang: int) -> Result:
    return Result(status, _MESSAGES[status][lang])


@dataclass(frozen=True)
class Fact:
    id: int
    text: str
    ts: float
    indexed: bool = False


@dataclass(frozen=True)
class Proposal:
    command: Command
    old: Fact | None
    new: str
    offline: bool
    lang: int

    def preview(self) -> Result:
        old = self.old.text if self.old else ""
        if not self.new:
            prompt = (f'Forget “{old}”?', f'“{old}” மறந்துடவா?', f'“{old}” marandhudava?')
        elif old:
            prompt = (f'Replace “{old}” with “{self.new}”?', f'“{old}” என்பதை “{self.new}” என்று மாற்றவா?',
                      f'“{old}” ku badhila “{self.new}” nu maathava?')
        else:
            prompt = (f'Save “{self.new}” to memory?', f'“{self.new}” நினைவில் வைக்கவா?', f'“{self.new}” memory la save pannava?')
        confirm = (" Say confirm action or cancel.", " உறுதி செய் அல்லது வேண்டாம் என்று சொல்லுங்க.", " Urudhi sei illa venam nu sollunga.")
        return Result("pending", prompt[self.lang] + confirm[self.lang])


def context(messages: list[dict]) -> str:
    """Only the preceding user turn. Never scrape a model reply, page, or tool output."""
    for msg in reversed(messages[:-1]):
        if msg.get("role") != "user":
            continue
        text = str(msg.get("content") or "").strip()
        if (text.endswith("?") or parse(text) or spoken_intent.CONFIRM.fullmatch(text)
                or spoken_intent.CANCEL.fullmatch(text) or re.fullmatch(r"yes|send|no|ok", text, re.I)):
            return ""
        return text
    return ""


def ensure(con: sqlite3.Connection) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS local_facts (id INTEGER PRIMARY KEY, fact TEXT UNIQUE, ts REAL)")


def _resolve(con, cmd: Command, offline: bool, lang: int) -> Proposal | Result:
    table = "local_facts" if offline else "memory"
    facts = [Fact(*row) for row in con.execute(f"SELECT id, fact, ts FROM {table}")]
    if cmd.verb == "list":
        visible = [f.text for f in facts if safe(f.text)]
        return Result("found", "\n".join(visible) if visible else "No saved facts.")
    key, value = field(cmd.subject)
    if cmd.verb in ("update", "forget", "lookup") and not key:
        key = re.sub(rf"^{_SUBJECT}\s+", "", norm(cmd.subject))
    wanted = identity(cmd.subject)
    exact = [f for f in facts if identity(f.text) == wanted]
    matches = exact or [f for f in facts if key and field(f.text)[0] == key]
    if not matches and cmd.verb in {"forget", "update", "replace"} and con.execute(
        "SELECT 1 FROM kv WHERE k='ultron_chat_memory' AND v='1'"
    ).fetchone():
        # Only an exact message or a unique named field. Never delete search hits.
        indexed = [Fact(i, text, ts, True) for i, text, ts, source in
                   con.execute("SELECT rowid, text, ts, source FROM chat_recall")
                   if source.startswith("local_") == offline and len(text) <= 300]
        exact = [f for f in indexed if identity(f.text) == wanted]
        matches = exact or [f for f in indexed if key and field(f.text)[0] == key]
    if not matches and cmd.verb == "forget":
        words = re.sub(rf"^{_SUBJECT}\s+", "", norm(cmd.subject))
        if len(words) >= 3 and words not in ("all", "everything", "memory"):
            matches = [f for f in facts if f" {words} " in f" {norm(f.text)} "]
    if len(matches) > 1:
        return result("ambiguous", lang)
    old = matches[0] if matches else None
    if old and not safe(old.text):
        return result("unsafe", lang)
    if cmd.verb != "save" and not old:
        return result("missing", lang)
    if cmd.verb == "lookup":
        return Result("found", old.text, (old.id, old.ts))
    new = cmd.subject
    if cmd.verb == "forget":
        if not exact and field(cmd.subject)[0] and value:
            return result("missing", lang)
        new = ""
    elif cmd.verb == "update":
        new = f"{cmd.subject} is {cmd.value}"
    elif cmd.verb == "replace":
        if not exact or not cmd.value:
            return result("missing", lang)
        new = cmd.value
    elif key and not value:
        return result("missing", lang)
    if new:
        if len(new) > 300 or not safe(new):
            return result("unsafe", lang)
        new_key = field(new)[0]
        for fact in facts:
            if identity(fact.text) == identity(new):
                return Result("duplicate", _MESSAGES["duplicate"][lang], (fact.id, fact.ts))
            if new_key and fact != old and field(fact.text)[0] == new_key:
                return result("ambiguous", lang)
        if (not old or old.indexed) and len(facts) >= 200:
            return result("full", lang)
    return Proposal(cmd, old, new, offline, lang)


def propose(cmd: Command, messages: list[dict], offline: bool, lang: int,
            recent: tuple[int, float, float] | None = None) -> Proposal | Result:
    if cmd.verb in {"cancelled", "unsafe"}:
        return result(cmd.verb, lang)
    subject = cmd.subject
    contextual = not subject or re.fullmatch(_THIS, subject, re.I)
    if contextual and cmd.verb != "list":
        subject = context(messages)
    try:
        with closing(safety.db()) as con:
            ensure(con)
            if cmd.verb == "list":
                return _resolve(con, cmd, offline, lang)
            if not subject and recent and cmd.verb in ("forget", "update"):
                table = "local_facts" if offline else "memory"
                row = con.execute(f"SELECT fact FROM {table} WHERE id=? AND ts=?", recent[:2]).fetchone()
                if not row or time.monotonic() - recent[2] > 300:
                    return result("stale", lang)
                subject = row[0]
            if not subject:
                return result("missing", lang)
            if not safe(subject) or len(subject) > 300 or _NEGATIVE.search(subject):
                return result("unsafe", lang)
            if contextual and cmd.verb == "update":
                key = field(subject)[0]
                if not key:
                    return _resolve(con, Command("replace", subject, cmd.value), offline, lang)
                subject = "My " + key
            return _resolve(con, Command(cmd.verb, subject, cmd.value), offline, lang)
    except (OSError, sqlite3.Error):
        return result("error", lang)


def remove_copies(con, texts, offline: bool) -> None:
    """Remove exact normalized copies from the opt-in index, never the transcript."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='chat_recall'").fetchone():
        return
    keys = {identity(t) for t in texts if t}
    rows = con.execute("SELECT rowid, text, source FROM chat_recall")
    ids = [(i,) for i, text, source in rows if source.startswith("local_") == offline and identity(text) in keys]
    con.executemany("DELETE FROM chat_recall WHERE rowid=?", ids)


def commit(p: Proposal) -> tuple[Result, Fact | None]:
    table = "local_facts" if p.offline else "memory"
    try:
        with closing(safety.db()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            if _resolve(con, p.command, p.offline, p.lang) != p:
                return result("stale", p.lang), None
            ts = time.time()
            if not p.new:
                if not p.old.indexed:
                    con.execute(f"DELETE FROM {table} WHERE id=?", (p.old.id,))
                fact, status = None, "forgotten"
            elif p.old and not p.old.indexed:
                con.execute(f"UPDATE {table} SET fact=?, ts=? WHERE id=?", (p.new, ts, p.old.id))
                fact, status = Fact(p.old.id, p.new, ts), "updated"
            else:
                row = con.execute(f"INSERT INTO {table}(fact, ts) VALUES (?, ?)", (p.new, ts))
                fact, status = Fact(row.lastrowid, p.new, ts), "updated" if p.old else "saved"
            remove_copies(con, [p.old.text if p.old else "", p.new], p.offline)
        return result(status, p.lang), fact
    except (OSError, sqlite3.Error):
        return result("error", p.lang), None
