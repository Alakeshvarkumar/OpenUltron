"""Extract a website and an unrestricted information question from a user turn.

No page, model response or search snippet is parsed as a command. Opening a
browser and reading a public site are separate operations.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx

from ultron.security.ssrf import is_private_ip
from ultron.server import spoken_intent as speech

_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = rf"(?:{_LABEL}\.)+(?:[a-z]{{2,63}}|xn--[a-z0-9-]{{2,59}})"
_ADDRESS = re.compile(
    rf"(?<![\w@./-])(?:https?://)?{_DOMAIN}(?![\w-]|\.\w)(?:[/?#][^\s]*)?", re.I
)
_SITE = r"(?:web ?site|site|வெப்சைட்|இணையதளம்)"
_BROWSER = r"(?:google )?chrome"
_OPEN = speech._OPEN
_DENY = re.compile(
    r"(?:^|[\s,])(?:don't|dont|do not|never|cancel|vendam|venam|வேண்டாம்|வேணாம்|"
    r"பண்ணாதே|செய்யாதே|திறக்காதே)(?:[,.!? ]|$)", re.I,
)
_EXTRA_ACTION = re.compile(
    r"(?:^|[,;] | (?:and|then|அப்புறம்) )(?:click|delete|close|install|download|"
    r"run|send|purchase|buy|submit|sign in|log in|open|type|press|அனுப்பு|நீக்கு)(?: |$)", re.I,
)
_REFERENCE = re.compile(
    r"^(?:(?:in|on|from|using) )?(?:this|that|the|same|அந்த|இந்த) "
    r"(?:web ?site|wensite|site|page|இணையதளம்|வெப்சைட்)(?:[- ]?(?:ல|இல்|la))?[, ]+(.+)$", re.I
)


@dataclass(frozen=True)
class Request:
    target: str  # A normalized URL or the name the user gave.
    question: str
    launch: bool

    @property
    def url(self) -> str | None:
        return normalize_url(self.target)


def normalize_url(value: object) -> str | None:
    """Parse public web URLs only. DNS is checked immediately before use."""
    if not isinstance(value, str) or len(value) > 1500 or re.search(r'[\s\\<>"\x00-\x1f\x7f]', value):
        return None
    try:
        parts = urlsplit(value if "://" in value else "https://" + value)
        host = (parts.hostname or "").encode("idna").decode().lower()
        if (
            parts.scheme not in {"http", "https"} or parts.username is not None
            or parts.port not in (None, 443 if parts.scheme == "https" else 80)
            or not re.fullmatch(_DOMAIN, host) or len(host) > 253
            or host.endswith((".localhost", ".internal", ".local", ".lan", ".home", ".invalid"))
        ):
            return None
        return str(httpx.URL(urlunsplit((parts.scheme, host, parts.path or "/", parts.query, parts.fragment))))
    except (httpx.InvalidURL, ValueError, UnicodeError):
        return None


def public_addresses(url: str) -> tuple[str, ...]:
    if not normalize_url(url):
        return ()
    try:
        hosts = socket.getaddrinfo(urlsplit(url).hostname, None, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(item[4][0] for item in hosts))
        if any(not ipaddress.ip_address(ip).is_global or is_private_ip(ip) for ip in addresses):
            return ()
        return tuple(sorted(addresses, key=lambda ip: ":" in ip))
    except (ValueError, OSError):
        return ()


def _target(value: str, *, named: bool = False) -> str | None:
    from ultron.server.pc_control import _ALIASES

    value = re.sub(r"^(?:the |official )+", "", value.strip(" ,"), flags=re.I)
    value = re.sub(r"(?:-ஐ| ஐ)$", "", value)
    value = re.sub(rf"^{_SITE} +", "", value, flags=re.I)
    if url := normalize_url(value):
        return url
    name = re.sub(rf"(?:-ஓட| ஓட| oda|'s)? *(?:official )?{_SITE}$", "", value, flags=re.I).strip()
    if name.lower() in _ALIASES or re.fullmatch(r"(?:google )?chrome|browser|the browser", name, re.I):
        return None
    canonical = re.sub(r"(?<=\w)(?: +dot +| +புள்ளி +| *\. *)(?=\w)", ".", name, flags=re.I)
    if url := normalize_url(canonical):
        return url
    if not (named or name != value) or name.lower() in {"this", "that", "a", "any", "my", "localhost"}:
        return None
    if not re.fullmatch(r"[\wஅ-௿][\wஅ-௿ '&-]{0,144}", name) or _EXTRA_ACTION.search(name):
        return None
    if re.search(r"\b(?:app|file|folder|program|settings|browser)\b", name, re.I):
        return None
    return name


def parse(text: str, *, previous: str = "") -> Request | None:
    """Keep the full question, including multiple subjects and requested details."""
    line = speech._request(text)
    if not line or len(line) > 1800 or _DENY.search(line):
        return None
    line = re.sub(r"^(?:could|can|would) you (?:please )?", "", line, flags=re.I)
    line, in_chrome = re.subn(rf"^{_BROWSER}[ -]?(?:ல|இல்|la) ", "", line, flags=re.I)
    line = re.sub(rf"^{_OPEN} {_BROWSER} and (?={_OPEN} |go to |visit |navigate to )", "", line, flags=re.I)
    if speech.command(line) or speech.chrome_query(line):
        return None
    if re.match(r"^(?:find|read|summari[sz]e|check|tell|what|how|where|who|when|which)\b", line, re.I):
        if match := _ADDRESS.search(line):
            if url := normalize_url(match[0].rstrip("?,.!")):
                return Request(url, line, False)
    # Separate the destination from the question without splitting names like
    # "College of Engineering and Technology".
    prefix = re.fullmatch(rf"(?:{_OPEN}|visit|go to|navigate to|browse to) (.+)", line, re.I)
    if prefix:
        dest = re.sub(rf" in {_BROWSER}$", "", prefix[1], flags=re.I)
        question = ""
        if not _target(dest):
            for cut in re.finditer(r"(?:,? (?:and then|and|then) |, )", dest, re.I):
                left = re.sub(rf" in {_BROWSER}$", "", dest[:cut.start()], flags=re.I)
                if _target(left) or not re.search(rf" {_SITE}\b", dest[cut.end():], re.I):
                    question, dest = dest[cut.end():], left
                    break
        target = _target(dest, named=bool(question) or prefix[0].lower().startswith("visit ")
                         or bool(re.match(rf"^{_SITE} ", dest, re.I)))
        if not target and not question and re.fullmatch(r"[\wஅ-௿-]{2,50}", dest):
            from ultron.server.pc_control import _start_menu_shortcuts
            if dest.lower() not in _start_menu_shortcuts():
                target = _target(dest, named=True)
        if target and not _EXTRA_ACTION.search(question):
            return Request(target, question, True)
        return None

    mixed = re.fullmatch(
        rf"(.+?) (?:{_OPEN}(?: (?:{speech._DO}|panni|பண்ணி))?|திற|திறந்து|திறக்கவும்)"
        r"(?:[, ]+(.+))?", line, re.I,
    )
    if mixed and not re.match(r"^(?:when|what|where|how|why|which|who|is|does|can)\b", line, re.I):
        question = mixed[2] or ""
        target = _target(mixed[1], named=bool(in_chrome))
        if re.match(r"^(?:panna|பண்ண|செய்ய) ", question, re.I):
            return None
        if target and not _EXTRA_ACTION.search(question):
            return Request(target, question, True)
        return None

    # Questions about a URL never open another tab. A follow-up only reuses a
    # recently successful lookup in this conversation, never an assistant's guess.
    if match := _REFERENCE.fullmatch(line):
        return Request(previous, match[1], False) if previous else None
    if re.match(rf"(?:{_OPEN}|close|delete|install|send|click|run|download|visit) ", line, re.I):
        return None
    if match := _ADDRESS.search(line):
        raw = match[0].rstrip("?,.!")
        question = (line[:match.start()] + " " + line[match.end():]).strip(", ?")
        if question and (url := normalize_url(raw)):
            return Request(url, line, False)
    # An explicitly named site, or a question addressed to an organization.
    match = re.fullmatch(rf"(.+?) (?:on|at|from|in) (?:the )?(.+? {_SITE})[?]?", line, re.I)
    if not match:
        match = re.fullmatch(
            r"((?i:who|where|when|what|which|how|find|check|list|show|tell)\b.+?) "
            r"(?:at|from|on) ([A-Z][\w&'-]*(?: [A-Z][\w&'-]*){0,8})\??", line,
        )
    if match and (target := _target(match[2], named=True)):
        return Request(target, match[1], False)
    match = re.fullmatch(rf"(.+? {_SITE})(?:[ -]?(?:ல|இல்|la)|,)? (.+)", line, re.I)
    if match and (target := _target(match[1])):
        return Request(target, match[2], False)
    if previous and re.match(r"^(?:what about|how about|and |also |அப்புறம் |அதுல |அதில் )", line, re.I):
        return Request(previous, line, False)
    return None
