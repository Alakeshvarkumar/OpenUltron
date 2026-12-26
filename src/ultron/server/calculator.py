"""Two-operand Calculator requests. Never infer missing numbers from chat history."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from decimal import Decimal

_OPS = {
    "×": ("multiply", "multiplication", "பெருக்க"),
    "+": ("add", "addition", "கூட்ட"),
    "−": ("subtract", "subtraction", "கழிக்க"),
    "÷": ("divide", "division", "வகுக்க"),
}
_APP = r"(?:the )?(?:windows )?(?:calculator|கால்குலேட்டர்|கணிப்பான்)(?: app)?"
_OPEN = rf"(?:open|launch|start) {_APP}"
_NUMBER = r"([0-9]{1,12}(?:\.[0-9]{1,6})?)"
_PAIR = rf"{_NUMBER}\s*(?:,|and|by|with|மற்றும்)\s*{_NUMBER}"
_INFIX = re.compile(
    rf"{_NUMBER}\s*(times|multiplied by|into|plus|minus|divided by|[x*×+−/÷-])\s*{_NUMBER}"
)
_SYMBOL = {
    "times": "×", "multiplied by": "×", "into": "×", "x": "×", "*": "×",
    "plus": "+", "minus": "−", "-": "−", "divided by": "÷", "/": "÷",
}


@dataclass(frozen=True)
class Calculation:
    left: str
    op: str
    right: str

    @property
    def expression(self) -> str:
        return f"{self.left} {self.op} {self.right}"

    def result(self) -> Decimal:
        a, b = Decimal(self.left), Decimal(self.right)
        if self.op == "×":
            return a * b
        if self.op == "+":
            return a + b
        if self.op == "−":
            return a - b
        if self.op == "÷":
            return a / b
        raise ValueError("Unsupported operator")


def _question(op: str, app: bool, tamil: bool) -> str:
    verb, _, ta = _OPS[op]
    if tamil:
        prefix = "Calculator-ல் " if app else ""
        return f"{prefix}எந்த இரண்டு எண்களை {ta} வேண்டும்?"
    suffix = " in Calculator" if app else ""
    return f"Which two numbers should I {verb}{suffix}?"


def _parse(line: str) -> Calculation | None:
    if m := _INFIX.fullmatch(line):
        return Calculation(m[1], _SYMBOL.get(m[2], m[2]), m[3])
    for op, (verb, noun, _) in _OPS.items():
        if op == "−" and (m := re.fullmatch(rf"subtract {_NUMBER} from {_NUMBER}", line)):
            return Calculation(m[2], op, m[1])
        if m := re.fullmatch(rf"(?:{verb}|{noun} of) {_PAIR}", line):
            return Calculation(m[1], op, m[2])
    return None


def request(messages: list[dict], tamil: bool = False) -> tuple[Calculation | str, bool] | None:
    """A calculation or clarification plus whether the user requested the desktop app."""
    turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not turns or turns[-1]["role"] != "user":
        return None
    raw = str(turns[-1].get("content") or "").strip()
    tamil = tamil or bool(re.search(r"[\u0b80-\u0bff]", raw))
    line = " ".join(raw.lower().split()).rstrip(".!? ")
    line = re.sub(r"^(?:(?:ultron|altron|please|okay|அல்ட்ரான்)[, ]+)+", "", line)
    digits = "zero one two three four five six seven eight nine ten".split()
    line = re.sub(
        r"\b(?:" + "|".join(digits) + r")\b", lambda m: str(digits.index(m[0])), line
    )
    previous = str(turns[-2].get("content") or "").strip() if (
        len(turns) > 1 and turns[-2]["role"] == "assistant"
    ) else ""
    # A pair of numbers alone answers only the immediately preceding question.
    if pair := re.fullmatch(_PAIR, line):
        for op in _OPS:
            for app in (True, False):
                if previous in (_question(op, app, False), _question(op, app, True)):
                    return Calculation(pair[1], op, pair[2]), app
        return None

    previous_user = next(
        (str(m.get("content") or "") for m in reversed(turns[:-1]) if m["role"] == "user"),
        "",
    )
    app = bool(
        re.match(rf"^(?:please )?{_OPEN}(?:[ .!,]|$)", previous_user.strip(), re.I)
        or any(previous == _question(op, True, ta) for op in _OPS for ta in (False, True))
    )
    if m := re.fullmatch(rf"{_OPEN}(?: and |, | to )(.+)", line):
        app, line = True, m[1]
    elif m := re.fullmatch(rf"(.+?) (?:in|using|on) {_APP}", line):
        app, line = True, m[1]
    elif m := re.fullmatch(rf"{_APP}(?:-ல|ல| ல| la|ல்|-ல்) (.+)", line):
        app, line = True, m[1]

    if app and re.fullmatch(
        r"(?:do|perform|make) (?:some |a )?(?:mathematical |math )?cal(?:c)?ulations?", line
    ):
        return "Calculator-ல் என்ன கணக்கு செய்ய வேண்டும்?" if tamil else (
            "What calculation should I enter in Calculator?"
        ), True

    line = re.sub(r"^(?:perform|do|calculate|compute) (?:a |the )?", "", line)
    line = re.sub(r" (?:பண்ணு|பண்ணுங்க|pannu|pannunga|செய்)$", "", line)
    for op, (verb, noun, ta) in _OPS.items():
        if line in {verb, noun, ta, noun + " calculation"} or re.fullmatch(
            rf"(?:{verb}|{noun} of) {_NUMBER}(?: by| and| with)?", line
        ):
            return _question(op, app, tamil), app
    calc = _parse(line)
    if calc is None:
        return None
    if calc.op == "÷" and Decimal(calc.right) == 0:
        return ("பூஜ்ஜியத்தால் வகுக்க முடியாது." if tamil else "Division by zero is undefined."), False
    return calc, app


_BUTTONS = {
    "×": "multiplyButton", "+": "plusButton", "−": "minusButton",
    "÷": "divideButton", ".": "decimalSeparatorButton",
}


def _read_number(name: str) -> Decimal | None:
    # Ignore the localized "Display is" prefix, but never accept a substring
    # of an expression, error message or a differently grouped decimal.
    value = name.strip().replace("−", "-").replace("\u00a0", " ")
    match = re.fullmatch(
        r"[^0-9+−=.,-]*(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)",
        value,
    )
    return Decimal(match[1].replace(",", "")) if match else None


def _enter(calc: Calculation, controls: dict) -> str:
    """Resolve every button before changing the display. No global keystrokes."""
    keys = ["clearButton"]
    for char in calc.left + calc.op + calc.right:
        keys.append(f"num{char}Button" if char.isdigit() else _BUTTONS[char])
    keys.append("equalButton")
    display = controls.get("CalculatorResults")
    if display is None or not all(key in controls for key in keys):
        return "I couldn't find all the Calculator controls. Try Standard mode."
    presses = [controls[key].GetInvokePattern() for key in keys]
    if not all(presses):
        return "Calculator didn't expose all the buttons I need."
    for press in presses:
        if not press.Invoke():
            return "Calculator didn't accept a button press. I couldn't verify the result."

    expected = calc.result()
    for _ in range(16):
        observed = _read_number(display.Name)
        history = controls.get("CalculatorExpression")
        # When available, require the completed expression as well. A stale
        # operand can coincide with the result (e.g. 1 × 5).
        if observed == expected and (history is None or "=" in (history.Name or "")):
            return f"Calculator shows {calc.expression} = {observed:f}."
        time.sleep(0.05)
    if observed is not None and observed != expected:
        return (
            f"Calculator shows {observed:f}. I couldn't verify {calc.expression} "
            f"in the app. My calculation gives {expected:f}."
        )
    return f"I couldn't verify {calc.expression} on the Calculator display."


def enter_and_verify(calc: Calculation) -> str:
    """Use only the Calculator window's own accessibility controls."""
    import psutil
    import uiautomation as auto

    from ultron.server import desktop_control

    with auto.UIAutomationInitializerInThread():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            hwnd = desktop_control.app_window("calculator")
            if hwnd:
                win = auto.ControlFromHandle(hwnd)
                executable = psutil.Process(win.ProcessId).name().lower()
                if executable not in {"calculatorapp.exe", "applicationframehost.exe"}:
                    return "I couldn't identify the Windows Calculator window."
                controls = {}
                for index, (control, _) in enumerate(auto.WalkControl(win, maxDepth=20)):
                    if index > 400:
                        break
                    key = control.AutomationId
                    if key and not control.IsOffscreen:
                        controls[key] = control
                if "CalculatorResults" in controls and "equalButton" in controls:
                    return _enter(calc, controls)
            time.sleep(0.15)
    return "I couldn't read Windows Calculator. Is it in Standard mode?"
