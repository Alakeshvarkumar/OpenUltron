"""Calculator command and display checks. No desktop actions or model calls."""

import unittest
from unittest.mock import Mock, patch

from ultron.server import calculator as calc
from ultron.server import ultron_brain as brain


def turns(*lines):
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(lines)
    ]


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(brain, "_DRAFTS", {}))
        self.enterContext(patch.object(brain, "_tools_off", return_value=set()))
        self.enterContext(patch.object(brain, "desktop_control_enabled", return_value=True))
        self.enterContext(patch("ultron.owner_lock.allowed", return_value=True))
        self.enterContext(patch.object(brain, "log_action"))
        self.enterContext(patch("ultron.server.assistant_tools.is_own_echo", return_value=False))
        self.tool = self.enterContext(
            patch.object(brain, "_run_tool", return_value="Opened calculator.")
        )
        self.ui = self.enterContext(
            patch.object(calc, "enter_and_verify", return_value="Calculator shows 5 × 5 = 25.")
        )

    def test_screenshot_follow_up_waits_for_real_operands(self):
        opening = "Open calculator and do some mathematical calulations"
        messages = turns(opening, "What calculations would you like to perform?",
                         "Perform multiplication")
        reply, pending = brain.reply("test", messages)
        self.assertFalse(pending)
        self.assertEqual(reply, "Which two numbers should I multiply in Calculator?")
        self.tool.assert_not_called()
        self.ui.assert_not_called()
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "5 and 5"}]
        answer, _ = brain.reply("test", messages)
        self.assertIn("5 × 5 = 25", answer)
        self.ui.assert_called_once_with(calc.Calculation("5", "×", "5"))

    def test_missing_numbers_never_guess(self):
        for question in ("Perform multiplication", "multiply 5 by", "multiply 5"):
            self.assertIn("Which two numbers", brain.reply("test", turns(question))[0])
        self.tool.assert_not_called()
        self.ui.assert_not_called()

    def test_explicit_operations_and_scope(self):
        for phrase, result in [
            ("Open Calculator and multiply 5 by 5", "5 × 5"),
            ("five times five in Calculator", "5 × 5"),
            ("Open calculator and add 12 and 30", "12 + 30"),
            ("subtract 2 from 18 in Calculator", "18 − 2"),
            ("Calculator-ல 15 / 3 பண்ணு", "15 ÷ 3"),
        ]:
            task, app = calc.request(turns(phrase))
            self.assertTrue(app)
            self.assertEqual(task.expression, result)
        for text, result in [
            ("5 x 5", "25"), ("0.2 + 0.1", "0.3"), ("10 / 4", "2.5"),
            ("subtract 6 from 2", "-4"), ("8 / 0", "undefined"),
        ]:
            self.assertIn(result, brain.reply("test", turns(text))[0])
        self.tool.assert_not_called()
        self.ui.assert_not_called()
        for phrase in (
            "don't multiply 5 by 5", "How does multiplication work?",
            "5 and 5", "5 * 5 and close Chrome", "Volume 50", "5**100",
        ):
            self.assertIsNone(calc.request(turns(phrase)))

    def test_spoken_app_calculation_waits_for_confirmation(self):
        def speak(text):
            return brain._spoken_answer(
                brain._ReplyRequest(conversation_id="test", spoken=True, messages=turns(text))
            )

        with patch("ultron.voice_id.active", return_value=False):
            self.assertIn("confirm action", speak("multiply 5 by 5 in calculator"))
            speak("cancel")
            self.ui.assert_not_called()
            self.assertIn("confirm action", speak("multiply 5 by 5 in calculator"))
            self.tool.assert_not_called()
            self.assertIn("25", speak("confirm action"))
            self.ui.assert_called_once()

    def test_respects_disabled_tools_and_failure(self):
        with patch.object(brain, "_tools_off", return_value={"desktop_click"}):
            self.assertIn("off", brain.reply("test", turns("5 x 5 in Calculator"))[0])
        self.tool.assert_not_called()
        self.ui.side_effect = RuntimeError("display unavailable")
        result, _ = brain.reply("test", turns("5 x 5 in Calculator"))
        self.assertIn("couldn't verify", result)
        self.assertNotIn("25", result)


class ButtonTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(calc.time, "sleep"))
        self.operation = calc.Calculation("5", "×", "5")
        self.keys = ["clearButton", "num5Button", "multiplyButton", "num5Button", "equalButton"]
        self.controls = {key: Mock() for key in self.keys}
        self.controls["CalculatorResults"] = Mock(Name="Display is 25")
        self.controls["CalculatorExpression"] = Mock(Name="Expression is 5 × 5 =")
        self.pressed = []
        for key in set(self.keys):
            invoke = self.controls[key].GetInvokePattern.return_value.Invoke
            invoke.side_effect = lambda k=key: self.pressed.append(k) or True

    def test_full_sequence(self):
        result = calc._enter(self.operation, self.controls)
        self.assertEqual(self.pressed, self.keys)
        self.assertIn("5 × 5 = 25", result)

    def test_screenshot_mismatch_is_reported(self):
        self.controls["CalculatorResults"].Name = "Display is 55"
        result = calc._enter(self.operation, self.controls)
        self.assertIn("shows 55", result)
        self.assertIn("couldn't verify", result)
        self.assertNotIn("= 25", result)

    def test_missing_button_no_partial_input(self):
        del self.controls["multiplyButton"]
        self.assertIn("couldn't find", calc._enter(self.operation, self.controls))
        self.assertFalse(self.pressed)

    def test_uncertain_or_incomplete_display(self):
        self.controls["CalculatorExpression"].Name = "5 ×"
        self.assertIn("couldn't verify", calc._enter(self.operation, self.controls))
        self.assertIsNone(calc._read_number("Display is 25 + 30"))
        self.assertIsNone(calc._read_number("Cannot divide by zero"))
        self.assertEqual(calc._read_number("Display is 1,250"), 1250)
