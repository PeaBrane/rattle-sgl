"""Compare known visible spans with the stream after every synthetic token."""
import random
from unittest import TestCase

from runtime.chat import CLOSE_THINK, Completion


class Thinking(TestCase):
    def test_chunk_and_nesting_invariance(self):
        rng = random.Random(413)
        for case in range(320):
            level = rng.choice(("off", "low", "high"))
            forced = level == "low"
            answer = rng.choice(("10 🧮", "x < y", "line one\nline two", "café", "北"))
            wrapped = rng.choice((True, False))
            parts = []
            if wrapped:
                if forced:
                    parts.append("discard before wrapper")
                parts.append("<response>")
            for char in answer:
                depth = rng.randrange(4)
                for _ in range(depth):
                    parts.append(rng.choice(("<think>", "< THINK >", "<Think why='x'>")) + "secret")
                for _ in range(depth):
                    parts.append(rng.choice(("</think>", "< / THINK >")))
                parts.append(char)
            if wrapped:
                parts.append("</response>discard")
            if wrapped or not forced:
                parts.append("</think>")
            raw = "".join(parts)
            pieces = []
            while raw:
                width = rng.randrange(1, 20)
                pieces.append(raw[:width])
                raw = raw[width:]
            with self.subTest(case=case):
                self.replay(level, pieces, answer)

    def replay(self, level, pieces, expected):
        tokens = dict(enumerate(pieces, 100))
        vocab = {CLOSE_THINK: "</think>", 1: "x", **tokens}
        turn = Completion(lambda ids: "".join(vocab[i] for i in ids), 384, level)
        if level == "low":
            for _ in range(48):
                turn.append(1)
            close, _ = turn.select(1, {0}, 30)
            turn.append(close)
        elif level != "off":
            turn.append(1)
            turn.append(CLOSE_THINK)
        seen = ""
        for token in tokens:
            turn.append(token)
            text = turn.fields["text"]
            self.assertTrue(text.startswith(seen) and expected.startswith(text), (seen, text, pieces))
            self.assertFalse(turn.fields.get("thinking"))
            self.assertNotIn("secret", turn.fields.get("reasoning", ""))
            seen = text
        turn.finish()
        self.assertEqual(turn.fields["text"], expected)

    def test_invalid_closers_cannot_release_hidden_text(self):
        for invalid in ("</think attr>", "</think/>", "</think <think>", "</thi", "< / THINK "):
            with self.subTest(invalid=invalid):
                self.replay("off", ["yes<think>", invalid, "secret"], "yes")

    def test_cutoff_in_a_partial_marker_does_not_swallow_the_forced_close(self):
        for fragment in ("<thi", "</think", "<think attr", "< / thi"):
            with self.subTest(fragment=fragment):
                vocab = {1: "start", 2: fragment, CLOSE_THINK: "</think>", 3: "OK"}
                turn = Completion(lambda ids: "".join(vocab[i] for i in ids), 20, "medium")
                turn.append(1)
                turn.append(2)
                token, _ = turn.select(3, {0}, 5)
                turn.append(token)
                turn.append(3)
                turn.finish()
                self.assertEqual(turn.fields, dict(reasoning="start", reasoning_end="time",
                                                  thinking=False, text="OK"))
