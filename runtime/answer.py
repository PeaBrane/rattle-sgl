"""Separate Nemotron's initial reasoning from a single, append-only answer."""
import re


_TAG = re.compile(r"<\s*(?:(/)\s*)?((?ai:think|response))(?=[\s/>])")
_PREFIX = re.compile(r"<\s*(?:/\s*)?([A-Za-z]*)")


class Answer:
    def __init__(self, thinking):
        self.thinking = thinking
        self.reasoning = ""
        self.text = ""
        self._raw = ""
        self._pending = ""
        self._draft = None
        self._depth = 0
        self._echoed = False
        self._wrapped = False
        self._ended = False

    def _write(self, piece):
        if self._depth or self._ended:
            return
        if self.thinking:
            self.reasoning += piece
        elif self._draft is not None:
            self._draft += piece
        else:
            self.text += piece

    def _tag(self, name, closing, forced):
        if name == "think":
            if not closing:
                # The template already opened reasoning. Some models echo it.
                if self.thinking and not self._echoed and not self.reasoning.strip() and not self._depth:
                    self._echoed = True
                else:
                    self._depth += 1
            elif self._depth and not (self.thinking and forced):
                self._depth -= 1
            elif self.thinking:
                self.thinking = False
                if forced:
                    # A forced delimiter can land mid-sentence. Until the model
                    # marks its own boundary, this may still be scratch work.
                    self._draft = ""
            elif self._draft is not None:
                self._draft = ""
            return
        if self.thinking or self._depth:
            return
        if not closing:
            self._wrapped = True
            self._draft = None
        elif self._wrapped:
            self._ended = True

    def update(self, decoded, *, forced=False):
        if not decoded.startswith(self._raw):
            raise ValueError("The model revised already decoded text.")
        # A scheduler-injected close must not complete an unfinished tag.
        rest = ("" if forced else self._pending) + decoded[len(self._raw):]
        self._raw = decoded
        self._pending = ""
        while rest and not self._ended:
            plain, bracket, tail = rest.partition("<")
            self._write(plain)
            if not bracket:
                break
            rest = bracket + tail
            tag = _TAG.match(rest)
            if tag:
                end = rest.find(">")
                nested = rest.find("<", 1)
                if nested >= 0 and (end < 0 or nested < end):
                    # A broken close cannot authorize publication. Process
                    # the nested tag on its own, even across token boundaries.
                    if not tag[1] and tag[2].lower() == "think":
                        self._depth += 1
                    rest = rest[nested:]
                    continue
                if end < 0:
                    self._pending = rest
                    break
                if not tag[1] or not rest[tag.end():end].strip():
                    self._tag(tag[2].lower(), bool(tag[1]), forced)
                rest = rest[end + 1:]
                continue
            prefix = _PREFIX.fullmatch(rest)
            if prefix and any(name.startswith(prefix[1].lower()) for name in ("think", "response")):
                self._pending = rest
                break
            self._write(bracket)
            rest = tail

    def finish(self):
        # A short prefix at EOF may be a literal comparison, e.g. "x < t".
        prefix = _PREFIX.fullmatch(self._pending)
        if not self.thinking and prefix and len(prefix[1]) <= 1:
            self._write(self._pending)
        if self._draft is not None:
            self.text = self._draft
