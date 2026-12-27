"""Private adapter for the bounded, non-evicting synthetic delta replay."""

import subprocess


class Refused(RuntimeError):
    pass


class Guard:
    def __init__(self, binary, width, receipts):
        self.width = width
        self.receipts = receipts
        self.captures = {}
        self.owners = {}
        self.proc = subprocess.Popen([binary, "--guard", str(width)], text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.proc.stdout.close()
        if self.proc.returncode:
            raise RuntimeError(f"delta guard exited {self.proc.returncode}")

    def _rpc(self, op, conv, state, pages, tokens):
        print(op, conv, state, len(pages), *pages, *tokens, file=self.proc.stdin, flush=True)
        value = int(self.proc.stdout.readline())
        self.receipts.append({"op": op, "conv": conv, "state": state,
                              "pages": list(pages), "accepted": value})
        return value

    def seal(self, row, ids, checkpoint):
        if self._rpc("seal", row.ticket, row.ticket, row.pages, ids) != row.ticket:
            raise RuntimeError("checkpoint registration failed")
        for layer, pair in checkpoint.items():
            for component, value in enumerate(pair):
                self.owners[layer, component, id(value)] = row.ticket, value
        self.captures[row.pages[-1]] = row.ticket, checkpoint, tuple(checkpoint)

    def generation(self, checkpoint, layers, component):
        # A missing layer, mixed capture or unknown tensor produces the invalid generation zero.
        epochs = {self.owners.get((i, component, id(checkpoint[i][component])), (0,))[0]
                  for i in layers if i in checkpoint}
        if len(epochs) != 1 or set(checkpoint) != set(layers):
            return 0
        return epochs.pop()

    def restore(self, row, prompt, *, offered=None):
        if row.start <= 0 or row.start % self.width:
            raise ValueError("expected a nonempty full-page prefix")
        pages = row.pages[:row.start // self.width]
        if len(pages) * self.width != row.start:
            raise ValueError("truncated page table")
        ticket, stored, layers = self.captures[pages[-1]]
        checkpoint = stored if offered is None else offered
        conv = self.generation(checkpoint, layers, 0)
        state = self.generation(checkpoint, layers, 1)
        accepted = self._rpc("check", conv, state, pages, prompt)
        self.receipts[-1]["consumer"] = row.ticket
        if accepted == 0:
            raise Refused("joint prefix rejected")
        if accepted != ticket or accepted >= row.ticket:
            raise RuntimeError("wrong or noncausal capture")
        return checkpoint

    def check_stale(self, row, prompt):
        _, older, _ = min(self.captures.values(), key=lambda item: item[0])
        _, current, _ = self.captures[row.pages[row.start // self.width - 1]]
        stale = {i: (pair[0], older[i][1]) for i, pair in current.items()}
        try:
            self.restore(row, prompt, offered=stale)
        except Refused:
            return
        raise AssertionError("accepted an old recurrent generation with the new convolution")
