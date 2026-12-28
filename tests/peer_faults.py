"""Hold two real mock-worker replies across eviction, Stop and peer reuse."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from random import Random

from tests import reactor
from tests.crtc import tokens
from tests.peer_cache import LIMIT, WIDTH, peer_nodes
from tests.reactor_worker import sample


def exercise(host, worker, seed):
    rng = Random(seed)
    # Port indices in SPLIT_PEER. Each schedule overlaps a peer import
    # with a different part of a D-only prefix's trip through P and back.
    lane = (9, 2, 1)[seed % 3]
    stop_peer = seed % 2 == 0
    disconnect = seed % 4 >= 2
    with peer_nodes(host, worker, split=True, split_donor=True, watch=(lane,)) as (_, a, b):
        local, remote = rng.sample(range(1, 10000), 2)
        short = tokens((local,))[:-rng.randrange(1, LIMIT)]
        generated = reactor.expected_tokens(short, LIMIT)
        assert sample(b.port, 1, short, LIMIT) == generated
        b.idle(decode_spills=1, spills=0)
        prefix = (short + generated)[:WIDTH]
        donor = tokens((remote,)) + [777]
        assert sample(a.port, 1, donor, LIMIT) == reactor.expected_tokens(donor, LIMIT)
        a.idle(spills=1)
        for node in a, b:
            assert reactor.request_json(node.port, "POST", "/drop_gpu") == {"dropped": True}

        local_prompt = prefix + rng.choices(range(1000), k=rng.randrange(WIDTH + 1, 4 * WIDTH))
        prompts = {2: local_prompt, 3: donor}
        victim, survivor = (3, 2) if stop_peer else (2, 3)
        order = rng.sample(list(prompts), 2)
        release = rng.sample(list(prompts), 2)
        print(f"seed={seed} lane={lane} issue={order} release={release} stop={victim} disconnect={disconnect}",
              flush=True)
        gates = {2: b.watched[0], 3: b.gate}
        streams = {}
        with ExitStack() as stack:
            holds = {rid: stack.enter_context(ExitStack()) for rid in order}
            for rid in order:
                holds[rid].enter_context(gates[rid].pause(imported=True if rid == 3 else None))
                request = (b.hinted(rid, donor, a) if rid == 3 else
                           reactor.generate(b.port, rid, local_prompt, LIMIT))
                streams[rid] = stack.enter_context(request)
                gates[rid].wait()
            if disconnect:
                streams[victim].close()
            else:
                reactor.cancel(b.port, victim, streams[victim])
            held = reactor.wait_metrics(b.port, active=2, peer_pending=1, cancelled=1, terminals=2)
            assert held["pinned"] > 0 and held["committed"] >= held["pinned"], held
            assert reactor.request_json(b.port, "POST", "/drop_gpu", status=409) == {}
            # Wait for an observable state change, otherwise the OS could
            # deliver both replies together and erase the requested order.
            first, last = release
            holds[first].close()
            if first == 3:
                reactor.wait_metrics(b.port, peer_pending=0)
            else:
                reactor.wait_metrics(b.port, active=1, peer_pending=1)
            holds[last].close()
            reactor.check_events(streams[survivor], survivor, reactor.expected_tokens(prompts[survivor], LIMIT))
        after = b.idle(cancelled=1, terminals=3, stale=0, peer_imports=int(not stop_peer))
        if stop_peer:
            assert after["dp_pages"] == 1 and after["decode_restores"] == 1, after
        # Neither a stale hint nor a recycled destination may resurrect a
        # cancelled copy. Recheck both histories after dropping all GPU hits.
        assert reactor.request_json(b.port, "POST", "/drop_gpu") == {"dropped": True}
        for rid in order:
            prompt = prompts[rid] + [rng.randrange(1000)]
            with b.hinted(rid + 2, prompt, a, source=a.epoch - 1) as stream:
                reactor.check_events(stream, rid + 2, reactor.expected_tokens(prompt, LIMIT))
        b.idle(terminals=5, cancelled=1, stale=0, peer_imports=after["peer_imports"])
        a.idle(terminals=1, stale=0, peer_exports=1)
        a.drain()
        b.drain()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()
    if not __debug__ or args.seeds < 1:
        parser.error("assertions and at least one seed are required")
    for seed in range(args.start, args.start + args.seeds):
        exercise(args.host.resolve(), args.worker.resolve(), seed)
