import asyncio

from poisoned_pawn.game import events as ev
from poisoned_pawn.server.feed import GameFeed


def turn(seq):
    return ev.TurnStart(seq=seq)


def end(seq):
    return ev.GameEnd(seq=seq, status="finished", termination="checkmate", plies=4)


async def collect(feed, after=0, keepalive=None, limit=100):
    out = []
    async for e in feed.follow(after, keepalive=keepalive):
        out.append(e)
        if len(out) >= limit:
            break
    return out


async def test_replays_then_follows_live_until_game_end():
    feed = GameFeed()
    feed.on_event(turn(1))
    reader = asyncio.create_task(collect(feed))
    await asyncio.sleep(0)
    feed.on_event(turn(2))
    await asyncio.sleep(0)
    feed.on_event(end(3))
    events = await asyncio.wait_for(reader, 1)
    assert [e.seq for e in events] == [1, 2, 3]
    assert feed.closed and feed.last_seq == 3


async def test_after_seq_skips_seen_events():
    feed = GameFeed()
    for e in (turn(1), turn(2), end(3)):
        feed.on_event(e)
    assert [e.seq for e in await collect(feed, after=2)] == [3]
    assert await collect(feed, after=3) == []


async def test_keepalive_yields_none_while_idle():
    feed = GameFeed()
    events = await asyncio.wait_for(collect(feed, keepalive=0.01, limit=2), 1)
    assert events == [None, None]


async def test_many_readers_see_the_same_events():
    feed = GameFeed()
    readers = [asyncio.create_task(collect(feed)) for _ in range(3)]
    await asyncio.sleep(0)
    feed.on_event(turn(1))
    feed.on_event(end(2))
    results = await asyncio.wait_for(asyncio.gather(*readers), 1)
    assert all([e.seq for e in r] == [1, 2] for r in results)
