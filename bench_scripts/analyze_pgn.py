#!/usr/bin/env python3
"""PGN forensic analyzer for fastchess output.

Parses `{+0.20/17 0.351s}` style eval/depth/time comments and reports per-engine
averages, plus a split at a chosen fullmove boundary to catch clock starvation.

Usage: python analyze_pgn.py <pgn> [--split 30]

PARSING (rewritten 2027-01-01, see docs/research/bench-infra-audit.md)
--------------------------------------------------------------------
The old `parse_moves` counted whitespace tokens before each `{comment}` and
called that the ply number.  Three independent errors:

  1. Earlier comments were counted as moves.  The segment before the k-th
     comment contains the k-1 previous `{score/depth time}` comments, so every
     comment added 2 phantom plies: ply(k) = real_ply(k) + 2(k-1).  On
     bench_logs/v03i_deep_vs_sf19_blitz_blitz.pgn (5062 commented plies over 40
     games) the analyzer reported 2524 + 2538 samples with a mean depth of
     21.66 for sf19, and clock_curve.py found NO samples at fullmove 10 or 40.
  2. `[FEN]` / `[SetUp "1"]` were ignored.  Every game of the Stockfish match
     starts from a 3-move opening position (`4. g3 ...`, fullmove 4, white to
     move), so the start move number and the side to move have to come from the
     FEN.  Ignoring it shifts the side-to-move by nothing but the fullmove by 3.
  3. `fullmove = (ply + 1) // 2 + 1` was off by one on top of that (ply 1, the
     white move of fullmove 1, mapped to fullmove 2), so the --split early/late
     boundary was one full move late even for a game starting at move 1.

The counters now read real move tokens:
  * primary: python-chess (`chess.pgn`), which applies SetUp/FEN, honours the
    move numbers, takes only the mainline (variations dropped) and hands back
    the comment attached to each move;
  * fallback (python-chess missing): a token scanner that skips `{...}` and
    `(...)` (nested) and derives the side to move and starting fullmove from the
    FEN.
Both paths expose `iter_games(path) -> (headers, [Move])`, with
`Move.ply` (1-based), `Move.side` ('w'/'b'), `Move.fullmove` (real PGN fullmove
number) and `Move.comment`.  If a PGN has `[PlyCount]`, `len(moves)` matches it
(tested).
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import defaultdict

try:  # primary parser
    import chess
    import chess.pgn

    HAVE_PYTHON_CHESS = True
    BACKEND = f"python-chess {chess.__version__}"
except Exception:  # pragma: no cover - exercised via the fallback tests
    chess = None  # type: ignore[assignment]
    HAVE_PYTHON_CHESS = False
    BACKEND = "built-in scanner (python-chess not installed)"

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
RESULTS = ("1-0", "0-1", "1/2-1/2", "*")
MOVE_NUMBER_RE = re.compile(r"^\d+\.+$")


class Move:
    """One mainline move with the position context it was played in."""

    __slots__ = ("ply", "side", "fullmove", "comment")

    def __init__(self, ply: int, side: str, fullmove: int, comment: str = ""):
        self.ply = ply  # 1-based index inside this game
        self.side = side  # 'w' or 'b' (side that MADE this move)
        self.fullmove = fullmove  # PGN fullmove number of this move
        self.comment = comment or ""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Move(ply={self.ply}, {self.fullmove}{self.side}, {self.comment!r})"


def _fen_start(fen: str):
    """(side to move, fullmove number) from a FEN, defaulting to ('w', 1)."""
    parts = fen.split()
    side = "b" if len(parts) > 1 and parts[1] == "b" else "w"
    try:
        fullmove = int(parts[5]) if len(parts) > 5 else 1
    except ValueError:
        fullmove = 1
    if fullmove < 1:
        fullmove = 1
    return side, fullmove


def _scan_body(body: str):
    """Yield ('comment', text) / ('tok', token) for a PGN movetext body.

    Skips `(...)` variations (nested to any depth), braces `{...}`, `;` line
    comments, so nothing inside a comment or a variation is ever read as a move.
    """
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        if ch == "{":
            j = body.find("}", i + 1)
            if j == -1:
                j = n
            yield "comment", body[i + 1 : j]
            i = j + 1
        elif ch == ";":
            j = body.find("\n", i)
            if j == -1:
                j = n
            yield "comment", body[i + 1 : j]
            i = j
        elif ch == "(":
            depth = 0
            j = i
            while j < n:
                if body[j] == "(":
                    depth += 1
                elif body[j] == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            i = j
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < n and not body[j].isspace() and body[j] not in "{}()":
                j += 1
            yield "tok", body[i:j]
            i = j


def moves_from_body(body: str, start_side: str = "w", start_fullmove: int = 1):
    """Mainline moves of a movetext body, comments attached to the move they follow."""
    side = start_side
    fullmove = start_fullmove
    ply = 0
    pending = None
    out = []
    for kind, val in _scan_body(body):
        if kind == "comment":
            if pending is not None:
                piece = val.strip()
                if piece:
                    pending.comment = (pending.comment + " " + piece).strip() if pending.comment else piece
            continue
        tok = val
        if tok in RESULTS or MOVE_NUMBER_RE.match(tok) or tok.startswith("$"):
            continue  # result token, move number, NAG
        ply += 1
        mv = Move(ply, side, fullmove)
        out.append(mv)
        pending = mv
        if side == "w":
            side = "b"
        else:
            side = "w"
            fullmove += 1
    return out


def _node_comment(node) -> str:
    """Comment text of a python-chess child node.

    python-chess 2.x dropped `ChildNode.comment` in favour of `comments`
    (a list); 1.x only has `comment`.  Read whichever exists.
    """
    comments = getattr(node, "comments", None)
    if comments:
        return " ".join(comments).strip()
    return (getattr(node, "comment", "") or "").strip()


def _moves_from_game(game) -> list:
    """python-chess mainline moves -> [Move] (variations dropped)."""
    board = game.board()  # already honours SetUp/FEN
    out = []
    ply = 0
    node = game
    while node.variations:
        node = node.variations[0]
        mv = node.move
        if mv is None:
            break
        ply += 1
        out.append(
            Move(
                ply,
                "w" if board.turn == chess.WHITE else "b",
                board.fullmove_number,
                _node_comment(node),
            )
        )
        board.push(mv)
    return out


def _split_headers_body(block: str):
    headers = {}
    body_lines = []
    in_body = False
    for line in block.splitlines():
        if not in_body and line.startswith("[") and line.rstrip().endswith("]"):
            m = re.match(r'^\[(\w+) "([^"]*)"\]$', line.strip())
            if m:
                headers[m.group(1)] = m.group(2)
                continue
        if not in_body and not line.strip():
            in_body = True
            continue
        in_body = True
        body_lines.append(line)
    return headers, "\n".join(body_lines)


def _iter_games_fallback(path: str):
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    for block in re.split(r"(?=^\[Event )", text, flags=re.M):
        if not block.lstrip().startswith("[Event "):
            continue
        headers, body = _split_headers_body(block)
        fen = headers.get("FEN")
        side, fullmove = ("w", 1)
        if fen:
            # [SetUp "1"] is what makes [FEN] authoritative; a bare [FEN] is
            # non-standard but fastchess writes both, so honour it either way.
            side, fullmove = _fen_start(fen)
        yield headers, moves_from_body(body, side, fullmove)


def iter_games(path: str):
    """Yield (headers dict, [Move]) for every game in a PGN file."""
    if HAVE_PYTHON_CHESS:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                headers = dict(game.headers)
                if not headers:
                    continue
                yield headers, _moves_from_game(game)
    else:
        yield from _iter_games_fallback(path)


def parse_games(path: str):
    """Backwards-compatible alias: yields (headers, moves)."""
    yield from iter_games(path)


def parse_comment(comment: str):
    """`-0.01/16 0.605s[, Black mates]` -> (depth, seconds).

    Returns (None, None) when the comment carries no time field (e.g. an
    adjudication note with no search data).  depth is None if the comment has
    no `/N` part.
    """
    head = comment.split(",", 1)[0].strip()
    parts = head.split()
    if len(parts) != 2:
        return None, None
    sd, tm = parts
    if not tm.endswith("s"):
        return None, None
    try:
        t = float(tm[:-1])
    except ValueError:
        return None, None
    depth = None
    if "/" in sd:
        try:
            depth = int(sd.split("/", 1)[1])
        except ValueError:
            depth = None
    return depth, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("--split", type=int, default=30, help="fullmove boundary for early/late split")
    ap.add_argument("--backend", choices=("auto", "builtin"), default="auto",
                    help="force the built-in scanner instead of python-chess (self-check)")
    args = ap.parse_args()

    global HAVE_PYTHON_CHESS, BACKEND
    if args.backend == "builtin" and HAVE_PYTHON_CHESS:
        HAVE_PYTHON_CHESS = False
        BACKEND = "built-in scanner (forced with --backend builtin)"

    stats = defaultdict(lambda: defaultdict(list))
    results = defaultdict(lambda: [0, 0, 0])  # W L D per engine
    games = 0
    plies = 0
    unfinished = 0

    for headers, moves in iter_games(args.pgn):
        games += 1
        plies += len(moves)
        white = headers.get("White", "W")
        black = headers.get("Black", "B")
        res = headers.get("Result", "*")
        if res == "1-0":
            results[white][0] += 1
            results[black][1] += 1
        elif res == "0-1":
            results[black][0] += 1
            results[white][1] += 1
        elif res == "1/2-1/2":
            results[white][2] += 1
            results[black][2] += 1
        else:
            unfinished += 1

        for mv in moves:
            engine = white if mv.side == "w" else black
            depth, t = parse_comment(mv.comment)
            if t is None:
                continue
            stats[engine]["t"].append(t)
            if depth is not None:
                stats[engine]["d"].append(depth)
                if mv.fullmove >= args.split:
                    stats[engine]["t_late"].append(t)
                    stats[engine]["d_late"].append(depth)
                else:
                    stats[engine]["t_early"].append(t)
                    stats[engine]["d_early"].append(depth)

    print(f"=== {args.pgn} ===")
    print(f"parser: {BACKEND}; games={games} plies={plies} unfinished={unfinished}; "
          f"split at fullmove {args.split}")
    for eng in sorted(results):
        w, l, d = results[eng]
        print(f"  {eng:24s} +{w} -{l} ={d}   ({w + l + d} games)")
    print()
    print(f"{'engine':24s} {'n':>6s} {'avg_t':>8s} {'max_t':>8s} {'avg_d':>7s} "
          f"| {'early_d':>7s} {'late_d':>7s} {'late_t':>8s}")
    for eng in sorted(stats):
        s = stats[eng]
        if not s["t"]:
            continue
        print(
            f"{eng:24s} {len(s['t']):6d} {statistics.mean(s['t']):8.3f} {max(s['t']):8.2f} "
            f"{statistics.mean(s['d']) if s['d'] else 0:7.2f} | "
            f"{statistics.mean(s['d_early']) if s['d_early'] else 0:7.2f} "
            f"{statistics.mean(s['d_late']) if s['d_late'] else 0:7.2f} "
            f"{statistics.mean(s['t_late']) if s['t_late'] else 0:8.3f}"
        )


if __name__ == "__main__":
    main()
