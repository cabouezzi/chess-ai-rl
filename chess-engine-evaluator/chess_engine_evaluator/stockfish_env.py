from __future__ import annotations

import collections
import dataclasses
import re
import shutil
import subprocess
from typing import TextIO


_LEGAL_MOVE_RE = re.compile(r"^([a-h][1-8][a-h][1-8][nbrq]?):\s+\d+$")


@dataclasses.dataclass(frozen=True)
class PositionSnapshot:
    fen: str
    repetition_key: str
    halfmove_clock: int
    side_to_move: str
    in_check: bool


@dataclasses.dataclass(frozen=True)
class GameOutcome:
    result: str
    reason: str
    winner: str | None = None


def parse_legal_moves(output: str) -> list[str]:
    moves: list[str] = []

    for raw_line in output.splitlines():
        line = raw_line.strip()
        match = _LEGAL_MOVE_RE.match(line)
        if match:
            moves.append(match.group(1))

    return moves


def parse_fen(output: str) -> str:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("Fen: "):
            return line.removeprefix("Fen: ")

    raise ValueError("Stockfish inspection output did not include a FEN line.")


def parse_checkers(output: str) -> str:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("Checkers:"):
            return line.removeprefix("Checkers:").strip()

    raise ValueError("Stockfish inspection output did not include a Checkers line.")


def normalize_repetition_key(fen: str) -> str:
    fields = fen.split()
    if len(fields) < 4:
        raise ValueError(f"Expected a full FEN string, got: {fen!r}")

    return " ".join(fields[:4])


def halfmove_clock_from_fen(fen: str) -> int:
    fields = fen.split()
    if len(fields) < 5:
        raise ValueError(f"Expected a full FEN string, got: {fen!r}")

    return int(fields[4])


def side_to_move_from_fen(fen: str) -> str:
    fields = fen.split()
    if len(fields) < 2:
        raise ValueError(f"Expected a full FEN string, got: {fen!r}")

    return "white" if fields[1] == "w" else "black"


def build_snapshot(inspect_output: str) -> PositionSnapshot:
    fen = parse_fen(inspect_output)
    return PositionSnapshot(
        fen=fen,
        repetition_key=normalize_repetition_key(fen),
        halfmove_clock=halfmove_clock_from_fen(fen),
        side_to_move=side_to_move_from_fen(fen),
        in_check=bool(parse_checkers(inspect_output)),
    )


class StockfishEnvironment:
    _process: subprocess.Popen[str]
    _history: list[str]
    _repetitions: collections.Counter[str]

    def __init__(self, binary: str = "stockfish") -> None:
        binary_path = shutil.which(binary)
        if binary_path is None:
            raise FileNotFoundError(f"Could not find Stockfish binary on PATH: {binary}")

        self._process = subprocess.Popen(
            [binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._history: list[str] = []
        self._repetitions: collections.Counter[str] = collections.Counter()

        self._initialize_engine()
        self.reset()

    def close(self) -> None:
        if self._process.poll() is None:
            self._send_line("quit")
            self._process.wait(timeout=5)

        if self._process.stdin is not None and not self._process.stdin.closed:
            self._process.stdin.close()

        if self._process.stdout is not None and not self._process.stdout.closed:
            self._process.stdout.close()

    def __enter__(self) -> StockfishEnvironment:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self) -> PositionSnapshot:
        self._history.clear()
        self._sync_position()
        snapshot = self.snapshot()
        self._repetitions = collections.Counter({snapshot.repetition_key: 1})
        return snapshot

    def legal_moves(self) -> list[str]:
        output = self._command_output("go perft 1")
        return parse_legal_moves(output)

    def push(self, move_uci: str) -> PositionSnapshot:
        self._history.append(move_uci)
        self._sync_position()
        snapshot = self.snapshot()
        self._repetitions[snapshot.repetition_key] += 1
        return snapshot

    def move_history(self) -> list[str]:
        return list(self._history)

    def fen(self) -> str:
        return self.snapshot().fen

    def is_in_check(self) -> bool:
        return self.snapshot().in_check

    def snapshot(self) -> PositionSnapshot:
        output = self._command_output("d")
        return build_snapshot(output)

    def outcome(self) -> GameOutcome | None:
        legal_moves = self.legal_moves()
        snapshot = self.snapshot()
        return self.outcome_for(legal_moves, snapshot)

    def outcome_for(
        self,
        legal_moves: list[str],
        snapshot: PositionSnapshot,
    ) -> GameOutcome | None:
        if not legal_moves:
            if snapshot.in_check:
                winner = "black" if snapshot.side_to_move == "white" else "white"
                return GameOutcome(
                    result=f"{winner}_win",
                    reason="checkmate",
                    winner=winner,
                )

            return GameOutcome(
                result="draw",
                reason="stalemate",
                winner=None,
            )

        if self._repetitions[snapshot.repetition_key] >= 3:
            return GameOutcome(
                result="draw",
                reason="threefold_repetition",
                winner=None,
            )

        if snapshot.halfmove_clock >= 100:
            return GameOutcome(
                result="draw",
                reason="fifty_move_rule",
                winner=None,
            )

        return None

    def _initialize_engine(self) -> None:
        self._command_output("uci", terminator="uciok")
        self._command_output("setoption name Threads value 1")
        self._command_output("isready")

    def _sync_position(self) -> None:
        if self._history:
            command = f"position startpos moves {' '.join(self._history)}"
        else:
            command = "position startpos"

        self._command_output(command)

    def _command_output(self, command: str, terminator: str = "readyok") -> str:
        self._send_line(command)
        if command != "isready":
            self._send_line("isready")

        lines = self._read_until("readyok" if command != "isready" else terminator)
        if terminator != "readyok":
            for index, line in enumerate(lines):
                if line.strip() == terminator:
                    return "".join(lines[:index])
            raise RuntimeError(f"Did not observe expected terminator {terminator!r} in Stockfish output.")

        return "".join(lines[:-1]) if lines and lines[-1].strip() == "readyok" else "".join(lines)

    def _send_line(self, line: str) -> None:
        stdin = self._require_stream(self._process.stdin, "stdin")
        stdin.write(f"{line}\n")
        stdin.flush()

    def _read_until(self, marker: str) -> list[str]:
        stdout = self._require_stream(self._process.stdout, "stdout")
        lines: list[str] = []

        while True:
            line = stdout.readline()
            if line == "":
                raise RuntimeError("Stockfish terminated unexpectedly while reading output.")

            lines.append(line)
            if line.strip() == marker:
                return lines

    @staticmethod
    def _require_stream(stream: TextIO | None, name: str) -> TextIO:
        if stream is None:
            raise RuntimeError(f"Stockfish process does not expose {name}.")
        return stream
