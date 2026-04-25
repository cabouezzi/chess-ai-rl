from __future__ import annotations

import unittest

from chess_engine_evaluator.game import GameManager, GameSnapshot, run_game
from chess_engine_evaluator.stockfish_env import GameOutcome, PositionSnapshot


INITIAL_SNAPSHOT = PositionSnapshot(
    fen="startpos-fen",
    repetition_key="startpos-key",
    halfmove_clock=0,
    side_to_move="white",
    in_check=False,
)

NEXT_SNAPSHOT = PositionSnapshot(
    fen="after-e2e4-fen",
    repetition_key="after-e2e4-key",
    halfmove_clock=0,
    side_to_move="black",
    in_check=False,
)


class FakeEnvironment:
    def __init__(self) -> None:
        self._history: list[str] = []
        self._snapshot = INITIAL_SNAPSHOT
        self._legal_moves = ["e2e4", "d2d4"]
        self._outcome: GameOutcome | None = None

    def close(self) -> None:
        return None

    def reset(self) -> PositionSnapshot:
        self._history.clear()
        self._snapshot = INITIAL_SNAPSHOT
        self._legal_moves = ["e2e4", "d2d4"]
        self._outcome = None
        return self._snapshot

    def push(self, move_uci: str) -> PositionSnapshot:
        self._history.append(move_uci)
        self._snapshot = NEXT_SNAPSHOT
        self._legal_moves = []
        self._outcome = GameOutcome(result="white_win", reason="checkmate", winner="white")
        return self._snapshot

    def move_history(self) -> list[str]:
        return list(self._history)

    def snapshot(self) -> PositionSnapshot:
        return self._snapshot

    def legal_moves(self) -> list[str]:
        return list(self._legal_moves)

    def outcome(self) -> GameOutcome | None:
        return self._outcome


class ScriptedAgent:
    def __init__(self, move: str) -> None:
        self._move = move

    def choose_move(self, snapshot: GameSnapshot) -> str:
        del snapshot
        return self._move


class GameManagerTest(unittest.TestCase):
    def test_reset_returns_initial_game_snapshot(self) -> None:
        manager = GameManager(FakeEnvironment())

        snapshot = manager.reset()

        self.assertEqual(
            snapshot,
            GameSnapshot(
                position_history=(INITIAL_SNAPSHOT,),
                legal_moves=("e2e4", "d2d4"),
                move_history=(),
                ply_count=0,
                outcome=None,
            ),
        )

    def test_push_updates_history_snapshot_and_legal_moves(self) -> None:
        manager = GameManager(FakeEnvironment())
        manager.reset()

        snapshot = manager.push("e2e4")

        self.assertEqual(
            snapshot,
            GameSnapshot(
                position_history=(INITIAL_SNAPSHOT, NEXT_SNAPSHOT),
                legal_moves=(),
                move_history=("e2e4",),
                ply_count=1,
                outcome=GameOutcome(result="white_win", reason="checkmate", winner="white"),
            ),
        )

    def test_shared_runner_returns_move_history_and_outcome(self) -> None:
        manager = GameManager(FakeEnvironment())

        result = run_game(
            manager,
            ScriptedAgent("e2e4"),
            ScriptedAgent("e7e5"),
            include_transcript=False,
        )

        self.assertEqual(result.move_history, ("e2e4",))
        self.assertEqual(result.outcome, GameOutcome(result="white_win", reason="checkmate", winner="white"))


if __name__ == "__main__":
    unittest.main()
