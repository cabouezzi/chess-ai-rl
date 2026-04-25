from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

from chess_engine_evaluator.game import (
    GameManager,
    MoveSelectionPolicy,
    PolicyAgent,
    render_move_history as game_render_move_history,
    run_game,
)
from chess_engine_evaluator.policy import ChessRLPolicy
from chess_engine_evaluator.stockfish_env import GameOutcome


def render_board(fen: str) -> str:
    board_rows = fen.split()[0].split("/")
    rendered_rows: list[str] = []

    for row in board_rows:
        cells: list[str] = []
        for cell in row:
            if cell.isdigit():
                cells.extend(["•"] * int(cell))
            else:
                cells.append(cell)
        rendered_rows.append(" ".join(cells))

    return "\n".join(rendered_rows)


def build_log_path(now: dt.datetime | None = None) -> Path:
    current_time = now or dt.datetime.now()
    return Path(__file__).resolve().parent / f"game-{current_time:%Y-%m-%d}.txt"


def render_move_history(moves: tuple[str, ...] | list[str]) -> str:
    return game_render_move_history(moves)


def build_agents(policy: ChessRLPolicy) -> tuple[PolicyAgent, PolicyAgent]:
    return (
        PolicyAgent(policy, random.Random(1), move_policy=MoveSelectionPolicy.weighted()),
        PolicyAgent(policy, random.Random(2), move_policy=MoveSelectionPolicy.weighted()),
    )


def play_game(log_path: Path | None = None) -> tuple[GameOutcome, Path]:
    policy = ChessRLPolicy()
    white_agent, black_agent = build_agents(policy)
    resolved_log_path = log_path or build_log_path()

    with GameManager() as manager:
        result = run_game(
            manager,
            white_agent,
            black_agent,
            include_transcript=True,
            render_board=render_board,
        )

    resolved_log_path.write_text("\n".join(result.transcript).rstrip() + "\n", encoding="utf-8")
    return result.outcome, resolved_log_path


if __name__ == "__main__":
    outcome, log_path = play_game()
    print(f"Saved {outcome.result} ({outcome.reason}) to {log_path}")
