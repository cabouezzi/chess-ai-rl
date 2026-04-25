from __future__ import annotations

import dataclasses
from collections.abc import Callable

from chess_engine_evaluator.game.game_manager import GameManager
from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.policy.policy_value_output import PolicyValueOutput


@dataclasses.dataclass(frozen=True)
class GameRunResult:
    outcome: object
    move_history: tuple[str, ...]
    transcript: tuple[str, ...]
    trajectory: tuple[object, ...]


def render_move_history(moves: tuple[str, ...] | list[str]) -> str:
    return " ".join(moves)


def run_game(
    manager: GameManager,
    white_agent,
    black_agent,
    *,
    include_transcript: bool = True,
    render_board: Callable[[str], str] | None = None,
    record_trajectory: Callable[[GameSnapshot, PolicyValueOutput], object] | None = None,
) -> GameRunResult:
    snapshot = manager.reset()
    transcript: list[str] = []
    trajectory: list[object] = []
    ply = 0

    while True:
        if snapshot.outcome is not None:
            if include_transcript:
                transcript.append(f"Game over: {snapshot.outcome.result} ({snapshot.outcome.reason})")
                transcript.append("")
                transcript.append("Move history:")
                transcript.append(render_move_history(snapshot.move_history))
            return GameRunResult(
                outcome=snapshot.outcome,
                move_history=snapshot.move_history,
                transcript=tuple(transcript),
                trajectory=tuple(trajectory),
            )

        active_position = snapshot.position_history[-1]
        active_agent = white_agent if active_position.side_to_move == "white" else black_agent

        prediction = None
        if hasattr(active_agent, "choose_move_with_prediction"):
            move, prediction = active_agent.choose_move_with_prediction(snapshot)
        else:
            move = active_agent.choose_move(snapshot)

        if record_trajectory is not None and prediction is not None:
            trajectory.append(record_trajectory(snapshot, prediction))

        ply += 1
        if include_transcript:
            if prediction is None:
                transcript.append(f"{ply:03d}. {active_position.side_to_move:<5} {move}")
            else:
                transcript.append(
                    f"{ply:03d}. {active_position.side_to_move:<5} {move} "
                    f"(policy_moves={len(prediction.policy)}, value={prediction.value:.1f})"
                )

        snapshot = manager.push(move)
        if include_transcript and render_board is not None:
            transcript.append(render_board(snapshot.position_history[-1].fen))
            transcript.append("")
