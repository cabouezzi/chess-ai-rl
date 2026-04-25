from __future__ import annotations

import dataclasses
import datetime as dt
import multiprocessing as mp
import random
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from chess_engine_evaluator.game import (
    GameManager,
    GameSnapshot,
    MoveSelectionPolicy,
    PolicyAgent,
    render_move_history,
    run_game,
)
from chess_engine_evaluator.policy import ChessRLPolicy, PolicyValueOutput
from chess_engine_evaluator.stockfish_env import GameOutcome, PositionSnapshot


def build_log_path(now: dt.datetime | None = None) -> Path:
    current_time = now or dt.datetime.now()
    return Path(__file__).resolve().parent / f"train-game-{current_time:%Y-%m-%d}.txt"


def build_checkpoint_path(checkpoint_dir: Path, checkpoint_number: int) -> Path:
    return checkpoint_dir / f"checkpoint-{checkpoint_number}.pt"


def build_checkpoint_games_path(checkpoint_dir: Path, checkpoint_number: int) -> Path:
    return checkpoint_dir / f"checkpoint-{checkpoint_number}.pgn"


def learning_rate_for_game_count(game_count: int) -> float:
    if game_count < 10_000:
        return 0.003
    if game_count < 50_000:
        return 0.001
    return 0.0003


def set_optimizer_learning_rate(
    optimizer: torch.optim.Optimizer, learning_rate: float
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def build_agents(
    policy: ChessRLPolicy, seed_offset: int = 0
) -> tuple[PolicyAgent, PolicyAgent]:
    return (
        PolicyAgent(
            policy,
            random.Random(1 + seed_offset * 2),
            move_policy=MoveSelectionPolicy.weighted(),
        ),
        PolicyAgent(
            policy,
            random.Random(2 + seed_offset * 2),
            move_policy=MoveSelectionPolicy.weighted(),
        ),
    )


def build_training_snapshot(
    snapshot_history: Sequence[PositionSnapshot],
) -> GameSnapshot:
    return GameSnapshot(
        position_history=tuple(snapshot_history),
        legal_moves=(),
        move_history=(),
        ply_count=max(len(snapshot_history) - 1, 0),
        outcome=None,
    )


@dataclasses.dataclass(frozen=True)
class SelfPlayTrajectoryStep:
    snapshot_history: list[PositionSnapshot]
    legal_moves: list[str]
    prediction: PolicyValueOutput


@dataclasses.dataclass(frozen=True)
class SelfPlayExample:
    snapshot_history: tuple[PositionSnapshot, ...]
    encoded_position: torch.Tensor
    target_policy: torch.Tensor
    target_value: float


@dataclasses.dataclass(frozen=True)
class LossBreakdown:
    total: float
    policy: float
    value: float
    regularization: float


@dataclasses.dataclass(frozen=True)
class SelfPlayGameRecord:
    trajectory: list[SelfPlayTrajectoryStep]
    outcome: GameOutcome
    move_history: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SelfPlayWorkerResult:
    examples: list[SelfPlayExample]
    move_histories: list[tuple[str, ...]]


@dataclasses.dataclass(frozen=True)
class SelfPlayWorkerGameRecords:
    games: list[SelfPlayGameRecord]


def outcome_to_training_value(state: PositionSnapshot, outcome: GameOutcome) -> float:
    if outcome.result == "draw":
        return 0.0

    if outcome.winner is None:
        raise ValueError("A non-draw outcome must identify the winner.")

    return 1.0 if outcome.winner == state.side_to_move else -1.0


def record_self_play_step(
    snapshot: GameSnapshot,
    prediction: PolicyValueOutput,
) -> SelfPlayTrajectoryStep:
    return SelfPlayTrajectoryStep(
        snapshot_history=list(snapshot.position_history),
        legal_moves=list(snapshot.legal_moves),
        prediction=PolicyValueOutput(
            policy=dict(prediction.policy),
            value=float(prediction.value),
        ),
    )


def build_examples_from_trajectory(
    trajectory: Sequence[SelfPlayTrajectoryStep],
    outcome: GameOutcome,
    model: ChessRLPolicy,
) -> list[SelfPlayExample]:
    examples: list[SelfPlayExample] = []

    for step in trajectory:
        if not step.snapshot_history:
            raise ValueError("Each trajectory step must include at least one snapshot.")

        current_state = step.snapshot_history[-1]
        target_policy = torch.tensor(
            model.decoder.dense_policy_target(step.prediction.policy),
            dtype=torch.float32,
        )
        examples.append(
            SelfPlayExample(
                snapshot_history=tuple(step.snapshot_history),
                encoded_position=model.encoder.encode(
                    build_training_snapshot(step.snapshot_history)
                ),
                target_policy=target_policy,
                target_value=outcome_to_training_value(current_state, outcome),
            )
        )

    return examples


def run_training_update(
    model: ChessRLPolicy,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[SelfPlayExample],
) -> LossBreakdown:
    model.train()
    optimizer.zero_grad()

    input_batch = torch.stack([example.encoded_position for example in batch])
    target_policy = torch.stack([example.target_policy for example in batch])
    target_value = torch.tensor(
        [example.target_value for example in batch], dtype=torch.float32
    )

    policy_logits, value = model.forward(input_batch)
    log_probs = torch.log_softmax(policy_logits, dim=1)
    policy_loss = -(target_policy * log_probs).sum(dim=1).mean()
    value_loss = F.mse_loss(value.squeeze(1), target_value)
    total_loss = policy_loss + value_loss

    total_loss.backward()
    optimizer.step()

    return LossBreakdown(
        total=float(total_loss.detach().item()),
        policy=float(policy_loss.detach().item()),
        value=float(value_loss.detach().item()),
        regularization=0.0,
    )


def save_checkpoint(
    model: ChessRLPolicy,
    checkpoint_dir: Path,
    checkpoint_number: int,
    game_move_histories: Sequence[Sequence[str]],
    elapsed_seconds: float,
) -> tuple[Path, Path]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = build_checkpoint_path(checkpoint_dir, checkpoint_number)
    games_path = build_checkpoint_games_path(checkpoint_dir, checkpoint_number)

    torch.save(model.network.state_dict(), checkpoint_path)
    games_path.write_text(
        f"{elapsed_seconds:.3f}\n"
        + "\n".join(
            render_move_history(tuple(moves)) for moves in game_move_histories
        ).rstrip()
        + "\n",
        encoding="utf-8",
    )

    return checkpoint_path, games_path


def play_self_play_games(
    model_state_dict: dict[str, torch.Tensor],
    game_count: int,
    seed_offset: int = 0,
) -> SelfPlayWorkerResult:
    model = ChessRLPolicy()
    model.network.load_state_dict(model_state_dict)
    white_agent, black_agent = build_agents(model, seed_offset=seed_offset)
    examples: list[SelfPlayExample] = []
    move_histories: list[tuple[str, ...]] = []

    for _ in range(game_count):
        game_started_at = time.perf_counter()
        with GameManager() as manager:
            result = run_game(
                manager,
                white_agent,
                black_agent,
                include_transcript=False,
                record_trajectory=record_self_play_step,
            )
        game_seconds = time.perf_counter() - game_started_at
        print(f"Game completed after {game_seconds:.3f} seconds")
        examples.extend(
            build_examples_from_trajectory(result.trajectory, result.outcome, model)
        )
        move_histories.append(result.move_history)

    return SelfPlayWorkerResult(
        examples=examples,
        move_histories=move_histories,
    )


def play_self_play_game_records(
    model_state_path: str,
    game_count: int,
    seed_offset: int = 0,
) -> SelfPlayWorkerGameRecords:
    model = ChessRLPolicy()
    model.network.load_state_dict(torch.load(model_state_path, map_location="cpu"))
    white_agent, black_agent = build_agents(model, seed_offset=seed_offset)
    games: list[SelfPlayGameRecord] = []

    for _ in range(game_count):
        game_started_at = time.perf_counter()
        with GameManager() as manager:
            result = run_game(
                manager,
                white_agent,
                black_agent,
                include_transcript=False,
                record_trajectory=record_self_play_step,
            )
        game_seconds = time.perf_counter() - game_started_at
        print(f"Game completed after {game_seconds:.3f} seconds")
        games.append(
            SelfPlayGameRecord(
                trajectory=list(result.trajectory),
                outcome=result.outcome,
                move_history=result.move_history,
            )
        )

    return SelfPlayWorkerGameRecords(games=games)


def split_game_counts(game_count: int, worker_count: int) -> list[int]:
    base_count = game_count // worker_count
    remainder = game_count % worker_count
    return [
        base_count + (1 if worker_index < remainder else 0)
        for worker_index in range(worker_count)
    ]


def collect_self_play_games(
    model: ChessRLPolicy,
    game_count: int,
    worker_count: int,
) -> SelfPlayWorkerResult:
    if worker_count <= 1:
        return play_self_play_games(
            {
                key: value.detach().cpu()
                for key, value in model.network.state_dict().items()
            },
            game_count,
        )

    game_counts = [
        count for count in split_game_counts(game_count, worker_count) if count > 0
    ]
    context = mp.get_context("spawn")

    examples: list[SelfPlayExample] = []
    move_histories: list[tuple[str, ...]] = []
    with tempfile.TemporaryDirectory() as temp_dir:
        model_state_path = Path(temp_dir) / "self-play-model.pt"
        torch.save(model.network.state_dict(), model_state_path)

        with context.Pool(processes=len(game_counts)) as pool:
            worker_results = pool.starmap(
                play_self_play_game_records,
                [
                    (str(model_state_path), count, worker_index + 1)
                    for worker_index, count in enumerate(game_counts)
                ],
            )

        for result in worker_results:
            for game in result.games:
                examples.extend(
                    build_examples_from_trajectory(game.trajectory, game.outcome, model)
                )
                move_histories.append(game.move_history)

    return SelfPlayWorkerResult(
        examples=examples,
        move_histories=move_histories,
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
        )

    resolved_log_path.write_text(
        "\n".join(result.transcript).rstrip() + "\n", encoding="utf-8"
    )
    return result.outcome, resolved_log_path


def train(
    epochs: int,
    games_per_epoch: int = 1,
    batch_size: int = 32,
    checkpoint_interval: int = 10,
    checkpoint_dir: Path | None = None,
    self_play_workers: int = 1,
) -> None:
    if epochs <= 0:
        raise ValueError(f"Expected epochs > 0, got {epochs}.")
    if games_per_epoch <= 0:
        raise ValueError(f"Expected games_per_epoch > 0, got {games_per_epoch}.")
    if batch_size <= 0:
        raise ValueError(f"Expected batch_size > 0, got {batch_size}.")
    if checkpoint_interval <= 0:
        raise ValueError(
            f"Expected checkpoint_interval > 0, got {checkpoint_interval}."
        )
    if self_play_workers <= 0:
        raise ValueError(f"Expected self_play_workers > 0, got {self_play_workers}.")

    model = ChessRLPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_for_game_count(0))
    replay_buffer: list[SelfPlayExample] = []
    games_since_checkpoint: list[tuple[str, ...]] = []
    games_played = 0
    resolved_checkpoint_dir = (
        checkpoint_dir or Path(__file__).resolve().parent / "checkpoints"
    )
    checkpoint_started_at = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_started_at = time.perf_counter()
        self_play_result = collect_self_play_games(
            model, games_per_epoch, self_play_workers
        )
        replay_buffer.extend(self_play_result.examples)
        games_since_checkpoint.extend(self_play_result.move_histories)
        games_played += len(self_play_result.move_histories)

        set_optimizer_learning_rate(
            optimizer, learning_rate_for_game_count(games_played)
        )
        for batch_start in range(0, len(self_play_result.examples), batch_size):
            batch = self_play_result.examples[batch_start : batch_start + batch_size]
            run_training_update(model, optimizer, batch)
        epoch_seconds = time.perf_counter() - epoch_started_at
        print(f"Epoch {epoch} completed after {epoch_seconds:.3f} seconds")

        if epoch % checkpoint_interval == 0:
            save_checkpoint(
                model,
                resolved_checkpoint_dir,
                epoch,
                games_since_checkpoint,
                time.perf_counter() - checkpoint_started_at,
            )
            games_since_checkpoint.clear()
            checkpoint_started_at = time.perf_counter()


if __name__ == "__main__":
    train(
        epochs=10,
        games_per_epoch=5,
        batch_size=32,
        checkpoint_interval=5,
        self_play_workers=4,
    )
