from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class FixedActionSpace:
    index_to_move: list[str]
    move_to_index: dict[str, int]


def build_fixed_chess_action_space() -> FixedActionSpace:
    files = "abcdefgh"
    underpromotion_pieces = "nbr"
    queen_directions = [8, 9, 1, -7, -8, -9, -1, 7]

    def board_index_to_square(index: int) -> str:
        file_index = index % 8
        rank = index // 8 + 1
        return f"{files[file_index]}{rank}"

    def logit_index_to_board_index(square_index: int, logit_index: int) -> tuple[int, str]:
        target_index: int
        promotion = ""

        if logit_index < 56:
            direction_index = logit_index // 7
            offset = logit_index % 7 + 1
            direction = queen_directions[direction_index]
            target_index = square_index + offset * direction

            rank_index = square_index // 8
            target_rank_index = target_index // 8
            if offset == 1 and rank_index == 6 and target_rank_index == 7:
                promotion = "q"
            elif offset == 1 and rank_index == 1 and target_rank_index == 0:
                promotion = "q"

        elif logit_index < 64:
            match logit_index:
                case 56:
                    target_index = square_index + 17
                case 57:
                    target_index = square_index + 10
                case 58:
                    target_index = square_index - 6
                case 59:
                    target_index = square_index - 15
                case 60:
                    target_index = square_index - 17
                case 61:
                    target_index = square_index - 10
                case 62:
                    target_index = square_index + 6
                case 63:
                    target_index = square_index + 15
                case _:
                    raise ValueError(f"Unexpected knight template: {logit_index}")

        elif logit_index < 73:
            promotion_index = logit_index - 64
            direction_index = promotion_index // 3
            piece_index = promotion_index % 3
            promotion = underpromotion_pieces[piece_index]
            rank_index = square_index // 8

            if rank_index == 6:
                direction = [7, 8, 9][direction_index]
            elif rank_index == 1:
                direction = [-9, -8, -7][direction_index]
            else:
                raise ValueError("Underpromotion template only applies from ranks 2 and 7.")

            target_index = square_index + direction
        else:
            raise ValueError(f"Logit index must be in [0, 73), got {logit_index}.")

        return target_index, promotion

    def index_to_move_func(index: int) -> str:
        square_index = index // 73
        logit_index = index % 73
        target_index, promotion = logit_index_to_board_index(square_index, logit_index)
        if target_index < 0 or target_index >= 64:
            raise ValueError("Template target is outside the board index range.")
        return f"{board_index_to_square(square_index)}{board_index_to_square(target_index)}{promotion}"

    index_to_move: list[str] = []
    move_to_index: dict[str, int] = {}
    for index in range(64 * 73):
        try:
            move = index_to_move_func(index)
        except ValueError:
            index_to_move.append("")
            continue

        index_to_move.append(move)
        move_to_index.setdefault(move, index)
        if move.endswith("q"):
            move_to_index.setdefault(move[:-1], index)

    return FixedActionSpace(index_to_move=index_to_move, move_to_index=move_to_index)
