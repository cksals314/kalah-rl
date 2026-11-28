"""Rules for a two-player, six-pit Kalah game."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MoveResult:
    player: int
    action: int
    extra_turn: bool
    captured: int
    terminated: bool


class MancalaGame:
    """Board positions 0-5 and 7-12 are pits; stores are 6 and 13."""

    def __init__(self) -> None:
        self.board = [4] * 6 + [0] + [4] * 6 + [0]
        self.current_player = 0
        self.terminated = False

    def copy(self) -> "MancalaGame":
        game = MancalaGame()
        game.board = self.board.copy()
        game.current_player = self.current_player
        game.terminated = self.terminated
        return game

    def legal_actions(self) -> list[int]:
        if self.terminated:
            return []
        start = 7 * self.current_player
        return [action for action in range(6) if self.board[start + action] > 0]

    def observation(self, player: int) -> list[int]:
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        if player == 0:
            return self.board.copy()
        return self.board[7:14] + self.board[0:7]

    def move(self, action: int) -> MoveResult:
        if not isinstance(action, int) or action not in self.legal_actions():
            raise ValueError(f"invalid action: {action!r}")

        player = self.current_player
        start = 7 * player
        store = start + 6
        opponent_store = 13 if player == 0 else 6
        position = start + action
        stones = self.board[position]
        self.board[position] = 0
        while stones:
            position = (position + 1) % 14
            if position == opponent_store:
                continue
            self.board[position] += 1
            stones -= 1

        captured = 0
        if start <= position < start + 6 and self.board[position] == 1:
            opposite = 12 - position
            if self.board[opposite]:
                captured = self.board[position] + self.board[opposite]
                self.board[store] += captured
                self.board[position] = self.board[opposite] = 0

        extra_turn = position == store
        if not any(self.board[0:6]) or not any(self.board[7:13]):
            self.board[6] += sum(self.board[0:6])
            self.board[13] += sum(self.board[7:13])
            self.board[0:6] = [0] * 6
            self.board[7:13] = [0] * 6
            self.terminated = True
            extra_turn = False
        elif not extra_turn:
            self.current_player = 1 - player

        return MoveResult(player, action, extra_turn, captured, self.terminated)
