"""Console matches between humans and/or agents."""

import argparse
from pathlib import Path

from agents.baselines import Agent, MinimaxAgent
from environment.mancala_game import MancalaGame
from evaluation.matches import create_agent


MODEL_PRESETS = {
    "double-dqn-minimax2": "minimax2_mix",
    "double-dqn-minimax246": "minimax246_mix",
}


class HumanAgent:
    def select_action(self, game: MancalaGame) -> int:
        legal = game.legal_actions()
        choices = ", ".join(str(6 - i) if i in legal else "-" for i in range(6))
        while True:
            value = input(f"Choose a pit (1-6), valid: [{choices}]: ")
            try:
                action = 6 - int(value)
            except ValueError:
                print("Enter a number from 1 to 6.")
                continue
            if action in legal:
                return action
            print("That pit is not a legal move.")


def display_board(game: MancalaGame, player: int) -> None:
    own = game.observation(player)
    print(f"\nP{2 - player} pits (1 to 6): {list(reversed(own[7:13]))}  store: {own[13]}")
    print(f"P{player + 1} pits (6 to 1): {own[:6]}  store: {own[6]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Kalah in the console")
    choices = ("human", "random", "greedy", "minimax", "model", *MODEL_PRESETS)
    parser.add_argument("--first", choices=choices, required=True)
    parser.add_argument("--second", choices=choices, required=True)
    parser.add_argument("--first-checkpoint")
    parser.add_argument("--second-checkpoint")
    parser.add_argument("--first-model-seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--second-model-seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--first-minimax-depth", type=int, choices=(2, 4, 6), default=4)
    parser.add_argument("--second-minimax-depth", type=int, choices=(2, 4, 6), default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    def player(
        position: str, name: str, checkpoint: str | None, model_seed: int | None, seed: int, depth: int
    ) -> Agent:
        if model_seed is not None and name not in MODEL_PRESETS:
            parser.error(f"--{position}-model-seed requires a mixture model preset")
        if name == "human":
            return HumanAgent()
        if name in MODEL_PRESETS:
            if checkpoint is not None:
                parser.error(f"{name} already selects a checkpoint; omit --{position}-checkpoint")
            checkpoint = str(
                Path(__file__).resolve().parent / "checkpoints" / MODEL_PRESETS[name]
                / f"double_dqn-seed{model_seed if model_seed is not None else 1}" / "model.pt"
            )
            name = "model"
        return create_agent(name, checkpoint, seed, minimax_depth=depth)

    agents: list[Agent] = [
        player("first", args.first, args.first_checkpoint, args.first_model_seed, args.seed, args.first_minimax_depth),
        player("second", args.second, args.second_checkpoint, args.second_model_seed, args.seed + 1,
               args.second_minimax_depth),
    ]
    for number, name, model_seed in (
        (1, args.first, args.first_model_seed), (2, args.second, args.second_model_seed)
    ):
        if name in MODEL_PRESETS:
            print(f"P{number} {name} seed: {model_seed if model_seed is not None else 1}")
    for player, agent in enumerate(agents, start=1):
        if isinstance(agent, MinimaxAgent):
            print(f"P{player} Minimax depth: {agent.depth} plies")
    game = MancalaGame()
    humans = [i for i, agent in enumerate(agents) if isinstance(agent, HumanAgent)]
    while not game.terminated:
        player = game.current_player
        perspective = humans[0] if len(humans) == 1 else player if len(humans) == 2 else 0
        display_board(game, perspective)
        action = agents[player].select_action(game)
        result = game.move(action)
        print(f"P{player + 1} chose {6 - action}; captured {result.captured}; extra turn: {result.extra_turn}")
    print(f"\nFinal score: P1 {game.board[6]} - P2 {game.board[13]}")
    print("Draw" if game.board[6] == game.board[13] else f"Winner: P{1 if game.board[6] > game.board[13] else 2}")


if __name__ == "__main__":
    main()
