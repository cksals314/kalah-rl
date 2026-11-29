"""Train DQN or Double DQN against a mixture of baseline opponents."""

import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import torch
from torch import nn

from agents.baselines import GreedyAgent, RandomAgent
from agents.dqn import DQNAgent, QNetwork, epsilon_action, target_values
from environment.mancala_env import MancalaEnv, OPPONENT_MIXES
from evaluation.matches import evaluate


def train(
    algorithm: str, seed: int, steps: int, output: Path, epsilon_decay_steps: int | None = None,
    opponent_mix: str = "standard",
) -> None:
    if algorithm not in ("dqn", "double_dqn"):
        raise ValueError(f"unknown algorithm: {algorithm}")
    if steps < 1:
        raise ValueError("steps must be positive")
    if epsilon_decay_steps is None:
        epsilon_decay_steps = max(1, int(steps * 0.8))
    if epsilon_decay_steps < 1:
        raise ValueError("epsilon_decay_steps must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    env = MancalaEnv(seed, opponent_mix)
    online = QNetwork()
    target = QNetwork()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.0005)
    replay: deque = deque(maxlen=50_000)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "algorithm": algorithm, "seed": seed, "steps": steps, "learning_rate": 0.0005,
        "gamma": 0.99, "batch_size": 64, "learning_starts": 1000,
        "replay_capacity": 50000, "target_update_interval": 500,
        "opponents": OPPONENT_MIXES[opponent_mix], "device": "cpu",
        "torch_version": str(torch.__version__),
        "epsilon_decay_steps": epsilon_decay_steps,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    state, info = env.reset()
    updates = 0
    start = time.perf_counter()
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as file, \
            (output / "loss.csv").open("w", newline="", encoding="utf-8") as loss_file, \
            (output / "evaluation.csv").open("w", newline="", encoding="utf-8") as evaluation_file:
        writer = csv.writer(file)
        writer.writerow(["step", "episode_reward", "elapsed_seconds"])
        loss_writer = csv.writer(loss_file)
        loss_writer.writerow(["step", "loss"])
        eval_fields = ["step", "opponent", "seat", "games", "win_rate", "draw_rate",
                       "loss_rate", "mean_score_difference"]
        eval_writer = csv.DictWriter(evaluation_file, fieldnames=eval_fields)
        eval_writer.writeheader()
        for step in range(1, steps + 1):
            epsilon = max(0.05, 1.0 - 0.95 * step / epsilon_decay_steps)
            action = epsilon_action(online, state, info["action_mask"], epsilon, rng)
            next_state, reward, done, _, next_info = env.step(action)
            replay.append((state, action, reward, next_state, done, next_info["action_mask"]))
            state, info = next_state, next_info
            if len(replay) >= 1_000:
                batch = rng.sample(replay, 64)
                states, actions, rewards, next_states, dones, masks = zip(*batch)
                state_tensor = torch.tensor(states, dtype=torch.float32)
                next_tensor = torch.tensor(next_states, dtype=torch.float32)
                q = online(state_tensor).gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    targets = target_values(
                        torch.tensor(rewards, dtype=torch.float32),
                        torch.tensor(dones, dtype=torch.bool),
                        torch.tensor(masks, dtype=torch.bool),
                        online(next_tensor),
                        target(next_tensor),
                        0.99,
                        algorithm == "double_dqn",
                    )
                loss = nn.functional.smooth_l1_loss(q, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % 500 == 0:
                    target.load_state_dict(online.state_dict())
                loss_writer.writerow([step, loss.item()])
            if done:
                writer.writerow([step, reward, time.perf_counter() - start])
                state, info = env.reset()
            if step % 5_000 == 0 or step == steps:
                checkpoint = {
                    "network": online.state_dict(), "algorithm": algorithm, "seed": seed, "steps": step
                }
                torch.save(checkpoint, output / f"model-{step}.pt")
                agent = DQNAgent(online)
                opponents = (
                    ("random", RandomAgent(random.Random(12345)), 10),
                    ("greedy", GreedyAgent(), 1),
                )
                for name, opponent, games in opponents:
                    for row in evaluate(agent, opponent, games):
                        eval_writer.writerow({"step": step, "opponent": name, **row})
                file.flush()
                loss_file.flush()
                evaluation_file.flush()
    torch.save(
        {"network": online.state_dict(), "algorithm": algorithm, "seed": seed, "steps": steps},
        output / "model.pt",
    )
