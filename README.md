# Deep Q-Learning in Kalah: Learning Performance and Strategic Evaluation

Kalah 게임 환경을 직접 구현하고, DQN(Deep Q-Network)과 Double DQN을 학습하여 성능을 비교한 프로젝트입니다. 학습 횟수(30k/100k)와 상대 전략(Random, Greedy, Minimax depth 2/4/6)을 동일한 평가 기준으로 비교합니다.

## 주요 내용

- Kalah 게임 규칙 및 강화학습 환경 구현
- DQN과 Double DQN 학습 및 체크포인트 제공
- 3개 Random Seed와 2개 학습 budget(30k, 100k) 비교
- Random, Greedy, Minimax 탐색 깊이별 평가
- 사람 대 AI 및 AI 대 AI 콘솔 플레이 지원

## 1. Kalah 게임 환경

두 플레이어가 각각 6개의 구덩이(Pit)와 1개의 저장소(Store)를 사용합니다. 각 구덩이는 4개의 돌로 시작하며, 총 48개의 돌을 사용합니다.

- 플레이어는 돌이 있는 자신의 구덩이 하나를 선택하고, 해당 구덩이의 돌을 반시계 방향으로 돌면서 하나씩 분배합니다.
- 자신의 저장소에는 돌을 놓지만 상대방의 저장소는 건너뜁니다.
- 마지막 돌이 자신의 저장소에 도착하면 추가 턴을 얻습니다.
- 마지막 돌이 자신의 빈 구덩이에 도착하고 반대편 구덩이에 돌이 있으면 양쪽 돌을 획득합니다.
- 어느 한쪽의 플레이어의 모든 구덩이가 비게 되면 게임이 종료되고, 반대편에 남은 돌은 해당 플레이어의 저장소로 이동합니다.

`environment/mancala_game.py`가 게임 규칙을 처리하며, `environment/mancala_env.py`가 학습 에이전트 관점의 환경 인터페이스를 제공합니다.

## 2. 학습 환경과 알고리즘

### Environment

학습 환경은 Gymnasium-style `reset()` / `step()` 인터페이스를 사용합니다. Gymnasium 패키지의 `Env` 구현체를 상속한 것은 아닙니다.

- 각 Episode에서 학습 에이전트의 선공과 후공을 번갈아 배정합니다.
- 기본 학습에서는 상대를 Random과 Greedy 중 각각 50% 확률로 선택하며, 추가 실험에서는 Minimax를 혼합합니다.
- 학습 에이전트가 행동하면 상대의 턴을 환경 내부에서 자동으로 진행합니다.
- 상대의 추가 턴까지 처리한 뒤, 학습 에이전트의 다음 차례 또는 게임 종료 시점에 결과를 반환합니다.

### State, Action, Reward

| 항목 | 설계 |
|---|---|
| State | 자신의 6개 Pit과 Store, 상대의 6개 Pit과 Store를 나열한 14차원 벡터 |
| State normalization | 각 돌 개수를 전체 돌의 수인 48로 나눔 |
| Action | 자신의 6개 Pit 중 하나를 선택 |
| Action masking | 돌이 없는 Pit을 유효하지 않은 행동으로 제외 |
| Reward | 게임 중 0, 종료 시 `(자신의 Store - 상대 Store) / 48` |

별도의 정적 데이터셋은 사용하지 않습니다. Agent와 Environment의 상호작용으로 생성된 경험을 Replay Buffer에 저장하여 학습합니다.

### DQN and Double DQN

두 알고리즘은 동일한 Q-Network 구조를 사용합니다.

| Layer | 구조 | Activation |
|---|---:|---|
| Input | 14 | - |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 128 | ReLU |
| Output | 6 | - |

- **DQN:** Target Network를 사용하여 다음 state의 최대 Q-value를 target으로 계산합니다.
- **Double DQN:** Main Network가 다음 action을 선택하고 Target Network가 해당 action을 평가하여 Q-value의 overestimation을 완화합니다.

### 주요 Hyperparameters

| 항목 | 값 |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Discount factor (gamma) | 0.99 |
| Replay Buffer | 50,000 |
| Batch size | 64 |
| Learning starts | 1,000 transitions |
| Target Network update | 500 gradient updates |
| Initial / minimum epsilon | 1.0 / 0.05 |
| Epsilon schedule | 1.0에서 0.05까지 24,000 transitions 동안 선형 감소 |

이 README에 보고한 실험은 초기 탐험 조건을 맞추기 위해 24,000 transitions 동안 Epsilon을 감소시킨 뒤 0.05로 유지합니다. 모델은 CPU에서 학습합니다.

## 3. 실험 설정

### Training Configurations

각 알고리즘을 3개 Seed(1, 2, 3)로 학습했습니다.

| Model | Training steps | Seeds |
|---|---:|---|
| DQN | 30,000 | 1, 2, 3 |
| Double DQN | 30,000 | 1, 2, 3 |
| DQN | 100,000 | 1, 2, 3 |
| Double DQN | 100,000 | 1, 2, 3 |
| Double DQN · Minimax 2 혼합 | 100,000 | 1, 2, 3 |
| Double DQN · 균등 혼합 | 100,000 | 1, 2, 3 |

100k 모델은 30k 모델을 이어서 학습하지 않고 처음부터 학습했습니다. 두 학습 budget의 초기 학습 조건을 맞추기 위해 100k 실험에도 Epsilon decay를 24,000 transitions로 설정했습니다. 저장된 재현성 검사 결과, 100k 학습의 30k 시점 체크포인트는 같은 Seed의 30k 최종 체크포인트와 모두 일치했습니다.

상대는 매 에피소드마다 다음 확률로 선택합니다. Minimax 혼합은 Double DQN만 학습했습니다.

| 학습 설정 | Random | Greedy | Minimax 2 | Minimax 4 | Minimax 6 |
|---|---:|---:|---:|---:|---:|
| 기본 (`standard`) | 50% | 50% | - | - | - |
| Minimax 2 혼합 (`minimax2`) | 20% | 20% | 60% | - | - |
| 균등 혼합 (`minimax246`) | 20% | 20% | 20% | 20% | 20% |

### Evaluation Protocol

모든 모델은 Epsilon 탐험 없이 유효 행동 중 가장 높은 Q-value를 선택하는 Greedy policy로 평가합니다. 선공과 후공을 교대하여 각각의 결과를 기록합니다.

| Opponent | Minimax depth | Seed별·선후공별 경기 수 |
|---|---:|---:|
| Random | - | 100 |
| Greedy | - | 1 |
| Minimax | 2 | 1 |
| Minimax | 4 | 1 |
| Minimax | 6 | 1 |

Minimax depth는 행동 하나당 1 ply를 소모하며, 추가 턴도 별도의 행동으로 계산합니다. Minimax는 Alpha-Beta pruning을 사용합니다. 비종료 상태는 `Store 차이 + 0.1 × Pit 돌 차이`로 평가하고, 종료 상태는 최종 Store 차이로 평가합니다.

### Evaluation Metrics

- **Win rate:** 승리 경기 비율
- **Draw rate:** 무승부 경기 비율
- **Loss rate:** 패배 경기 비율
- **Mean score difference:** 자신의 최종 Store 돌 개수에서 상대 Store 돌 개수를 뺀 값

각 Seed에서 선공·후공의 승률을 평균하여 선후공 균형 승률을 구하고, 세 Seed의 평균을 최종 승률로 사용합니다. 95% confidence interval은 세 Seed의 선후공 균형 승률에 대한 Student's t interval로 계산합니다.

## 4. 실험 결과

### Overall Win Rate

표기: **평균 승률 ± 95% confidence interval half-width**. 단위는 %입니다. 각 상대별로 평균 승률이 가장 높은 값을 굵게 표시하며, 공동 최고도 모두 표시합니다.

| Model | Random | Greedy | Minimax (D=2) | Minimax (D=4) | Minimax (D=6) |
|---|---:|---:|---:|---:|---:|
| **DQN · 30k** | 78.5 ± 6.9 | 83.3 ± 71.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| **Double DQN · 30k** | 83.2 ± 10.4 | 66.7 ± 71.7 | 16.7 ± 71.7 | 16.7 ± 71.7 | 16.7 ± 71.7 |
| **DQN · 100k** | **92.7 ± 2.9** | **100.0 ± 0.0** | 0.0 ± 0.0 | 16.7 ± 71.7 | 16.7 ± 71.7 |
| **Double DQN · 100k** | 92.0 ± 5.7 | **100.0 ± 0.0** | 33.3 ± 143.4 | 0.0 ± 0.0 | 16.7 ± 71.7 |
| **Double DQN · 100k · Minimax 2 혼합** | 89.8 ± 4.7 | **100.0 ± 0.0** | **100.0 ± 0.0** | 33.3 ± 71.7 | 0.0 ± 0.0 |
| **Double DQN · 100k · 균등 혼합** | 90.7 ± 7.1 | **100.0 ± 0.0** | 83.3 ± 71.7 | **66.7 ± 71.7** | **83.3 ± 71.7** |

**해석 시 유의사항**

- Random 상대는 모델 Seed별·선후공별 100경기, 즉 Seed당 총 200경기를 평가했습니다.
- Greedy와 Minimax는 Deterministic 하므로 모델 Seed별·선후공별 1경기, 즉 Seed당 총 2경기만 평가했습니다. 따라서 해당 column은 신뢰구간이 매우 넓으며, 승률을 일반화하기 어렵습니다.
- 신뢰구간은 [0%, 100%] 범위로 자르지 않은 t interval입니다. Seed가 3개뿐이고 결정론적 상대의 경기 수도 적기 때문에 일부 구간의 half-width가 100%를 넘을 수 있습니다.
- Seed가 3개뿐이므로 t interval의 정규성 가정을 검증하기 어렵습니다. 세 Seed의 승률이 같아서 half-width가 0이더라도 실제 불확실성이 없다는 뜻은 아닙니다.
- Minimax 결과는 탐색 깊이와 제한된 평가 경기 수에 영향을 받습니다. 깊이별 승률만으로 Minimax의 일반적인 강도를 단정할 수 없습니다.
- Minimax 혼합 모델은 평가에 사용한 Minimax 전략도 학습 상대로 만났으므로 해당 결과만으로 일반화 성능을 단정할 수 없습니다.

### Key Observations

1. **Training duration:** 100k 모델은 Random 상대에 대해 두 알고리즘 모두 30k 모델보다 높은 평균 승률을 기록했습니다. Greedy 상대에서도 100k 모델은 두 알고리즘 모두 100% 승률을 보였습니다.
2. **DQN vs. Double DQN:** 기본 학습에서 어느 한 알고리즘이 모든 상대와 학습 budget에서 일관되게 우수하지는 않았습니다.
3. **Minimax 혼합:** 균등 혼합 Double DQN은 기본 100k 모델보다 Minimax 깊이 4·6 상대 승률이 높았지만, 각 조건은 6경기뿐입니다.
4. **Generalization:** Random과 Greedy에 대한 높은 승률만으로 Minimax 대응 능력을 보장할 수 없습니다.

최종 집계 값은 [final_summary.csv](results/final_summary.csv)에 저장되어 있습니다.
혼합 모델의 집계는 [Minimax 2 혼합](results/minimax2_mix/summary.csv)과 [균등 혼합](results/minimax246_mix/summary.csv)에 별도로 저장되어 있습니다.
기존 평가의 [30k 결과](results/tables/matches.csv), [100k 결과](results/extended_100k/matches.csv), [Minimax 깊이별 결과](results/minimax_depth/matches.csv)와 [30k 추가 경기 결과](results/model_comparison/new_30k_matches.csv)도 확인할 수 있습니다. 기존 실험의 [학습 보상](results/figures/episode_reward.png), [학습 손실](results/figures/loss.png), [깊이별 승률](results/minimax_depth/figures/win_rate_by_depth.png) 그래프도 제공됩니다.

## 5. 설치 및 실행

### Requirements

- Python 3.11
- PyTorch
- NumPy
- Matplotlib
- pytest

```bash
python -m pip install -r requirements.txt
python -m pytest
```

Conda를 사용하는 경우 다음과 같이 환경을 생성할 수 있습니다.

```bash
conda create -n kalah-rl python=3.11
conda activate kalah-rl
python -m pip install -r requirements.txt
```

Windows PowerShell에서 `conda activate`가 현재 셸을 활성화하지 않는다면, 다음 명령으로 활성화된 명령 프롬프트를 열 수 있습니다.

```powershell
$condaBase = conda info --base
& $env:ComSpec /k "call `"$condaBase\Scripts\activate.bat`" kalah-rl"
```

### Play

사람 대 Minimax:

```bash
python play.py --first human --second minimax
```

사람 대 학습된 Double DQN:

```bash
python play.py --first human --second model --second-checkpoint checkpoints/double_dqn-seed1/model.pt
```

AI 대 AI:

```bash
python play.py --first greedy --second minimax
```

Minimax의 탐색 깊이는 2, 4, 6 중 선택할 수 있으며, 생략하면 기본값은 4입니다. Minimax는 결정론적으로 행동하므로 별도의 난수 시드를 사용하지 않습니다.

```bash
python play.py --first human --second minimax --second-minimax-depth 6
```

Minimax 혼합으로 학습한 Double DQN도 이름과 모델 Seed를 선택해 플레이할 수 있습니다. 모델 Seed는 생략하면 1입니다.

```powershell
python play.py --first human --second double-dqn-minimax2 --second-model-seed 1
python play.py --first human --second double-dqn-minimax246 --second-model-seed 3
python play.py --first double-dqn-minimax2 --first-model-seed 2 --second human
python play.py --first double-dqn-minimax2 --first-model-seed 1 --second double-dqn-minimax246 --second-model-seed 3
```

`--first-model-seed`와 `--second-model-seed`는 각각 1, 2, 3 중 선택하며, 기존 `--seed`는 Random 에이전트의 난수 시드입니다. `--seed`의 기본값은 1이며, 후공 Random 에이전트에는 이 값에 1을 더한 시드를 사용합니다. `--first model` 또는 `--second model`과 `--first-checkpoint` / `--second-checkpoint`로 원하는 체크포인트를 직접 지정하는 방식도 그대로 사용할 수 있습니다.

콘솔 예시:

```text
P2 pits (1 to 6): [4, 4, 4, 4, 4, 4]  store: 0
P1 pits (6 to 1): [4, 4, 4, 4, 4, 4]  store: 0
Choose a pit (1-6), valid: [6, 5, 4, 3, 2, 1]:
```

사람 쪽 구덩이는 왼쪽부터 6~1번입니다. `valid`의 `-`는 선택할 수 없는 빈 구덩이입니다.

### Train

30k DQN 학습 예시:

```bash
python main.py train --algorithm dqn --seed 1 --steps 30000 --output checkpoints/dqn-seed1
```

30k Double DQN 학습 예시:

```bash
python main.py train --algorithm double_dqn --seed 1 --steps 30000 --output checkpoints/double_dqn-seed1
```

각 알고리즘에 대해 Seed를 1, 2, 3으로 바꾸어 실행합니다. 100k 학습은 다음과 같이 실행하며, 30k 실험과 같은 초기 탐험 감소 조건을 사용합니다.

```bash
python main.py train --algorithm dqn --seed 1 --steps 100000 --epsilon-decay-steps 24000 --output checkpoints/extended_100k/dqn-seed1
```

다른 Seed와 Double DQN도 같은 방식으로 실행합니다. 각 학습 폴더에는 최종 모델(`model.pt`), 설정(`config.json`), 학습 로그가 생성됩니다.
기존 출력 경로로 다시 학습하면 모델과 로그가 덮어써지므로, 기존 결과를 보존하려면 다른 출력 경로를 사용하세요.

### Minimax 혼합 추가 실험

`--opponent-mix minimax2`는 매 에피소드에 Random 20%, Greedy 20%, Minimax depth 2 60% 확률로 상대를 선택합니다. 옵션을 생략하면 기존 Random 50%, Greedy 50%를 사용합니다. 아래 예시는 기존 100k 모델을 이어서 학습하지 않고 처음부터 학습합니다.

```powershell
python main.py train --algorithm double_dqn --seed 1 --steps 100000 --epsilon-decay-steps 24000 --opponent-mix minimax2 --output checkpoints\minimax2_mix\double_dqn-seed1
```

Seed 2와 3도 각각 다른 출력 폴더에 학습한 뒤 `python evaluate_minimax_mix.py --output results\minimax2_mix_reproduced`를 실행하면 기존 100k Double DQN과 같은 조건으로 평가합니다. 출력 폴더가 이미 있으면 덮어쓰지 않으므로 새 경로를 지정해야 합니다. 학습 명령은 기존 출력 폴더를 덮어쓸 수 있으니 먼저 대상 경로를 확인하세요. 기존 [경기별 결과](results/minimax2_mix/matches.csv), [95% 신뢰구간 집계](results/minimax2_mix/summary.csv), [기존 모델과 비교](results/minimax2_mix/comparison.csv)를 참고하세요.

Random, Greedy, Minimax 깊이 2·4·6을 각각 20%로 선택하려면 `--opponent-mix minimax246`을 사용합니다. 예를 들어 다음 명령은 기존 모델과 별도로 처음부터 학습합니다.

```powershell
python main.py train --algorithm double_dqn --seed 1 --steps 100000 --epsilon-decay-steps 24000 --opponent-mix minimax246 --output checkpoints\minimax246_mix\double_dqn-seed1
```

세 시드를 학습한 뒤 `python evaluate_minimax_mix.py --opponent-mix minimax246 --output results\minimax246_mix_reproduced`로 같은 평가를 수행합니다. 출력 폴더가 이미 있으면 덮어쓰지 않으므로 새 경로를 지정해야 합니다. 학습 출력 폴더는 명령 실행 전에 별도로 확인해야 합니다.

시드·선후공 조건은 앞선 실험과 같으며 결정론적 상대당 6경기입니다. [경기별 결과](results/minimax246_mix/matches.csv), [95% 신뢰구간 집계](results/minimax246_mix/summary.csv), [기존 모델과 비교](results/minimax246_mix/comparison.csv)를 참고하세요.

### Reproduce the Final Evaluation

12개 체크포인트(2 algorithms × 2 training budgets × 3 seeds)가 준비되면 다음 명령으로 모든 모델을 동일한 평가 조건에서 비교할 수 있습니다.

```bash
python evaluate_benchmark.py
```

다음 결과를 `results/benchmark/`에 생성합니다.

- `matches.csv`: 모델·Seed·상대·선후공별 개별 평가 결과
- `summary.csv`: Seed 평균 및 95% confidence interval
- `experiment_config.json`: 평가 조건과 집계 방법

기존 결과를 덮어쓰지 않도록 출력 폴더가 이미 존재하면 실행을 중단합니다. 새로 평가하려면 기존 폴더를 백업하거나 이름을 변경한 뒤 실행하세요.

## 6. Pretrained Checkpoints

저장소에 포함된 최종 모델을 사용할 수 있습니다. 각 모델은 Seed 1, 2, 3의 가중치와 `config.json`을 제공합니다.

| Model | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| DQN · 30k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/dqn-seed1/model.pt) · [Config](checkpoints/dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/dqn-seed2/model.pt) · [Config](checkpoints/dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/dqn-seed3/model.pt) · [Config](checkpoints/dqn-seed3/config.json) |
| Double DQN · 30k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/double_dqn-seed1/model.pt) · [Config](checkpoints/double_dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/double_dqn-seed2/model.pt) · [Config](checkpoints/double_dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/double_dqn-seed3/model.pt) · [Config](checkpoints/double_dqn-seed3/config.json) |
| DQN · 100k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/dqn-seed1/model.pt) · [Config](checkpoints/extended_100k/dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/dqn-seed2/model.pt) · [Config](checkpoints/extended_100k/dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/dqn-seed3/model.pt) · [Config](checkpoints/extended_100k/dqn-seed3/config.json) |
| Double DQN · 100k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/double_dqn-seed1/model.pt) · [Config](checkpoints/extended_100k/double_dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/double_dqn-seed2/model.pt) · [Config](checkpoints/extended_100k/double_dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/extended_100k/double_dqn-seed3/model.pt) · [Config](checkpoints/extended_100k/double_dqn-seed3/config.json) |
| Double DQN · Minimax 2 혼합 · 100k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax2_mix/double_dqn-seed1/model.pt) · [Config](checkpoints/minimax2_mix/double_dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax2_mix/double_dqn-seed2/model.pt) · [Config](checkpoints/minimax2_mix/double_dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax2_mix/double_dqn-seed3/model.pt) · [Config](checkpoints/minimax2_mix/double_dqn-seed3/config.json) |
| Double DQN · 균등 혼합 · 100k | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax246_mix/double_dqn-seed1/model.pt) · [Config](checkpoints/minimax246_mix/double_dqn-seed1/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax246_mix/double_dqn-seed2/model.pt) · [Config](checkpoints/minimax246_mix/double_dqn-seed2/config.json) | [Model](https://raw.githubusercontent.com/cksals314/kalah-rl/main/checkpoints/minimax246_mix/double_dqn-seed3/model.pt) · [Config](checkpoints/minimax246_mix/double_dqn-seed3/config.json) |

최종 가중치와 설정만 Git에 포함하며 중간 체크포인트와 개별 학습 로그는 제외합니다.

## Project Structure

```text
agents/                  DQN network and baseline agents
environment/             Kalah game engine and RL environment
evaluation/              Match execution and evaluation utilities
training/                DQN and Double DQN training
tests/                   Unit and integration tests
checkpoints/             Final model weights and training configurations
results/final_summary.csv Consolidated results reported in this README
evaluate_benchmark.py    Unified evaluation for all models and opponents
evaluate_minimax_mix.py Minimax-mixture Double DQN evaluation
main.py                  Training and single-opponent evaluation CLI
play.py                  Console gameplay
```
