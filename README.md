# Kalah 강화학습: DQN과 Double DQN

두 플레이어가 대전하는 보드게임 **Kalah**에서 DQN과 Double DQN을 학습하고 Random, Greedy, Minimax 상대와 비교하는 프로젝트입니다. 같은 게임 엔진을 학습, 평가, 콘솔 플레이에 사용합니다.

- Random과 Greedy를 섞어 학습하고, Minimax를 포함한 상대와 평가
- 두 알고리즘의 직접 대전 및 선공·후공별 승률과 점수 차이 기록
- 사람 대 AI 또는 AI 대 AI 콘솔 플레이
- 실험 결과 CSV, 학습 그래프와 [보고서 PDF](reports/final_report.pdf) · [PPTX](reports/final_report.pptx) 제공

> **모델 가중치:** 알고리즘별 3개 시드의 최종 체크포인트가 저장소에 포함되어 있습니다. Random, Greedy, Minimax는 가중치 없이 사용할 수 있습니다.

## 게임 규칙

- 각 플레이어는 작은 구덩이 6개와 저장소 1개를 가지며, 각 구덩이에는 처음에 돌 4개씩 들어 있습니다.
- 자기 차례에 돌이 있는 구덩이를 선택하면 그 돌을 다음 구덩이에 하나씩 뿌립니다. 자기 저장소에도 돌을 놓지만 상대 저장소는 건너뜁니다.
- 마지막 돌이 자기 저장소에 들어가면 추가 턴을 얻습니다.
- 마지막 돌이 자기 쪽의 빈 구덩이에 들어가고 반대편에 돌이 있다면, 그 돌과 마지막 돌을 자기 저장소로 가져옵니다.
- 어느 한쪽의 구덩이가 모두 비면 게임이 끝나고, 남은 돌은 각 소유자의 저장소로 옮깁니다. 최종 저장소에 돌이 더 많은 플레이어가 승리합니다.

## 설치

Python 3.11과 CPU를 기준으로 실험했습니다. 프로젝트 루트에서 아래 명령을 실행하세요.

### Conda 사용

Conda가 설치되어 있다면 환경을 생성합니다. 이미 `kalah-rl` 환경이 있으면 이 단계는 생략하세요.

```powershell
conda create -n kalah-rl python=3.11
```

Windows PowerShell에서 `conda` 명령이 사용 가능하다면, 다음 명령으로 환경이 활성화된 명령 프롬프트를 엽니다.

```powershell
$condaBase = conda info --base
& $env:ComSpec /k "call `"$condaBase\Scripts\activate.bat`" kalah-rl"
```

또는 Anaconda Prompt / Miniconda Prompt에서 `conda activate kalah-rl`을 실행하세요. macOS와 Linux에서는 Conda가 초기화된 터미널에서 같은 활성화 명령을 사용합니다.

### 의존성 설치 및 확인

활성화된 터미널에서 실행합니다.

```text
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements.txt
python -m pytest
```

첫 명령의 Python 경로가 `kalah-rl` 환경을 가리키는지 확인하세요. Windows PowerShell에서 열린 명령 프롬프트를 닫고 돌아가려면 `exit`를 입력합니다.

## 콘솔 플레이

환경을 활성화한 뒤 프로젝트 루트에서 실행하세요.

**Minimax와 대전** — 가중치가 필요 없습니다.

```text
python play.py --first human --second minimax
python play.py --first minimax --second human
```

첫 번째 명령은 사람이 선공, 두 번째는 사람이 후공입니다. Minimax는 기본적으로 4개 행동 깊이까지 탐색합니다.

**학습된 모델과 대전** — 저장소에 포함된 체크포인트를 사용합니다.

```text
python play.py --first human --second model --second-checkpoint checkpoints\double_dqn-seed1\model.pt
python play.py --first model --first-checkpoint checkpoints\double_dqn-seed1\model.pt --second human
```

macOS와 Linux에서는 아래 명령에 쓰인 경로의 `\`를 `/`로 바꾸세요. DQN을 사용하려면 체크포인트를 `checkpoints\dqn-seed1\model.pt`로 바꾸세요. `--first`와 `--second`에는 `human`, `random`, `greedy`, `minimax`, `model`을 지정할 수 있습니다. 예를 들어 `python play.py --first greedy --second minimax`로 AI끼리 대전할 수 있습니다. `model`에는 해당 플레이어의 `--first-checkpoint` 또는 `--second-checkpoint`가 필요합니다.

| 알고리즘 | 시드 1 | 시드 2 | 시드 3 |
|---|---|---|---|
| DQN | [모델](checkpoints/dqn-seed1/model.pt) | [모델](checkpoints/dqn-seed2/model.pt) | [모델](checkpoints/dqn-seed3/model.pt) |
| Double DQN | [모델](checkpoints/double_dqn-seed1/model.pt) | [모델](checkpoints/double_dqn-seed2/model.pt) | [모델](checkpoints/double_dqn-seed3/model.pt) |

각 모델은 30,000 transition 학습 결과입니다. 중간 체크포인트와 로컬 학습 로그는 Git에 포함하지 않습니다.

### 화면과 입력

```text
P2 pits (1 to 6): [4, 4, 4, 4, 4, 4]  store: 0
P1 pits (6 to 1): [4, 4, 4, 4, 4, 4]  store: 0
Choose a pit (1-6), valid: [6, 5, 4, 3, 2, 1]:
```

사람의 구덩이는 아래쪽에 왼쪽부터 **6, 5, 4, 3, 2, 1번**입니다. 숫자는 돌 개수이고 `store`는 해당 줄 플레이어의 저장소입니다. 사람의 돌은 오른쪽으로 뿌려져 1번 다음에 자기 저장소로 들어갑니다. 두 사람이 대전하면 현재 차례인 사람이 아래에 표시됩니다.

선택할 번호를 입력하고 Enter를 누르세요. `valid`의 `-`는 선택할 수 없는 빈 구덩이입니다. 예를 들어 `[6, 5, -, 3, 2, -]`에서는 4번과 1번을 선택할 수 없습니다. 처음 상태에서 4번을 선택하면 마지막 돌이 저장소에 놓여 추가 턴을 얻습니다. 각 수의 선택 번호, 획득한 돌과 추가 턴 여부가 표시되며 종료 시 점수와 승자가 나옵니다. 중단하려면 `Ctrl+C`를 누르세요.

## 에이전트와 학습 방법

| 에이전트 | 행동 방식 |
|---|---|
| Random | 유효한 구덩이 중 무작위 선택 |
| Greedy | 추가 턴을 우선하고, 그다음 즉시 얻는 저장소 돌을 비교 |
| Minimax | Alpha-Beta 가지치기를 이용한 깊이 4 탐색 |
| DQN / Double DQN | 학습된 Q-network에서 유효 행동 중 가장 높은 Q-value 선택 |

Minimax의 비종료 상태 평가는 저장소 돌 차이 + 0.1 × 구덩이 돌 차이를 사용합니다. 탐색 깊이가 제한되어 있으므로 최적 플레이를 보장하지 않습니다.

학습 환경은 한 에이전트 관점의 Gymnasium **스타일** `reset`/`step` 인터페이스입니다. Gymnasium 클래스의 구현체는 아닙니다. 학습자가 행동한 뒤에는 상대의 차례를 내부적으로 진행하고, 학습자의 다음 차례나 게임 종료 시 상태를 반환합니다. 선공과 후공은 에피소드마다 번갈아 배정하며, 상대는 에피소드마다 Random과 Greedy 중 각각 50% 확률로 선택합니다.

- **상태:** 행동하는 에이전트 기준 자기 구덩이 6개·자기 저장소·상대 구덩이 6개·상대 저장소의 돌 수를 각각 48로 나눈 14개 값
- **행동:** 자기 구덩이 6개 중 하나. 빈 구덩이는 선택과 다음 상태의 Q-value 계산에서 마스킹
- **보상:** 비종료 시 0, 종료 시 `(자기 저장소 - 상대 저장소) / 48`
- **모델:** 14 → 128 → 128 → 6 MLP, ReLU; DQN과 Double DQN은 동일한 구조 사용
- **차이:** DQN은 타깃 네트워크에서 다음 행동의 최대값을 구하고, Double DQN은 온라인 네트워크로 행동을 선택한 후 타깃 네트워크로 평가

### 학습

```text
python main.py train --algorithm dqn --seed 1 --steps 30000 --output checkpoints\dqn-seed1
python main.py train --algorithm double_dqn --seed 1 --steps 30000 --output checkpoints\double_dqn-seed1
```

기본 설정은 Adam 학습률 0.0005, 할인율 0.99, 리플레이 버퍼 50,000, 배치 64, 학습 시작 1,000 transition, 타깃 네트워크 갱신 500 gradient update입니다. Epsilon은 전체 transition의 80%에 걸쳐 1.0에서 0.05까지 선형 감소합니다. CPU에서 학습합니다.

출력 폴더에 `model.pt`, 5,000 transition 간격 및 마지막 시점의 `model-<step>.pt`, `config.json`, `training.csv`, `loss.csv`, `evaluation.csv`가 생성됩니다. **같은 출력 폴더를 다시 사용하면 기존 파일이 덮어써지므로** 필요한 결과는 다른 폴더에 보관하세요.

### 평가

```text
python main.py evaluate --agent model --checkpoint checkpoints\dqn-seed1\model.pt --opponent random --games 100 --output results\tables\dqn-random.csv
python main.py evaluate --agent model --checkpoint checkpoints\dqn-seed1\model.pt --opponent model --opponent-checkpoint checkpoints\double_dqn-seed1\model.pt --output results\tables\head-to-head.csv
```

`--games`는 **좌석별** 경기 수입니다. 좌석을 교환해 두 행을 출력하며, `seat=0`은 `--agent`가 선공, `seat=1`은 후공입니다. 승률·무승부율·패배율과 `--agent` 기준 평균 최종 점수 차이를 CSV에 저장합니다. 모델 평가는 탐험 없이 유효 행동 중 최대 Q-value를 선택합니다. 가중치는 신뢰할 수 있는 출처의 파일만 사용하세요.

## 실험 결과

CPU, Python 3.11.15, PyTorch 2.15.0+cpu, NumPy 2.4.6, Matplotlib 3.11.2에서 알고리즘별 3개 시드로 각각 30,000 transition을 학습했습니다. 아래 승률은 시드와 선공·후공을 균등하게 평균한 값입니다.

| 상대 | DQN | Double DQN |
|---|---:|---:|
| Random | 78.5% | 83.2% |
| Greedy | 83.3% | 66.7% |
| Minimax | 0.0% | 16.7% |

Random은 모델 시드·좌석별 100경기입니다. Greedy와 Minimax는 결정론적 조건에서 모델 시드·좌석별 한 경기이므로 각 알고리즘의 상대별 결과는 6경기뿐입니다. DQN 대 Double DQN은 9개 시드 조합에 대해 좌석을 교환했으며 DQN 승률은 50.0%입니다. 결정론적 조건의 동일한 반복 경기를 독립적인 표본으로 취급하지 않습니다. 좌석 균형 평균이 게임 자체의 선공 우위를 제거하는 것은 아닙니다. 적은 시드와 깊이 제한 Minimax를 고려하면 결과는 최적 전략이나 일반적인 알고리즘 우열의 증거가 아닙니다.

- [좌석별 결과 CSV](results/tables/matches.csv) · [실험 설정과 라이브러리 버전](results/tables/experiment_config.json)
- [에피소드 보상](results/figures/episode_reward.png) · [학습 손실](results/figures/loss.png) · [Random 상대 평가](results/figures/evaluation.png)
- [보고서 PDF](reports/final_report.pdf) · [PPTX](reports/final_report.pptx)

### 전체 실험 재현

저장소에 포함된 최종 모델만으로는 전체 실험을 재생성할 수 없습니다. 위 학습 명령을 알고리즘별 시드 1, 2, 3으로 다시 실행하여 `checkpoints\dqn-seed1`부터 `checkpoints\dqn-seed3`, `checkpoints\double_dqn-seed1`부터 `checkpoints\double_dqn-seed3`까지 여섯 폴더에 학습 설정과 로그를 생성합니다. 이때 포함된 모델도 덮어쓰게 되므로 보관이 필요하다면 미리 백업하세요. 이후 실행하세요.

```text
python experiments.py
python make_report.py
```

두 명령은 `results`의 실험 표·그래프·로그와 `reports`의 보고서를 다시 생성하고 기존 파일을 덮어씁니다. 학습 중간 평가는 5,000 transition마다 Random 좌석별 10경기와 Greedy 좌석별 1경기를 수행합니다. 결과의 세부 조건과 시드는 실험 설정 파일을 참고하세요.

## 프로젝트 구조

```text
agents/        기준 에이전트와 Q-network
environment/   Kalah 게임 규칙과 학습 환경
evaluation/    대전 및 좌석별 평가
training/      DQN / Double DQN 학습
tests/         게임·학습·플레이·보고서 테스트
main.py        학습 및 평가 명령
play.py        콘솔 플레이
experiments.py 전체 평가 및 그래프 생성
make_report.py PPTX 및 PDF 보고서 생성
results/       평가 결과, 학습 로그 요약 및 그래프
reports/       PDF 및 PPTX 보고서
checkpoints/   최종 모델 6개 (중간 체크포인트와 학습 로그는 Git 제외)
```
