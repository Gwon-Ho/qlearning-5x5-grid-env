import sys
import math
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Set

# Gym은 커스텀 Env의 베이스만 사용 (환경은 5x5 GridWorld)
import gym
from gym import spaces

# -------- PyQt5 GUI --------
from PyQt5.QtCore import Qt, QTimer, QRectF
from PyQt5.QtGui import QPainter, QPen, QBrush, QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QSizePolicy
)

# =========================
# 1) 환경 정의 (5x5 GridWorld)
# =========================
class GridWorld5x5Env(gym.Env):
    """
    좌표계: (x, y), 좌상단 (0,0), 우하단 (4,4)
    액션: 0=Up, 1=Down, 2=Left, 3=Right

    보상 설계(왜 이렇게 했는가?):
    - 매 스텝 -1 : "시간 비용(time penalty)"을 줘서 배회를 억제하고, 자연스럽게 "최단 경로"를 학습하게 함.
    - 목표 도달 +20 : 희소 보상(sparse reward) 문제에서 성공 신호를 강하게 줌. 이 크기는 대략 예상 최단 경로 길이(우회 포함 10~12스텝)를 상회하도록 설정해
      도달 시 총 리턴이 양(+)이 되게 유도함. (예: L=11이면 -11 + 20 = +9)
    - 벽/경계 충돌: 실제 이동이 불가하면 제자리 유지 + 여전히 -1 (충돌/정체에도 비용이 든다는 신호)
      * 더 강한 제재가 필요하면 이 지점에 추가 페널티(예: -2/-3)를 줄 수 있음.

    벽: 3칸 연속 2개 (충돌 불가, 이동 시 제자리)
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self):
        super().__init__()
        self.size = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        # 3칸 연속 벽 2개 (예시: 가로 + 세로)
        self.walls: Set[Tuple[int, int]] = {
            (1, 1), (3, 1),
            (2, 2),
            (1, 3), (3, 3),
        }

        self.action_space = spaces.Discrete(4)                 # U, D, L, R
        self.observation_space = spaces.Discrete(self.size**2) # 25 states (정수 인덱스 0~24)
        self.max_steps = 100
        self._reset_state()

    def _reset_state(self):
        self.pos = tuple(self.start)
        self.steps = 0

    def _to_index(self, pos: Tuple[int, int]) -> int:
        # (x,y) → 정수 상태 인덱스: row-major 방식으로 평탄화
        x, y = pos
        return y * self.size + x

    def _from_index(self, idx: int) -> Tuple[int, int]:
        # 정수 상태 인덱스 → (x,y)
        return (idx % self.size, idx // self.size)

    def _in_bounds(self, x: int, y: int) -> bool:
        # 격자 범위 검사: 0 <= 좌표 < size
        return 0 <= x < self.size and 0 <= y < self.size

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._to_index(self.pos)

    def step(self, action: int):
        self.steps += 1
        x, y = self.pos
        # 행동(Action) 적용: 후보 좌표 계산
        if action == 0:      # Up
            nx, ny = x, y - 1
        elif action == 1:    # Down
            nx, ny = x, y + 1
        elif action == 2:    # Left
            nx, ny = x - 1, y
        elif action == 3:    # Right
            nx, ny = x + 1, y
        else:  # 방어적 처리
            nx, ny = x, y

        # 경계/벽이면 무시(제자리), 가능하면 이동
        if self._in_bounds(nx, ny) and (nx, ny) not in self.walls:
            self.pos = (nx, ny)

        # --- 보상 함수의 의도 ---
        # 기본은 -1(시간 비용) → 최단 경로 유도
        reward = -1
        done = False
        # 목표 도달 시 큰 보상으로 성공 신호를 강조
        if self.pos == self.goal:
            reward = +20
            done = True
        elif self.steps >= self.max_steps:  # 루프 방지
            done = True

        return self._to_index(self.pos), reward, done, {}

# =========================
# 2) Q-learning 트레이너
# =========================
@dataclass
class RLConfig:
    num_episodes: int = 100
    alpha: float = 0.1       # 학습률 α: TD 오차를 Q에 얼마나 반영할지(0.05~0.3 권장 구간)
    gamma: float = 0.99      # 할인율 γ: 미래 보상 중요도(0.95~0.99)
    epsilon_start: float = 1.0   # 초기 탐험률 ε: 초반엔 거의 랜덤으로 지형 파악
    epsilon_end: float = 0.05    # 최소 탐험률: 후반 안정화
    epsilon_decay: float = 0.97  # 에피소드 종료마다 ε ← max(end, ε*decay)

class QLearningTrainer:
    def __init__(self, env: GridWorld5x5Env, cfg: RLConfig):
        self.env = env
        self.cfg = cfg
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        # Q(s,a): 행동가치함수(=가치 함수의 한 형태)
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float32)

        # 진행 상태 변수들
        self.episode = 0
        self.step_in_ep = 0
        self.epsilon = cfg.epsilon_start
        self.current_return = 0.0
        self.returns: List[float] = []

        self.state = self.env.reset()
        self.done = False
        self.last_reward = 0.0

    def reset_all(self):
        # 전체 학습/통계 리셋
        self.Q.fill(0.0)
        self.episode = 0
        self.step_in_ep = 0
        self.epsilon = self.cfg.epsilon_start
        self.current_return = 0.0
        self.returns.clear()
        self.state = self.env.reset()
        self.done = False
        self.last_reward = 0.0

    def epsilon_greedy(self, s: int) -> int:
        """정책(Policy) 적용 기준 — ε-greedy
        매 스텝마다 한 번:
          - 난수 < ε 이면 "탐험"(무작위 행동) → 새로운 경로/보상 탐색
          - 아니면 "활용"(argmax_a Q[s,a]) → 현재까지 배운 최선의 행동 사용
        ※ ε는 에피소드가 끝날 때 점진적으로 감소(탐험→활용 전환).
        """
        if np.random.rand() < self.epsilon:
            return int(self.env.action_space.sample())  # 탐험
        return int(np.argmax(self.Q[s]))                # 활용

    def value_function(self) -> np.ndarray:
        """상태가치함수 V(s) = max_a Q(s,a)
        시각화(GUI)에서는 이 값을 히트맵과 숫자로 표시.
        """
        return np.max(self.Q, axis=1).reshape(self.env.size, self.env.size)

    def step_once(self):
        """환경 1스텝 진행 + Q 업데이트. 에피소드 경계에서 ε 감소.
        Q-learning은 off-policy: 업데이트 시 다음 상태 s'에서 실제로 무엇을 하든,
        이론상 최적 행동의 가치 max_a' Q[s',a'] 를 사용해 학습한다는 점이 핵심.
        """
        if self.episode >= self.cfg.num_episodes:
            return  # 학습 종료

        if self.done:
            # --- 에피소드 종료 처리 ---
            self.returns.append(self.current_return)
            # 정책 적용 기준(2): 에피소드 경계에서 ε 감소 → 탐험↓, 활용↑
            self.epsilon = max(self.cfg.epsilon_end, self.epsilon * self.cfg.epsilon_decay)

            self.episode += 1
            self.step_in_ep = 0
            self.current_return = 0.0
            self.state = self.env.reset()
            self.done = False
            self.last_reward = 0.0
            return

        # --- 정책 적용 기준(1): 매 스텝마다 ε-greedy로 행동 선택 ---
        a = self.epsilon_greedy(self.state)

        # --- 환경 진행: (s,a) → (s', r, done) ---
        next_state, reward, done, _ = self.env.step(a)

        # --- Q-learning 업데이트(정책 평가 & 개선) ---
        # TD 타깃: r + γ * max_a' Q[s', a']   (종료 상태면 미래가치 0)
        td_target = reward + (0 if done else self.cfg.gamma * np.max(self.Q[next_state]))
        td_error = td_target - self.Q[self.state, a]
        self.Q[self.state, a] += self.cfg.alpha * td_error
        # ↑ α는 학습률, td_error는 "현재 추정과 타깃의 차이"(개선 여지)

        # --- 내부 상태/통계 갱신 ---
        self.last_reward = float(reward)
        self.current_return += float(reward)  # 에피소드 누적 보상(리턴)
        self.state = next_state
        self.step_in_ep += 1
        self.done = done

# =========================
# 3) PyQt5 GUI
# =========================
class GridCanvas(QWidget):
    def __init__(self, env: GridWorld5x5Env, trainer: QLearningTrainer, parent=None):
        super().__init__(parent)
        self.env = env
        self.trainer = trainer
        self.setMinimumSize(520, 520)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFont(QFont("Arial", 10))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        N = self.env.size
        cell = min(w, h) / N
        offset_x = (w - cell * N) / 2.0
        offset_y = (h - cell * N) / 2.0

        # 배경
        painter.fillRect(self.rect(), Qt.white)

        # Value function heatmap (V(s) = max_a Q)
        # * 학습이 진행될수록 목표로 가는 경로의 V(s)가 높아지고, 히트맵이 짙어진다.
        V = self.trainer.value_function()
        # 정규화 (시각화용)
        v_min = np.min(V)
        v_max = np.max(V)
        denom = (v_max - v_min + 1e-6)
        normV = (V - v_min) / denom

        for y in range(N):
            for x in range(N):
                cx = offset_x + x * cell
                cy = offset_y + y * cell
                rect = QRectF(cx, cy, cell, cell)

                # 벽 표시
                if (x, y) in self.env.walls:
                    painter.fillRect(rect, QBrush(Qt.black))
                else:
                    # value에 따라 푸른색 계열로 컬러 맵 (낮은 값: 연함, 높은 값: 진함)
                    lv = normV[y, x]  # 0~1
                    color_level = int(50 + lv * 205)  # 50~255
                    painter.fillRect(rect, QBrush(Qt.cyan).color().lighter(255 - (255 - color_level)))

                # 격자선
                painter.setPen(QPen(Qt.gray, 1))
                painter.drawRect(rect)

                # S/G/Agent 표시
                painter.setPen(QPen(Qt.black, 2))
                painter.setFont(QFont("Arial", 11))

                if (x, y) == self.env.start:
                    painter.drawText(rect, Qt.AlignCenter, "S")
                elif (x, y) == self.env.goal:
                    painter.drawText(rect, Qt.AlignCenter, "G")
                elif (x, y) == self.env.pos and (x, y) not in self.env.walls:
                    # 에이전트 원으로 표시
                    painter.setBrush(QBrush(Qt.blue))
                    painter.drawEllipse(
                        QRectF(cx + cell*0.25, cy + cell*0.25, cell*0.5, cell*0.5)
                    )

                # 값 텍스트 (벽 아니고 S/G도 값 표시)
                if (x, y) not in self.env.walls:
                    painter.setPen(QPen(Qt.darkBlue))
                    painter.setFont(QFont("Arial", 9))
                    v_text = f"{V[y, x]:.1f}"
                    painter.drawText(QRectF(cx + 3, cy + 3, cell - 6, cell - 6),
                                     Qt.AlignBottom | Qt.AlignRight, v_text)

class ControlPanel(QWidget):
    def __init__(self, trainer: QLearningTrainer, parent=None):
        super().__init__(parent)
        self.trainer = trainer

        self.lblEpisode = QLabel("Episode: 0")
        self.lblStep = QLabel("Step: 0")
        self.lblEpsilon = QLabel("Epsilon: 1.00")
        self.lblLastReward = QLabel("Last Reward: 0")
        self.lblReturn = QLabel("Return(ep): 0")
        self.lblAvg10 = QLabel("Avg Return(10): -")

        for lbl in [self.lblEpisode, self.lblStep, self.lblEpsilon,
                    self.lblLastReward, self.lblReturn, self.lblAvg10]:
            lbl.setFrameStyle(QFrame.Panel | QFrame.Sunken)
            lbl.setMargin(4)

        self.btnStart = QPushButton("Start")
        self.btnPause = QPushButton("Pause")
        self.btnReset = QPushButton("Reset")

        layout = QVBoxLayout()
        layout.addWidget(self.lblEpisode)
        layout.addWidget(self.lblStep)
        layout.addWidget(self.lblEpsilon)
        layout.addWidget(self.lblLastReward)
        layout.addWidget(self.lblReturn)
        layout.addWidget(self.lblAvg10)

        layout.addSpacing(10)
        layout.addWidget(self.btnStart)
        layout.addWidget(self.btnPause)
        layout.addWidget(self.btnReset)
        layout.addStretch(1)
        self.setLayout(layout)

    def update_stats(self):
        ep = self.trainer.episode
        st = self.trainer.step_in_ep
        eps = self.trainer.epsilon
        last_r = self.trainer.last_reward
        ret = self.trainer.current_return
        avg10 = np.mean(self.trainer.returns[-10:]) if len(self.trainer.returns) >= 1 else float('nan')

        self.lblEpisode.setText(f"Episode: {ep}/{self.trainer.cfg.num_episodes}")
        self.lblStep.setText(f"Step: {st}")
        self.lblEpsilon.setText(f"Epsilon: {eps:.2f}")
        self.lblLastReward.setText(f"Last Reward: {last_r:.1f}")
        self.lblReturn.setText(f"Return(ep): {ret:.1f}")
        self.lblAvg10.setText("Avg Return(10): " + ("{:.1f}".format(avg10) if not math.isnan(avg10) else "-"))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GridWorld 5x5 - Q-learning Visualizer (PyQt5)")

        self.env = GridWorld5x5Env()
        # 하이퍼파라미터: 필요 시 α/γ/ε 스케줄을 조정해 수렴 속도 및 탐험 성향을 튜닝
        self.cfg = RLConfig(num_episodes=100, alpha=0.1, gamma=0.99,
                            epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.97)
        self.trainer = QLearningTrainer(self.env, self.cfg)

        self.canvas = GridCanvas(self.env, self.trainer)
        self.panel = ControlPanel(self.trainer)

        # 버튼 연결
        self.panel.btnStart.clicked.connect(self.start_timer)
        self.panel.btnPause.clicked.connect(self.pause_timer)
        self.panel.btnReset.clicked.connect(self.reset_all)

        central = QWidget()
        h = QHBoxLayout()
        h.addWidget(self.canvas, 4)
        h.addWidget(self.panel, 1)
        central.setLayout(h)
        self.setCentralWidget(central)

        # 타이머: 스텝 진행 & 화면 갱신
        self.timer = QTimer(self)
        self.timer.setInterval(40)  # ms (학습 속도 조절)
        self.timer.timeout.connect(self.tick)

        self.resize(900, 600)

    def start_timer(self):
        if not self.timer.isActive():
            self.timer.start()

    def pause_timer(self):
        if self.timer.isActive():
            self.timer.stop()

    def reset_all(self):
        self.pause_timer()
        self.trainer.reset_all()
        self.canvas.update()
        self.panel.update_stats()

    def tick(self):
        # 1 스텝 진행 (정책 적용 → 환경 반응 → Q 업데이트)
        self.trainer.step_once()
        # 100 에피소드 끝나면 자동 정지
        if self.trainer.episode >= self.cfg.num_episodes:
            self.pause_timer()
        # GUI 갱신
        self.canvas.update()
        self.panel.update_stats()

# =========================
# 4) 엔트리포인트
# =========================
def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
