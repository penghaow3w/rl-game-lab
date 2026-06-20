"""
Flappy Bird 游戏环境（兼容 Gymnasium 风格的接口）

状态空间（5维）：
  0. bird_y / SCREEN_HEIGHT       (归一化 0~1)
  1. bird_velocity / 10           (归一化 ~ -1~1)
  2. next_pipe_x / SCREEN_WIDTH   (归一化 0~1)
  3. next_pipe_gap_center_y / SCREEN_HEIGHT (归一化 0~1)
  4. distance_to_gap_center        (归一化 -1~1)

动作空间（2维）：
  0. 什么都不做（自由落体）
  1. 拍翅膀（向上跳）

奖励：
  +0.1  每帧存活
  +1.0  通过一个管道
  +0~0.5 管道接近时对准间隙中心的奖励
  -1.0  撞到管道/地面/天花板
"""

import math
import random
import numpy as np
import pygame


# ---------- 常量 ----------
SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
FPS = 30

# 物理参数
GRAVITY = 0.4
FLAP_STRENGTH = -7
MAX_VELOCITY = 10
BIRD_X = 60  # 小鸟固定水平位置

# 管道参数
PIPE_WIDTH = 52
PIPE_GAP = 180       # 上下管道之间的间隙（对新手AI友好）
PIPE_VELOCITY = -2   # 管道左移速度（慢一点让 AI 有更多时间反应）
PIPE_SPAWN_INTERVAL = 120  # 帧（管道间距放宽）

# 地面
GROUND_HEIGHT = 100

# 颜色
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
DARK_GREEN = (0, 150, 0)
BLUE = (135, 206, 235)
YELLOW = (255, 255, 0)


class Pipe:
    """管道对（上 + 下）"""

    def __init__(self, x):
        self.x = x
        self.gap_y = random.randint(80, SCREEN_HEIGHT - GROUND_HEIGHT - PIPE_GAP - 80)
        self.top_height = self.gap_y
        self.bottom_y = self.gap_y + PIPE_GAP
        self.passed = False  # 小鸟是否已通过此管道


class FlappyBirdEnv:
    """
    Flappy Bird 环境

    Args:
        render_mode: None=不渲染（训练时）, "human"=显示窗口（评估时）
    """

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.screen = None
        self.clock = None

        # 状态空间维度
        self.state_dim = 5
        self.action_dim = 2

        # 游戏状态
        self.reset()

    def reset(self):
        """重置游戏，返回初始状态"""
        self.bird_y = SCREEN_HEIGHT // 2
        self.bird_velocity = 0
        self.pipes = []
        self.frame_count = 0
        self.score = 0
        self.done = False

        # 初始生成一个管道
        self.pipes.append(Pipe(SCREEN_WIDTH + 50))

        return self._get_state(), {}

    def step(self, action):
        """
        执行一步游戏

        Args:
            action: 0=不动, 1=拍翅膀

        Returns:
            state, reward, done, truncated, info
        """
        if self.done:
            return self._get_state(), 0.0, True, False, {"score": self.score}

        # 1. 处理动作
        if action == 1:
            self.bird_velocity = FLAP_STRENGTH

        # 2. 物理更新
        self.bird_velocity += GRAVITY
        self.bird_velocity = max(-MAX_VELOCITY, min(MAX_VELOCITY, self.bird_velocity))
        self.bird_y += self.bird_velocity

        # 3. 管道更新
        for pipe in self.pipes:
            pipe.x += PIPE_VELOCITY

        # 移除屏幕外的管道
        self.pipes = [p for p in self.pipes if p.x + PIPE_WIDTH > 0]

        # 生成新管道
        self.frame_count += 1
        if self.frame_count % PIPE_SPAWN_INTERVAL == 0:
            self.pipes.append(Pipe(SCREEN_WIDTH))

        # 4. 碰撞检测
        reward = 0.1  # 每帧存活奖励
        bird_rect = pygame.Rect(
            BIRD_X - 12, int(self.bird_y) - 12, 24, 24
        )

        # 天花板 / 地面碰撞
        if self.bird_y <= 0 or self.bird_y >= SCREEN_HEIGHT - GROUND_HEIGHT:
            self.done = True
            reward = -1.0
            return self._get_state(), reward, self.done, False, {"score": self.score}

        # 管道碰撞
        for pipe in self.pipes:
            top_rect = pygame.Rect(pipe.x, 0, PIPE_WIDTH, pipe.top_height)
            bottom_rect = pygame.Rect(pipe.x, pipe.bottom_y, PIPE_WIDTH,
                                       SCREEN_HEIGHT - pipe.bottom_y)

            if bird_rect.colliderect(top_rect) or bird_rect.colliderect(bottom_rect):
                self.done = True
                reward = -1.0
                return self._get_state(), reward, self.done, False, {"score": self.score}

        # 5. 通过管道奖励（管道左缘一过小鸟中心就计分）
        for pipe in self.pipes:
            if not pipe.passed and pipe.x < BIRD_X:
                pipe.passed = True
                self.score += 1
                reward += 1.0

        # 6. 管道对齐引导：管道接近时，根据小鸟与间隙中心的距离给奖励
        for pipe in self.pipes:
            if not pipe.passed:
                dist = pipe.x - BIRD_X
                if 0 < dist < 120:  # 管道在接近小鸟
                    gap_center = pipe.gap_y + PIPE_GAP / 2
                    off_center = abs(self.bird_y - gap_center)
                    # 间隙半宽范围内：越居中奖励越高
                    half_gap = PIPE_GAP / 2
                    if off_center < half_gap:
                        bonus = (1.0 - off_center / half_gap) * 0.5
                        reward += bonus
                    # 不在间隙范围内不给惩罚（靠碰撞负奖励就够了）
                break  # 只处理最近的未通过管道

        # 7. 渲染（上面 1-6 是游戏逻辑）
        if self.render_mode == "human":
            self._render()

        return self._get_state(), reward, self.done, False, {"score": self.score}

    def _get_state(self):
        """构建 5 维状态向量"""
        # 找到最近的未通过管道
        next_pipe = None
        for p in self.pipes:
            if not p.passed:
                next_pipe = p
                break
        if next_pipe is None and self.pipes:
            next_pipe = self.pipes[-1]

        if next_pipe is None:
            # 兜底：没有管道时，给默认值
            return np.array([0.5, 0.0, 0.0, 0.5, 0.0], dtype=np.float32)

        gap_center = next_pipe.gap_y + PIPE_GAP / 2

        state = np.array([
            self.bird_y / SCREEN_HEIGHT,                    # 0~1
            self.bird_velocity / MAX_VELOCITY,               # -1~1
            next_pipe.x / SCREEN_WIDTH,                      # 0~1
            gap_center / SCREEN_HEIGHT,                      # 0~1
            (self.bird_y - gap_center) / (SCREEN_HEIGHT / 2),  # -1~1
        ], dtype=np.float32)

        return state

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None

    def _render(self):
        """用 pygame 绘制游戏画面"""
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("Flappy Bird - DQN")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 24)

        # 处理窗口关闭事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        # 背景
        self.screen.fill(BLUE)

        # 管道
        for pipe in self.pipes:
            # 上管道
            top_rect = pygame.Rect(pipe.x, 0, PIPE_WIDTH, pipe.top_height)
            pygame.draw.rect(self.screen, GREEN, top_rect)
            pygame.draw.rect(self.screen, DARK_GREEN, top_rect, 3)
            # 下管道
            bottom_rect = pygame.Rect(pipe.x, pipe.bottom_y, PIPE_WIDTH,
                                       SCREEN_HEIGHT - pipe.bottom_y)
            pygame.draw.rect(self.screen, GREEN, bottom_rect)
            pygame.draw.rect(self.screen, DARK_GREEN, bottom_rect, 3)

        # 小鸟（黄色圆）
        pygame.draw.circle(self.screen, YELLOW, (BIRD_X, int(self.bird_y)), 12)

        # 地面
        ground_rect = pygame.Rect(0, SCREEN_HEIGHT - GROUND_HEIGHT,
                                   SCREEN_WIDTH, GROUND_HEIGHT)
        pygame.draw.rect(self.screen, (139, 90, 43), ground_rect)
        pygame.draw.rect(self.screen, (100, 65, 30), ground_rect, 2)

        # 分数
        score_text = self.font.render(f"Score: {self.score}", True, BLACK)
        self.screen.blit(score_text, (10, 10))

        pygame.display.flip()
        self.clock.tick(FPS)