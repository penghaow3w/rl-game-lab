"""
评估训练好的 Flappy Bird DQN 模型

运行方式（在 Windows 终端中打开）：
  cd F:\ml\ml-project01
  python -m src.rl_flappybird.evaluate
"""

import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl_flappybird.flappy_env import FlappyBirdEnv
from src.rl_flappybird.dqn_agent import DQNAgent


def evaluate(
    model_path: str = "models/flappybird_dqn.pth",
    episodes: int = 5,
    max_steps: int = 5000,
):
    abs_model_path = os.path.join(project_root, model_path)
    if not os.path.exists(abs_model_path):
        print(f"模型文件不存在: {abs_model_path}")
        print("请先训练: python -m src.rl_flappybird.train")
        return

    env = FlappyBirdEnv(render_mode="human")

    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        device="cpu",
    )
    agent.load(abs_model_path)
    print(f"模型加载成功！epsilon={agent.epsilon:.4f}")
    print(f"即将演示 {episodes} 回合...\n")

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        score = 0
        done = False

        for _ in range(max_steps):
            action = agent.act(state, eval_mode=True)
            state, reward, done, truncated, info = env.step(action)
            total_reward += reward
            if done or truncated:
                score = info.get("score", 0)
                break

        print(f"Episode {episode}: Score={score}, Reward={total_reward:+.0f}")
        # 每回合间短暂暂停，让你看到分数
        import pygame
        pygame.time.wait(1500)

    env.close()
    print("\n演示结束！")


if __name__ == "__main__":
    evaluate()