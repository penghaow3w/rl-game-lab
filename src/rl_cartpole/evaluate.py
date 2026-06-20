"""
评估训练好的 DQN 模型：显示游戏画面，AI 用学到的策略玩 CartPole

运行方式：
  python -m src.rl_cartpole.evaluate
"""

import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import gymnasium as gym
from src.rl_cartpole.dqn_agent import DQNAgent


def evaluate(
    model_path: str = "models/cartpole_dqn.pth",
    episodes: int = 5,
    render: bool = True,
    max_steps: int = 500,
):
    """
    加载训练好的模型，让 AI 玩游戏并显示画面

    Args:
        model_path:  模型权重路径
        episodes:    演示回合数
        render:      是否显示画面
        max_steps:   每回合最大步数
    """
    # 检查模型是否存在
    abs_model_path = os.path.join(project_root, model_path)
    if not os.path.exists(abs_model_path):
        print(f"模型文件不存在: {abs_model_path}")
        print("请先运行训练: python -m src.rl_cartpole.train")
        return

    env = gym.make("CartPole-v1", render_mode="human" if render else None)

    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        device="cpu",
    )
    agent.load(abs_model_path)
    print(f"模型加载成功！epsilon={agent.epsilon:.4f}")
    print(f"即将演示 {episodes} 回合...\n")

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # eval_mode=True 表示纯贪心策略（不探索）
            action = agent.act(state, eval_mode=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        status = "✅ 通关!" if total_reward >= max_steps - 1 else ""
        print(f"Episode {episode}: {total_reward:.0f} 分 {status}")

    env.close()
    print("\n演示结束！")


if __name__ == "__main__":
    evaluate()