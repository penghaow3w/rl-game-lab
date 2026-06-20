"""
CartPole + DQN 训练脚本

运行流程：
  1. 创建 Gymnasium 环境 (CartPole-v1)
  2. 初始化 DQN 智能体
  3. 循环游戏回合 (episode)：
     a. 智能体选择动作 (ε-greedy)
     b. 环境执行动作，返回新状态和奖励
     c. 存入经验回放
     d. 从经验回放采样训练 DQN
  4. 每回合记录得分，绘制训练曲线

运行方式：
  python -m src.rl_cartpole.train                    # 默认 300 回合
  python -m src.rl_cartpole.train --episodes 500     # 自定义回合数
  python -m src.rl_cartpole.train --render           # 显示游戏画面
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# 确保项目根目录在 Python 路径中（如果直接运行文件的话）
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import gymnasium as gym
from src.rl_cartpole.dqn_agent import DQNAgent


def train(
    episodes: int = 300,
    max_steps: int = 500,
    render: bool = False,
    model_save_path: str = "models/cartpole_dqn.pth",
    plot_save_path: str = "models/training_curve.png",
):
    """
    训练 DQN 智能体玩 CartPole

    Args:
        episodes:   训练回合数
        max_steps:  每回合最大步数（CartPole 默认 500 即为通关）
        render:     是否显示游戏画面（训练时建议 False，速度快很多）
        model_save_path:  模型保存路径
        plot_save_path:   训练曲线保存路径
    """

    # ========== 1. 创建环境 ==========
    render_mode = "human" if render else None
    env = gym.make("CartPole-v1", render_mode=render_mode)
    state_dim = env.observation_space.shape[0]   # = 4
    action_dim = env.action_space.n               # = 2

    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"训练 {episodes} 回合，每回合最多 {max_steps} 步")

    # ========== 2. 初始化智能体 ==========
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        buffer_capacity=50000,
        batch_size=64,
        target_update=100,
        device="cpu",  # CartPole 很小，CPU 足够快
    )

    # ========== 3. 训练循环 ==========
    episode_rewards = []     # 每回合得分
    episode_losses = []      # 每回合平均 loss
    best_reward = 0.0

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        total_loss = 0
        loss_count = 0

        for step in range(max_steps):
            # a. 智能体选动作
            action = agent.act(state)

            # b. 环境执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 调整奖励：如果游戏结束（杆掉了），给一个小惩罚
            # 默认 reward 每步都是 1，我们要让 AI 更不想"死"
            adjusted_reward = reward
            if terminated:
                adjusted_reward = -10.0  # 掉杆惩罚

            # c. 存经验
            agent.memory.push(state, action, adjusted_reward, next_state, done)

            # d. 训练 DQN（从经验回放采样）
            loss_val = agent.update()
            if loss_val is not None:
                total_loss += loss_val
                loss_count += 1

            state = next_state
            total_reward += reward

            if done:
                break

        # ========== 记录 ==========
        episode_rewards.append(total_reward)
        avg_loss = total_loss / max(loss_count, 1)
        episode_losses.append(avg_loss)

        # 保存最优模型
        if total_reward > best_reward:
            best_reward = total_reward
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            agent.save(model_save_path)

        # ========== 打印进度 ==========
        if episode % 10 == 0 or episode == 1 or total_reward >= max_steps - 1:
            status = "✅ 通关!" if total_reward >= max_steps - 1 else ""
            print(
                f"Episode {episode:3d} | "
                f"Reward: {total_reward:3.0f} | "
                f"ϵ: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f} | "
                f"Buffer: {len(agent.memory)} | "
                f"Best: {best_reward:.0f} "
                f"{status}"
            )

    # ========== 4. 保存最终模型 ==========
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    agent.save(model_save_path)

    # ========== 5. 绘制训练曲线 ==========
    _plot_training_curve(episode_rewards, episode_losses, plot_save_path)

    env.close()
    print(f"\n训练完成！模型已保存至: {os.path.abspath(model_save_path)}")
    print(f"训练曲线已保存至: {os.path.abspath(plot_save_path)}")
    print(f"最高得分: {best_reward}")

    return agent


def _plot_training_curve(rewards, losses, save_path):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 得分曲线
    ax1.plot(rewards, alpha=0.4, color="blue", label="Per Episode")
    # 滑动平均
    if len(rewards) > 20:
        window = 20
        smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax1.plot(
            range(window - 1, len(rewards)),
            smoothed,
            color="red",
            linewidth=2,
            label=f"{window}-episode Avg",
        )
    ax1.axhline(y=500, color="green", linestyle="--", alpha=0.5, label="Pass (500)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Training Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss 曲线
    ax2.plot(losses, alpha=0.4, color="orange", label="Per Episode")
    if len(losses) > 20:
        window = 20
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax2.plot(
            range(window - 1, len(losses)),
            smoothed,
            color="red",
            linewidth=2,
            label=f"{window}-episode Avg",
        )
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CartPole + DQN 训练脚本")
    parser.add_argument(
        "--episodes", type=int, default=300, help="训练回合数 (默认: 300)"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="显示游戏画面（会大幅降低训练速度）",
    )
    args = parser.parse_args()
    train(episodes=args.episodes, render=args.render)