"""
Flappy Bird + DQN 训练脚本

运行方式：
  python -m src.rl_flappybird.train                    # 默认 500 回合
  python -m src.rl_flappybird.train --episodes 1000    # 自定义回合数
  python -m src.rl_flappybird.train --render           # 显示游戏画面（会变慢）
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl_flappybird.flappy_env import FlappyBirdEnv
from src.rl_flappybird.dqn_agent import DQNAgent


def train(
    episodes: int = 500,
    max_steps: int = 2000,
    render: bool = False,
    model_save_path: str = "models/flappybird_dqn.pth",
    plot_save_path: str = "models/flappybird_curve.png",
):
    """训练 DQN 玩 Flappy Bird"""

    # 1. 创建环境
    render_mode = "human" if render else None
    env = FlappyBirdEnv(render_mode=render_mode)

    print(f"状态维度: {env.state_dim}, 动作维度: {env.action_dim}")
    print(f"训练 {episodes} 回合，每回合最多 {max_steps} 步")

    # 2. 智能体
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
        buffer_capacity=100000,
        batch_size=64,
        target_update=200,
        device="cpu",
    )

    # 3. 训练循环
    episode_rewards = []
    episode_scores = []
    episode_losses = []
    best_score = 0

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        total_loss = 0
        loss_count = 0
        final_score = 0

        for step in range(max_steps):
            action = agent.act(state)
            next_state, reward, done, truncated, info = env.step(action)
            done = done or truncated

            agent.memory.push(state, action, reward, next_state, done)

            loss_val = agent.update()
            if loss_val is not None:
                total_loss += loss_val
                loss_count += 1

            state = next_state
            total_reward += reward

            if done:
                final_score = info.get("score", 0)
                break

        # 记录
        episode_rewards.append(total_reward)
        episode_scores.append(final_score)
        avg_loss = total_loss / max(loss_count, 1)
        episode_losses.append(avg_loss)

        if final_score > best_score:
            best_score = final_score
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            agent.save(model_save_path)

        # 每50回合定期保存（防止中途中断丢失进度）
        if episode % 50 == 0:
            agent.save(model_save_path.replace(".pth", f"_ep{episode}.pth"))

        # 打印进度
        if episode % 10 == 0 or episode == 1:
            print(
                f"Episode {episode:4d} | "
                f"Score: {final_score:3d} | "
                f"Reward: {total_reward:+3.0f} | "
                f"ϵ: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f} | "
                f"Buffer: {len(agent.memory)} | "
                f"Best: {best_score}"
            )

    # 4. 保存最终模型和曲线
    agent.save(model_save_path)
    _plot_curves(episode_scores, episode_losses, plot_save_path)

    env.close()
    print(f"\n训练完成！")
    print(f"最高分: {best_score}")
    print(f"模型: {os.path.abspath(model_save_path)}")
    print(f"曲线: {os.path.abspath(plot_save_path)}")

    return agent


def _plot_curves(scores, losses, save_path):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 得分
    ax1.plot(scores, alpha=0.4, color="blue", label="Per Episode")
    if len(scores) > 20:
        window = 20
        smoothed = np.convolve(scores, np.ones(window) / window, mode="valid")
        ax1.plot(
            range(window - 1, len(scores)),
            smoothed,
            color="red",
            linewidth=2,
            label=f"{window}-episode Avg",
        )
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Score")
    ax1.set_title("Flappy Bird Training Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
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
    parser = argparse.ArgumentParser(description="Flappy Bird + DQN 训练")
    parser.add_argument("--episodes", type=int, default=500, help="训练回合数")
    parser.add_argument("--render", action="store_true", help="显示游戏画面")
    args = parser.parse_args()
    train(episodes=args.episodes, render=args.render)