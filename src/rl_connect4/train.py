"""
Connect 4 + PPO 自我对弈训练脚本

核心思想：
  同一个 agent 同时扮演红蓝双方，通过旋转棋盘视角来统一训练。
  每局结束后，胜利方所有步数获得 +1 奖励，失败方获得 -1。

训练流程：
  1. Agent 与自己下完一局
  2. 收集整局轨迹
  3. PPO 更新
  4. 每 N 局与随机对手对战评估胜率
  5. 重复

运行方式：
  python -m src.rl_connect4.train
  python -m src.rl_connect4.train --games 5000
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import random

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl_connect4.connect4_env import Connect4Env, ROWS, COLS
from src.rl_connect4.ppo_agent import PPOAgent, PPOTrajectory


def random_opponent(valid_actions):
    """随机对手：从合法动作中随机选一个"""
    valid = np.where(valid_actions)[0]
    return np.random.choice(valid)


def evaluate_against_random(agent, n_games=50):
    """
    评估 agent 对随机对手的胜率

    每局 agent 先手和后手各半

    Returns:
        win_rate, draw_rate, lose_rate
    """
    wins, draws, losses = 0, 0, 0

    for game_idx in range(n_games):
        env = Connect4Env()
        state = env.reset()
        done = False
        # agent 先手 = 奇数局, agent 后手 = 偶数局
        agent_is_red = (game_idx % 2 == 0)

        while not done:
            valid = env.get_valid_actions()
            if agent_is_red == (env.current_player == 1):
                # Agent 走棋
                action = agent.act(state, valid, eval_mode=True)
            else:
                # 随机对手走棋
                action = random_opponent(valid)

            state, reward, done, info = env.step(action)

        winner = info["winner"]
        if winner == 0:
            draws += 1
        elif (winner == 1 and agent_is_red) or (winner == -1 and not agent_is_red):
            wins += 1
        else:
            losses += 1

    return wins / n_games, draws / n_games, losses / n_games


def self_play_game(agent, env):
    """
    一局自我对弈：agent 同时扮演红蓝双方

    Returns:
        trajectory: 整局轨迹
        winner: 1=红胜, -1=蓝胜, 0=平局
    """
    state = env.reset()
    trajectory = PPOTrajectory()
    done = False

    while not done:
        valid = env.get_valid_actions()

        # 如果只有 1 个合法动作，直接选（跳过网络推理）
        if valid.sum() == 1:
            action = np.where(valid)[0][0]
            log_prob = 0.0
            value = 0.0
        else:
            action, log_prob, value = agent.get_action_and_value(state, valid)

        next_state, reward, done, info = env.step(action)

        # 存储轨迹（reward 先设为 0，结束时再修正）
        trajectory.add(state, action, 0.0, value, log_prob, valid)

        state = next_state

    # 游戏结束，修正奖励
    winner = info["winner"]
    for i in range(len(trajectory)):
        # 确定该步是谁走的：奇数索引 = 红(+1)，偶数索引 = 蓝(-1)... 不对
        # env.cur... 实际上，trajectory 中记录的是按顺序的步数
        # 第一步是红方(+1)，第二步是蓝方(-1)，依此类推
        # 但 self-play 中，state 是从当前玩家视角编码的
        # 所以每步的奖励应该从当前玩家的视角来给

        # 如果 winner=1（红胜），红方的每一步都是 +1，蓝方的每一步都是 -1
        # 第 0,2,4,... 步是红方（先手），第 1,3,5,... 步是蓝方（后手）
        if winner == 0:
            trajectory.rewards[i] = 0.0
        elif (winner == 1 and i % 2 == 0) or (winner == -1 and i % 2 == 1):
            trajectory.rewards[i] = 1.0  # 当前视角赢了
        else:
            trajectory.rewards[i] = -1.0  # 当前视角输了

    return trajectory, winner


def train(
    n_games: int = 3000,
    eval_interval: int = 100,
    n_eval_games: int = 100,
    model_save_path: str = "models/connect4_ppo.pth",
    plot_save_path: str = "models/connect4_curve.png",
):
    """自我对弈训练"""

    env = Connect4Env()
    agent = PPOAgent(
        state_dim=ROWS * COLS,
        action_dim=COLS,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.05,      # 鼓励探索不同的落子策略
        value_coef=0.5,
        max_grad_norm=0.5,
        update_epochs=10,
        batch_size=256,
        device="cpu",
    )

    print("=" * 50)
    print("Connect 4 + PPO 自我对弈训练")
    print("=" * 50)
    print(f"训练局数: {n_games}")
    print(f"评估间隔: 每 {eval_interval} 局")
    print(f"网络: Actor-Critic, 隐层128x2")
    print(f"Entropy coef: {agent.entropy_coef}（鼓励探索）")
    print()

    win_rates = []
    best_win_rate = 0.0

    for game_idx in range(1, n_games + 1):
        trajectory, winner = self_play_game(agent, env)
        loss = agent.update(trajectory)

        # 打印进度
        if game_idx % 10 == 0 or game_idx == 1:
            symbol = {1: "🔴", -1: "🔵", 0: "⬜"}
            print(
                f"Game {game_idx:4d} | "
                f"Winner: {symbol.get(winner, '?')} | "
                f"Len: {len(trajectory):2d} | "
                f"Loss: {loss:.3f}"
            )

        # 评估 vs 随机
        if game_idx % eval_interval == 0:
            win_rate, draw_rate, lose_rate = evaluate_against_random(agent, n_eval_games)
            win_rates.append(win_rate)

            print(f"\n--- 评估 @ Game {game_idx} ---")
            print(f"  vs 随机对手 ({n_eval_games}局): "
                  f"胜 {win_rate:.0%}, 平 {draw_rate:.0%}, 负 {lose_rate:.0%}")

            if win_rate > best_win_rate:
                best_win_rate = win_rate
                os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                agent.save(model_save_path)
                print(f"  ✓ 新最佳模型已保存 (胜率 {win_rate:.0%})")

            # 如果胜率 > 90%，熵奖励可以降低（策略已经稳定）
            if win_rate > 0.85 and agent.entropy_coef > 0.01:
                agent.entropy_coef = max(0.01, agent.entropy_coef * 0.5)
                print(f"  ⚡ 降低熵奖励至 {agent.entropy_coef:.4f}（策略已稳定）")

            print()

    # 保存最终模型
    agent.save(model_save_path)
    _plot_curve(win_rates, eval_interval, plot_save_path)

    print("=" * 50)
    print(f"训练完成！")
    print(f"最高胜率 vs 随机: {best_win_rate:.0%}")
    print(f"模型: {os.path.abspath(model_save_path)}")
    print(f"曲线: {os.path.abspath(plot_save_path)}")
    print("=" * 50)

    return agent


def _plot_curve(win_rates, eval_interval, save_path):
    """绘制胜率曲线"""
    plt.figure(figsize=(8, 4))
    x = [i * eval_interval for i in range(1, len(win_rates) + 1)]
    plt.plot(x, win_rates, "b-", linewidth=2, label="Win Rate vs Random")
    plt.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Random (50%)")
    plt.axhline(y=0.9, color="green", linestyle="--", alpha=0.3, label="90%")
    plt.xlabel("Self-Play Games")
    plt.ylabel("Win Rate")
    plt.title("Connect 4 PPO Self-Play Training")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Connect 4 + PPO 自我对弈训练")
    parser.add_argument("--games", type=int, default=3000, help="自我对弈局数")
    args = parser.parse_args()
    train(n_games=args.games)