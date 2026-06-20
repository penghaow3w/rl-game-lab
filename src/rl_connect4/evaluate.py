"""
Connect 4 人机对战评估脚本

人类玩家（红方 🔴 +1） vs AI（蓝方 🔵 -1）

运行方式：
  python -m src.rl_connect4.evaluate
  python -m src.rl_connect4.evaluate --model models/connect4_ppo.pth
"""

import os
import sys
import argparse
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl_connect4.connect4_env import Connect4Env, ROWS, COLS
from src.rl_connect4.ppo_agent import PPOAgent


def clear_screen():
    """清屏"""
    os.system("cls" if os.name == "nt" else "clear")


def print_board(env):
    """打印棋盘（ANSI 彩色，单字符格子）"""
    RED = "\033[91m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    print()
    print("  0   1   2   3   4   5   6  ")
    print("┌───┬───┬───┬───┬───┬───┬───┐")
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            val = env.board[r, c]
            if val == 1:
                cells.append(f"{RED}●{RESET}")
            elif val == -1:
                cells.append(f"{BLUE}●{RESET}")
            else:
                cells.append(" ")
        print("│ " + " │ ".join(cells) + " │")
        if r < ROWS - 1:
            print("├───┼───┼───┼───┼───┼───┼───┤")
        else:
            print("└───┴───┴───┴───┴───┴───┴───┘")
    print()


def evaluate():
    parser = argparse.ArgumentParser(description="Connect 4 人机对战")
    parser.add_argument("--model", type=str, default="models/connect4_ppo.pth", help="模型路径")
    parser.add_argument("--ai-first", action="store_true", help="AI 先手（默认玩家先手）")
    args = parser.parse_args()

    model_path = os.path.join(project_root, args.model)
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        print("请先运行训练脚本: python -m src.rl_connect4.train")
        return

    agent = PPOAgent(state_dim=ROWS * COLS, action_dim=COLS, device="cpu")
    agent.load(model_path)
    print(f"✓ 模型已加载: {model_path}")

    env = Connect4Env()
    state = env.reset()
    done = False
    human_player = 1 if not args.ai_first else -1
    ai_player = -human_player

    # human_player = 1 (红, 先手), ai_player = -1 (蓝, 后手)
    clear_screen()
    print("=" * 40)
    print("       Connect 4  人机对战")
    print("=" * 40)
    RED = "\033[91m"
    BLUE = "\033[94m"
    RESET = "\033[0m"

    print(f"  你: {RED}● 红方（先手）{RESET}" if human_player == 1 else f"  你: {BLUE}● 蓝方（后手）{RESET}")
    print(f"  AI: {BLUE}● 蓝方{RESET}" if human_player == 1 else f"  AI: {RED}● 红方{RESET}")
    print("  输入列号 (0-6) 落子，输入 q 退出")
    print("=" * 40)

    while not done:
        print_board(env)
        print(f"当前回合: {'你' if env.current_player == human_player else 'AI'}")

        valid = env.get_valid_actions()

        if env.current_player == human_player:
            # 人类玩家走棋
            try:
                user_input = input("选择列 [0-6]: ").strip()
                if user_input.lower() in ("q", "quit", "exit"):
                    print("游戏结束")
                    return
                action = int(user_input)
                if action < 0 or action > 6 or not valid[action]:
                    print("❌ 该列已满或无效，请重新选择")
                    continue
            except (ValueError, IndexError):
                print("❌ 请输入 0-6 的数字")
                continue
        else:
            # AI 走棋
            action = agent.act(state, valid, eval_mode=True)
            print(f"AI 选择了列 {action}")
            import time
            time.sleep(0.5)

        state, reward, done, info = env.step(action)

        if done:
            clear_screen()
            print_board(env)
            winner = info["winner"]
            if winner == 0:
                print("🤝 平局！")
            elif winner == human_player:
                print("🎉 你赢了！")
            else:
                print("🤖 AI 赢了！")
            print()

    # 询问是否再来一局
    replay = input("再来一局？(y/n): ").strip().lower()
    if replay == "y":
        evaluate()


if __name__ == "__main__":
    evaluate()