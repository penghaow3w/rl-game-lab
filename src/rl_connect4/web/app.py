"""
Connect 4 Web 服务器
加载训练好的 PPO 模型，提供 REST API + 前端页面服务
"""

import os
import sys
import uuid

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from flask import Flask, request, jsonify, render_template
from src.rl_connect4.connect4_env import Connect4Env, ROWS, COLS
from src.rl_connect4.ppo_agent import PPOAgent

app = Flask(__name__)

# 全局：加载模型
_model_path = os.path.join(project_root, "models", "connect4_ppo.pth")
_agent = PPOAgent(state_dim=ROWS * COLS, action_dim=COLS, device="cpu")
if os.path.exists(_model_path):
    _agent.load(_model_path)
    print(f"✓ 模型已加载: {_model_path}")
else:
    print(f"⚠ 模型文件不存在: {_model_path}，AI 将使用随机决策")
    _agent = None

# 游戏会话（内存字典）
_games: dict[str, dict] = {}


def _get_ai_action(env: Connect4Env) -> int:
    """获取 AI 动作"""
    if _agent is None:
        import numpy as np
        valid = env.get_valid_actions()
        valid_indices = [i for i, v in enumerate(valid) if v]
        import random
        return random.choice(valid_indices)
    state = env._get_state()
    valid = env.get_valid_actions()
    return _agent.act(state, valid, eval_mode=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/new-game", methods=["POST"])
def new_game():
    data = request.get_json(silent=True) or {}
    player_first = data.get("player_first", True)

    game_id = str(uuid.uuid4())[:8]
    env = Connect4Env()
    state = env.reset()

    game_data = {
        "env": env,
        "player_first": player_first,
        "board_history": [],
    }

    # 如果 AI 先手，AI 走第一步
    ai_first_move = None
    if not player_first:
        action = _get_ai_action(env)
        state, reward, done, info = env.step(action)
        ai_first_move = action
        game_data["board_history"].append({"player": -1, "col": action})

    _games[game_id] = game_data

    return jsonify({
        "game_id": game_id,
        "board": env.board.tolist(),
        "current_player": env.current_player,
        "done": env.done,
        "winner": env.winner,
        "valid_actions": env.get_valid_actions().tolist(),
        "player_first": player_first,
        "ai_first_move": ai_first_move,
        "last_move": ai_first_move,
    })


@app.route("/api/move", methods=["POST"])
def move():
    data = request.get_json(silent=True) or {}
    game_id = data.get("game_id", "")
    column = data.get("column")

    if game_id not in _games:
        return jsonify({"error": "无效 game_id"}), 400

    game = _games[game_id]
    env = game["env"]

    if env.done:
        return jsonify({"error": "游戏已结束"}), 400

    if column is None or not (0 <= column < COLS):
        return jsonify({"error": "无效列号"}), 400

    valid = env.get_valid_actions()
    if not valid[column]:
        return jsonify({"error": "该列已满"}), 400

    # 玩家走棋
    state, reward, done, info = env.step(column)
    game["board_history"].append({"player": env.current_player * -1, "col": column})

    ai_move = None
    if not done:
        # AI 走棋
        action = _get_ai_action(env)
        state, reward, done, info = env.step(action)
        ai_move = action
        game["board_history"].append({"player": env.current_player * -1, "col": action})

    return jsonify({
        "board": env.board.tolist(),
        "current_player": env.current_player,
        "done": env.done,
        "winner": env.winner,
        "valid_actions": env.get_valid_actions().tolist(),
        "human_move": column,
        "ai_move": ai_move,
        "last_move": ai_move if ai_move is not None else column,
        "player_first": game["player_first"],
    })


if __name__ == "__main__":
    print("=" * 40)
    print("  Connect 4 Web 版")
    print(f"  模型: {os.path.basename(_model_path)}")
    print("  访问: http://localhost:5000")
    print("=" * 40)
    app.run(host="0.0.0.0", port=5000, debug=False)