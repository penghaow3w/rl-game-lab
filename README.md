# RL Game Lab 🎮

三个经典强化学习游戏的完整实现合集，包含 DQN 和 PPO 算法。

## 项目列表

### 1. CartPole + DQN
- 经典倒立摆平衡任务
- 算法: Deep Q-Network (DQN)
- 运行: \python -m src.rl_cartpole.train
### 2. Flappy Bird + DQN + PPO
- Flappy Bird 游戏 AI
- 算法: DQN + PPO（双版本实现）
- DQN: \python -m src.rl_flappybird.train- PPO: \python -m src.rl_flappybird.train_ppo
### 3. Connect 4 + PPO 自我对弈
- 四子连珠人机对战
- 算法: PPO 自我对弈训练
- 训练: \python -m src.rl_connect4.train --games 3000- 人机对战（终端版）: \python -m src.rl_connect4.evaluate- 人机对战（Web 版）: \python -m src.rl_connect4.web.app\ → 浏览器打开 http://localhost:5000

## 环境要求

\\ash
pip install -r requirements.txt
\
## 项目结构

\rl-game-lab/
├── src/
│   ├── rl_cartpole/       # CartPole + DQN
│   ├── rl_flappybird/     # Flappy Bird + DQN + PPO
│   └── rl_connect4/       # Connect 4 + PPO 自我对弈 + Web 版
├── models/                # 预训练模型文件
├── debug_score.py         # Flappy Bird 调试脚本
├── requirements.txt
└── .gitignore
\
## 模型文件

目录中包含预训练好的模型权重，可直接运行评估脚本体验。
