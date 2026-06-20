"""调试：测试 Flappy Bird 计分逻辑"""
import sys, os
sys.path.insert(0, 'f:/ml/ml-project01')
from src.rl_flappybird.flappy_env import FlappyBirdEnv, Pipe, BIRD_X, PIPE_WIDTH, SCREEN_HEIGHT

env = FlappyBirdEnv()
state, _ = env.reset()

# 清空管道，手动添加一个管道
env.pipes = []
env.bird_y = SCREEN_HEIGHT // 2
env.bird_velocity = 0

# 管道：pipe.x=62，离小鸟很近
p = Pipe(1000)
p.x = 62
p.gap_y = SCREEN_HEIGHT // 2 - 60  # 间隙中心对准小鸟
p.top_height = p.gap_y
p.bottom_y = p.gap_y + 180
p.passed = False
env.pipes = [p]

print("新计分条件: pipe.x < BIRD_X")
print("pipe.x=62, pipe velocity=-2/frame -> 预计在 step 2 触发计分")
print()

for i in range(30):
    # 每5帧拍一次翅膀，保持小鸟不落地
    action = 1 if i % 5 == 0 else 0
    state, reward, done, tr, info = env.step(action)
    status = ""
    if info["score"] > 0:
        status = f"  <<< 得分! Score={info['score']}"
    print(f"Step {i+1}: pipe.x={p.x:.0f}, cond={p.x < BIRD_X}, reward={reward:.2f}{status}")
    if done:
        print(f"  ** 小鸟撞死了 at step {i+1}")
        break

print(f"\n最终: Score={info['score']}, pipe.passed={p.passed}")