"""
Connect 4（四子连珠）游戏环境

棋盘：6 行 × 7 列
玩家：红(+1) 先手 vs 蓝(-1) 后手
目标：横、竖、斜 四个连成一线

状态表示（从当前玩家视角）：
  42 维向量 (6×7 展平)：我方棋子=+1, 对方=-1, 空白=0

动作空间：
  7 个离散动作（选择列 0-6），不合法列（已满）会被掩码禁止

奖励：
  +1  胜利
  -1  失败
   0  平局或尚未结束
"""

import numpy as np


ROWS = 6
COLS = 7


class Connect4Env:
    """Connect 4 游戏环境"""

    def __init__(self):
        self.reset()

    def reset(self):
        """重置棋盘，返回初始状态"""
        # +1 = 玩家1（红）, -1 = 玩家2（蓝）, 0 = 空
        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self.current_player = 1
        self.done = False
        self.winner = None
        self.move_count = 0
        return self._get_state()

    def step(self, action):
        """
        执行一步落子

        Args:
            action: 列号 (0-6)

        Returns:
            state, reward, done, info
        """
        assert 0 <= action < COLS, f"列号 {action} 超出范围"
        assert not self.done, "游戏已结束"
        assert self.board[0, action] == 0, f"第 {action} 列已满"

        # 找到该列最低的空行
        for row in range(ROWS - 1, -1, -1):
            if self.board[row, action] == 0:
                self.board[row, action] = self.current_player
                break

        self.move_count += 1

        # 检查胜利
        if self._check_win(row, action, self.current_player):
            self.done = True
            self.winner = self.current_player
            return self._get_state(), 1.0, True, {"winner": self.current_player}

        # 检查平局
        if self.move_count >= ROWS * COLS:
            self.done = True
            self.winner = 0
            return self._get_state(), 0.0, True, {"winner": 0}

        # 换对手
        self.current_player *= -1
        return self._get_state(), 0.0, False, {"winner": None}

    def get_valid_actions(self):
        """返回合法动作的布尔掩码 (shape=7,)"""
        return self.board[0] == 0  # 第一行还有空位 = 该列可落子

    def _get_state(self):
        """
        返回从当前玩家视角编码的棋盘状态 (42 维向量)

        当前玩家棋子 → +1，对方棋子 → -1，空白 → 0
        """
        return (self.board * self.current_player).flatten().astype(np.float32)

    def _check_win(self, row, col, player):
        """检查 (row, col) 落子后是否连成 4 个"""
        directions = [
            (0, 1),   # 水平 →
            (1, 0),   # 垂直 ↓
            (1, 1),   # 对角线 ↘
            (1, -1),  # 对角线 ↙
        ]

        for dr, dc in directions:
            count = 1  # 当前棋子

            # 正方向
            r, c = row + dr, col + dc
            while 0 <= r < ROWS and 0 <= c < COLS and self.board[r, c] == player:
                count += 1
                r += dr
                c += dc

            # 反方向
            r, c = row - dr, col - dc
            while 0 <= r < ROWS and 0 <= c < COLS and self.board[r, c] == player:
                count += 1
                r -= dr
                c -= dc

            if count >= 4:
                return True

        return False

    def render(self):
        """打印棋盘到控制台（ANSI 彩色）"""
        RED = "\033[91m"
        BLUE = "\033[94m"
        RESET = "\033[0m"
        print()
        for r in range(ROWS):
            line = ""
            for c in range(COLS):
                val = self.board[r, c]
                if val == 1:
                    line += f"{RED}●{RESET}"
                elif val == -1:
                    line += f"{BLUE}●{RESET}"
                else:
                    line += "."
            print(line)
        print(" 0 1 2 3 4 5 6 ")
        print()

    def clone(self):
        """深拷贝当前环境（用于模拟/搜索）"""
        env = Connect4Env()
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.done = self.done
        env.winner = self.winner
        env.move_count = self.move_count
        return env