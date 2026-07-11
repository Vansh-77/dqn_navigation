from constants import *
import random
from utils import *
from collections import deque



class gridWorld():
    def __init__(self):
        self.agent = [0,0]
        self.goal = [ROWS-1 , COLS-1]
        self.actions = ["UP","DOWN","RIGHT","LEFT"]
        self.grid = self.generate_grid()
        # self.grid = [row[:] for row in GRID]
        
    def step(self , action):
        try:
            reward = -0.5
            done = False
            current = self.agent.copy()
            if action == self.actions[0] and self.agent[0]!=0 :
                self.agent[0] -= 1
            elif action == self.actions[1] and self.agent[0]!=ROWS-1:
                self.agent[0] += 1
            elif action == self.actions[2] and self.agent[1]!=COLS-1:
                self.agent[1] += 1
            elif action == self.actions[3] and self.agent[1]!=0:
                self.agent[1] -= 1
            if current != self.agent:
                if self.grid[self.agent[0]][self.agent[1]] == "G":
                    reward = 50
                    done = True
                elif self.grid[self.agent[0]][self.agent[1]] == ".":
                    old_dist = abs(current[0] - self.goal[0]) + abs(current[1] - self.goal[1])
                    new_dist = abs(self.agent[0] - self.goal[0]) + abs(self.agent[1] - self.goal[1])
                    reward = -0.1
                    if new_dist < old_dist:
                        reward += 0.4
                    elif new_dist > old_dist:
                        reward -= 0.4
                    done = False
                elif self.grid[self.agent[0]][self.agent[1]] == "X":
                    self.agent=current                   
                    reward = -1
                    done = False
                self.grid[current[0]][current[1]] = "."
                self.grid[self.agent[0]][self.agent[1]] = "A"  
        except Exception as e:
            print(e)
        return enc_flatten(self.grid) , reward , done
    
    def reset(self):
        self.grid = self.generate_grid()
        # self.grid = [row[:] for row in GRID]
        self.agent = [0,0]
        return enc_flatten(self.grid)
    
    def generate_grid(self):
        
        while True:
            grid = [["." for _ in range(COLS)] for _ in range(ROWS)]

            grid[0][0] = "A"
            grid[ROWS-1][COLS-1] = "G"

            # Place obstacles
            num_obstacles = 6
            while num_obstacles:
                r = random.randint(0, ROWS - 1)
                c = random.randint(0, COLS - 1)

                if grid[r][c] == ".":
                    grid[r][c] = "X"
                    num_obstacles -= 1

            # Check if a path exists
            if self.bfs(grid):
                return grid

    def bfs(self, grid):

        start = (0, 0)
        goal = (ROWS - 1, COLS - 1)

        q = deque([start])
        visited = {start}

        directions = [
            (-1, 0),  # Up
            (1, 0),   # Down
            (0, -1),  # Left
            (0, 1)    # Right
        ]

        while q:
            r, c = q.popleft()

            if (r, c) == goal:
                return True

            for dr, dc in directions:
                nr = r + dr
                nc = c + dc

                if (
                    0 <= nr < ROWS
                    and 0 <= nc < COLS
                    and (nr, nc) not in visited
                    and grid[nr][nc] != "X"
                ):
                    visited.add((nr, nc))
                    q.append((nr, nc))

        return False