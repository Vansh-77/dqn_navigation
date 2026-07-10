from constants import *
import random
from utils import *


class gridWorld():
    def __init__(self):
        self.agent = [0,0]
        self.goal = [ROWS-1 , COLS-1]
        self.actions = ["UP","DOWN","RIGHT","LEFT"]
        self.grid = self.generate_grid()
        # self.grid = [row[:] for row in GRID]
        
    def step(self , action):
        try:
            reward = -100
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
                    reward = 100
                    done = True
                elif self.grid[self.agent[0]][self.agent[1]] == ".":
                    reward = -1
                    done = False
                elif self.grid[self.agent[0]][self.agent[1]] == "X":
                    reward = -5
                    done = True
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
        
        grid = [["." for _ in range(COLS)] for _ in range(ROWS)]

        grid[0][0] = "A"
        grid[ROWS-1][COLS-1] = "G"

        # Place obstacles
        num_obstacles = 6

        while num_obstacles:
            r = random.randint(0, ROWS-1)
            c = random.randint(0, COLS-1)

            if grid[r][c] == ".":
                grid[r][c] = "X"
                num_obstacles -= 1

        return grid