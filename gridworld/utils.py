import torch
from constants import *

def enc_flatten(g):
    grid = [row[:] for row in g]
    for row in range(ROWS):
        for col in range(COLS):
            if grid[row][col]=="A":
                grid[row][col]=1
            elif grid[row][col]==".":
                grid[row][col]=0
            elif grid[row][col]=="X":
                grid[row][col]=-1
            elif grid[row][col]=="G":
                grid[row][col]=2
    return torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)