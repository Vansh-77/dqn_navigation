import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(36, 128),
            nn.ReLU(),
            nn.Linear(128 , 128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,4)
        )
        
    def forward(self, x):
        x = self.model(x)
        return x
    