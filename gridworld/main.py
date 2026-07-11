import pygame
from constants import *
from environment import gridWorld
import random
import numpy as np
from plot import TrainingLogger
from dqn import DQN
import torch
import torch.nn as nn
from utils import *
from replay import ReplayBuffer

TRAIN = False

pygame.init()

screen = pygame.display.set_mode((WIDTH,HEIGHT))
pygame.display.set_caption("GridWorld")

env = gridWorld()
# state = env.agent
state = env.reset()
grid = env.grid
logger = TrainingLogger()
buffer = ReplayBuffer(100000)

# Q = np.zeros((ROWS,COLS,4))
epsilon = 0
if TRAIN:
    epsilon = 1
# alpha = 0.1
gamma = 0.99

dqn = DQN()
try:
    dqn.load_state_dict(torch.load("gridworld_dqn.pt"))
    if TRAIN:
        dqn.train()
    else:
        dqn.eval()
except:
    print("no pt file found")
target_dqn = DQN()
target_dqn.load_state_dict(dqn.state_dict())
target_dqn.eval()
optimizer = None
if TRAIN:
    optimizer = torch.optim.Adam(dqn.parameters(), lr=0.0005)
train_step = 0
clock = pygame.time.Clock()
running = True
done = False
reward = None
total_reward = 0
actions = ["UP","DOWN","RIGHT","LEFT"]
step = 0
episode = 1
MAX_STEP = 50
action_delay = 0
success = 0 
last_action = pygame.time.get_ticks()
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
#------------------------------TELE-OP---------------------------------------

        # if event.type == pygame.KEYDOWN:
        #     if event.key == pygame.K_UP:
        #         action = "UP"
        #     elif event.key == pygame.K_DOWN:
        #         action = "DOWN"
        #     elif event.key == pygame.K_RIGHT:
        #         action = "RIGHT"
        #     elif event.key == pygame.K_LEFT:
        #         action = "LEFT"

        #     if action is not None:
        #         state, reward, done = env.step(action)
        #         step+=1
        #         print(f"\nreward: {reward}\n",f"Episode: {episode}\n",f"Step: {step}\n",f"state: {state}")
        #         grid = env.grid
                
        #     if done == True and reward==100:
        #         print("goal reached")
        #         episode +=1
        #         step = 0
        #         grid = env.reset()
        #     elif done == True and reward==-100:
        #         print("Obstacle")
        #         episode +=1
        #         step = 0
        #         grid = env.reset()
        
#-------------------------------- Q-LEARNING ---------------------------------
    
    # current_time = pygame.time.get_ticks()
    # if current_time-last_action > action_delay:
    #     if random.random() < epsilon:
    #         action = random.randint(0,3)
    #     else:
    #         action = np.argmax(Q[state[0],state[1]])
    #     if action is not None:
    #             next_state, reward, done = env.step(actions[action])
    #             Q[state[0],state[1],action] += alpha*(
    #                 reward + gamma * np.max(Q[next_state[0],next_state[1]]) - Q[state[0],state[1],action]
    #             )
    #             state = next_state
    #             total_reward += reward
    #             step+=1
    #             print(f"\nreward: {reward}\n",f"Episode: {episode}\n",f"Step: {step}\n",f"state: {state}")
    #             grid = env.grid
                
                
    #     if done == True and reward==100:
    #             logger.log(episode, step, total_reward)
    #             total_reward = 0
    #             print("goal reached")
    #             episode +=1
    #             epsilon *= 0.995
    #             epsilon = max(0.05, epsilon)
    #             step = 0
    #             grid = env.reset()
    #     elif done == True and reward==-100:
    #             # logger.log(episode, step, total_reward)
    #             total_reward = 0
    #             print("Obstacle")
    #             episode +=1
    #             epsilon *= 0.995
    #             epsilon = max(0.05, epsilon)
    #             step = 0
    #             grid = env.reset()
    #     last_action = current_time
    
#---------------------------------DQN NAVIGATION-----------------------------

    current_time = pygame.time.get_ticks()
    if current_time-last_action > action_delay:
        if random.random() < epsilon:
            action = random.randint(0,3)    
        else:
            with torch.no_grad():
                output = dqn(state)
                _ , action = torch.max(output.squeeze(0),0)
                action = int(action.item())
            
        if action is not None:
            next_state, reward, done = env.step(actions[action])
            if step+1 > MAX_STEP: 
                reward -= 30
                done = True
            if TRAIN:
                buffer.push(state,action,reward,next_state,done)
            total_reward += reward
            step+=1
            train_step+=1
            # epsilon *= 0.995
            # epsilon = max(0, epsilon)
            state = next_state
            # print(f"\nreward: {reward}\n",f"Episode: {episode}\n",f"Step: {step}\n",f"state: {state}")
            grid = env.grid
            
        if step>MAX_STEP:
                logger.log(episode, step, total_reward)
                total_reward = 0
                print("timeout")
                episode +=1
                if TRAIN:
                    epsilon *= 0.996
                    epsilon = max(0.05, epsilon)
                step = 0
                state = env.reset() 
                grid = env.grid
                              
            
        elif done == True and reward==50:
                success +=1
                logger.log(episode, step, total_reward)
                total_reward = 0
                print("goal reached")
                episode +=1
                if TRAIN:
                    epsilon *= 0.996
                    epsilon = max(0.05, epsilon)
                step = 0
                state = env.reset() 
                grid = env.grid
                
        # elif done == True and reward==-5:
        #         logger.log(episode, step, total_reward)
        #         total_reward = 0
        #         print("Obstacle")
                
        #         episode +=1
        #         epsilon *= 0.996
        #         epsilon = max(0.0, epsilon)
        #         step = 0
        #         state = env.reset() 
        #         grid = env.grid
                
                
        if TRAIN and train_step >= 1000:
            target_dqn.load_state_dict(dqn.state_dict())
            train_step = 0
        if TRAIN and len(buffer) > 1000:
            batch = buffer.sample(64)
            states,Actions,rewards,next_states,dones = zip(*batch)

            states = torch.stack(states).squeeze(1)
            Actions = torch.tensor(Actions)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            next_states = torch.stack(next_states).squeeze(1)
            dones = torch.tensor(dones, dtype=torch.float32)
            
            q_values = dqn(states)
            
            current_q = q_values.gather(1, Actions.unsqueeze(1)).squeeze(1)     
            
            with torch.no_grad():
                best_action = dqn(next_states).argmax(1)
                next_q = target_dqn(next_states).gather(1,best_action.unsqueeze(1)).squeeze(1)   
                # max_next_q = next_q.max(dim=1)[0] 
                target_q = rewards + gamma * next_q * (1-dones)
            
            loss = nn.SmoothL1Loss()(current_q , target_q)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dqn.parameters(), 1.0)
            optimizer.step()
            
            if train_step%100 == 1:
              print("\n","loss: ",loss.item())
              print("success :",success)
              print("total episodes: ",episode)
              print("success rate: ",success/episode)            
                  
        if not TRAIN and episode > 1000:
           running = False    
    
        last_action = current_time
              
             
    screen.fill((30,30,30))
    for row in range(ROWS):
        for col in range(COLS):
            if grid[row][col] == "X":
                color = (255 ,20 , 20)
            elif grid[row][col] == ".":
                color = (20 ,20 , 20)
            elif grid[row][col] == "A":
                color = (255 ,255 , 255)
            elif grid[row][col] == "G":
                color = (20, 20, 255)
            else:
                color = (255,255,255)
            pygame.draw.rect(screen , color, (col*CELL_SIZE,row*CELL_SIZE,CELL_SIZE,CELL_SIZE))
            pygame.draw.rect(screen , (0,0,0), (col*CELL_SIZE,row*CELL_SIZE,CELL_SIZE,CELL_SIZE),2)
        
    pygame.display.flip()
    
    clock.tick(60)

pygame.quit()
if TRAIN:
    torch.save(dqn.state_dict(), "gridworld_dqn.pt")
print(f"Success Rate: {100*success/episode:.2f}%")
logger.plot()
    
    