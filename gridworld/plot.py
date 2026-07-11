import csv
import matplotlib.pyplot as plt


class TrainingLogger:
    def __init__(self, filename="training_log.csv"):
        self.filename = filename

        with open(self.filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Steps", "Total Reward"])

    def log(self, episode, steps, total_reward):
        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([episode, steps, total_reward])

    def plot(self):
        episodes = []
        steps = []
        rewards = []
        

        with open(self.filename, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                episodes.append(int(row["Episode"]))
                steps.append(int(row["Steps"]))
                rewards.append(float(row["Total Reward"]))
                
        print("average reward: ",sum(rewards)/len(rewards))
        print("average step: ",sum(steps)/len(steps))

        plt.figure(figsize=(10, 5))
        plt.plot(episodes, steps)
        plt.xlabel("Episode")
        plt.ylabel("Steps")
        plt.title("Episode vs Steps")
        plt.grid(True)

        plt.figure(figsize=(10, 5))
        plt.plot(episodes, rewards)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Episode vs Total Reward")
        plt.grid(True)

        plt.show()