# rl/train_rl_agent.py
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from maze_env import MazeEnv
import rclpy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.callbacks import BaseCallback

# Create environment

print("🚀 Initializing rclpy...")
rclpy.init()
print("✅ ROS2 initialized.")
env = DummyVecEnv([lambda: Monitor(TimeLimit(MazeEnv(), max_episode_steps=100))])
print("🚀 Maze environment created.")  

from stable_baselines3.common.callbacks import BaseCallback
import os

class VerboseCheckpointCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, name_prefix: str, verbose=1, total_steps=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.total_steps = total_steps
        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            checkpoint_file = os.path.join(
                self.save_path, f"{self.name_prefix}_{self.total_steps+self.n_calls}_steps"
            )
            self.model.save(checkpoint_file)
            # write total steps to file
            with open("total_steps.txt", "w") as f:
                f.write(str(self.total_steps+self.n_calls))
            if self.verbose:
                print(f"💾 Checkpoint saved: {checkpoint_file}")
        return True

# get total steps from file
with open("total_steps.txt", "r") as f:
    total_steps = int(f.read().strip())
print(f"Total steps from file: {total_steps}")

# Set up checkpoint callback
checkpoint_callback = VerboseCheckpointCallback(
    save_freq=128,                      # Save every 128 steps
    save_path="./trained_models/",       # Directory to save to
    name_prefix="ppo_maze_checkpoint",    # File prefix
    total_steps=total_steps
)

# Create PPO model
#
model = PPO.load(f"./trained_models/ppo_maze_checkpoint_{total_steps}_steps", env=env)
# model = PPO("MlpPolicy", env, verbose=1)

print(env)
print(env.envs[0])

# Load weights from the old model
# Train with checkpointing
model.learn(
    total_timesteps=50000,
    callback=checkpoint_callback
)


# Final save
model.save("trained_models/ppo_maze_final")
print("✅ Training complete. Final model saved.")
