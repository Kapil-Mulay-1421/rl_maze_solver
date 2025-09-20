# rl/eval_rl_agent.py
from stable_baselines3 import PPO
from maze_env import MazeEnv

env = MazeEnv()
model = PPO.load("trained_models/ppo_maze")

obs = env.reset()
done = False
total_reward = 0

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    total_reward += reward

print("Total reward:", total_reward)
