# rl/maze_env.py
import gymnasium as gym
from gymnasium import spaces
from matplotlib.pylab import seed
import numpy as np
from ros_simulator import RosSimulator

class MazeEnv(gym.Env):
    def __init__(self):
        super(MazeEnv, self).__init__()
        self.sim = RosSimulator()

        # Example discrete action space: forward, left, right
        self.action_space = spaces.Discrete(3)

        # Observation: x, y, theta (or lidar if available)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0,  1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
)

    def reset(self, *, seed=None, options=None):
        self.sim.reset_simulation()
        obs = self.sim.get_state()
        info = {}  # Optionally add more info
        return obs, info
    
    def step(self, action):
        self.sim.perform_action(action)
        obs = self.sim.get_state()
        obs_dict = {'x': obs[0], 'y': obs[1], 'theta': obs[2],
                    'left_sensor': obs[4], 'front_sensor': obs[3], 'right_sensor': obs[5]}
        reward = self.sim.get_reward()
        terminated = self.sim.check_done()
        truncated = False  # Set to True if you want to support time limits or other truncation
        info = {}
        print(f"Actions: {action}")
        for key, value in obs_dict.items():
            print(f"{key}: {value}")
        print(f"Reward: {reward}")
        print(f"Terminated: {terminated}")
        print(f"Truncated: {truncated}")        
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        pass  # Optional: visualize in Rviz or Gazebo

    def close(self):
        self.sim.shutdown()
