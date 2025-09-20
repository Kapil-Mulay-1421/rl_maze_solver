import subprocess
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import time
import math
from sensor_msgs.msg import LaserScan
import numpy as np
from geometry_msgs.msg import Pose, Point, Quaternion
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu   
from simple_pid import PID   


class RosSimulator(Node):
    """
    Handles communication with Gazebo via ROS 2 for robot actions and feedback.
    """

    def __init__(self):
        super().__init__('maze_solver_simulator')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        # Initialize feedback with starting pose
        initial_pose = Pose()
        initial_pose.position = Point(x=-1.5, y=-2.32, z=0.08)
        initial_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        self.feedback = Odometry()
        self.feedback.pose.pose = initial_pose
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.timer_period = 0.005  # seconds
        self.tof_front_distance = float('inf')
        self.tof_left_distance = float('inf')
        self.tof_right_distance = float('inf')
        self.imu_orientation = None
        self.direction=2
        self.tof_front_sub = self.create_subscription(
            LaserScan,
            '/tof_front',
            self.tof_front_callback,
            10
        )
        self.tof_left_sub = self.create_subscription(
            LaserScan,
            '/tof_left',
            self.tof_left_callback,
            10
        )
        self.tof_right_sub = self.create_subscription(
            LaserScan,
            '/tof_right',
            self.tof_right_callback,
            10
        )

        self.imu_sub = self.create_subscription(
            Imu,
            '/imu_plugin/out',
            self.imu_callback,
            10
        )
        # rel_x = (self.feedback.pose.pose.position.x - (-1.5))/0.25
        # rel_y = (self.feedback.pose.pose.position.y - (-1.5))/0.25
        self.prev_distance = self.distance_to_goal()

    def odom_callback(self, msg):
        """
        Callback to receive odometry feedback from Gazebo.
        """
        self.feedback = msg

    def wait_for_feedback(self):
        while self.feedback is None and rclpy.ok():
            rclpy.spin_once(self)

    def move_forward(self, distance=0.25, speed=0.1, stuck_threshold=0.0005, stuck_max_count=200):
        """
        Publishes a forward movement command and waits for feedback.
        Args:
            distance (float): Distance to move forward in meters.
            speed (float): Linear speed in m/s.
        Returns:
            Odometry: The feedback after movement.
        """
        self.wait_for_feedback()
        start = self.feedback.pose.pose.position
        self.prev_distance = self.distance_to_goal()  # Update previous distance to goal

        move_cmd = Twist()
        move_cmd.linear.x = speed
        move_cmd.angular.z = 0.0

        moved = 0.0
        stuck_count = 0
        last_pos = (start.x, start.y)
        while rclpy.ok():
            rclpy.spin_once(self)
            current = self.feedback.pose.pose.position
            moved = ((current.x - start.x) ** 2 + (current.y - start.y) ** 2) ** 0.5

                        # Check if stuck (not moving enough)
            delta = ((current.x - last_pos[0]) ** 2 + (current.y - last_pos[1]) ** 2) ** 0.5
            if delta < stuck_threshold:
                stuck_count += 1
            else:
                stuck_count = 0
            last_pos = (current.x, current.y)

            if moved >= distance or stuck_count >= stuck_max_count:
                break

            self.cmd_vel_pub.publish(move_cmd)
            time.sleep(self.timer_period)

        # Stop the robot
        print(start.x)
        print(current.x)
        print(moved)
        self.cmd_vel_pub.publish(Twist())
        return self.feedback

    def quaternion_to_yaw(self, q):
        """Extract yaw from quaternion (w, x, y, z)."""
        if q is None:
            print("Warning: quaternion is None in quaternion_to_yaw")
            return 0.0  # or return a default value, or raise an exception
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]."""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def shortest_angular_distance(self, from_angle, to_angle):
        """Compute the minimal angular difference (with direction)."""
        return self.normalize_angle(to_angle - from_angle)

    def turn(self, angle_deg=90, angular_speed=1.0):
        """
        Turns the robot in-place using odometry-based yaw.
        Args:
            angle_deg (float): Target angle in degrees.
            angular_speed (float): Angular speed in radians/sec.
        """
        self.prev_distance = self.distance_to_goal()  # Update previous distance to goal
        target_angle = math.radians(angle_deg)
        move_cmd = Twist()
        move_cmd.linear.x = 0.0
        move_cmd.linear.y = 0.0
        move_cmd.linear.z = 0.0
        move_cmd.angular.z = math.copysign(angular_speed, target_angle)

        # Wait until odometry data is available
        while self.feedback is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

        start_q = self.feedback.pose.pose.orientation
        start_yaw = self.quaternion_to_yaw(start_q)
        turned = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            current_q = self.feedback.pose.pose.orientation
            current_yaw = self.quaternion_to_yaw(current_q)
            turned = self.shortest_angular_distance(start_yaw, current_yaw)

            if abs(turned) >= abs(target_angle):
                break

            self.cmd_vel_pub.publish(move_cmd)
            time.sleep(self.timer_period)

        self.cmd_vel_pub.publish(Twist())  # stop
        return self.feedback

    def turn_left(self, angle=90, angular_speed=0.25):
        self.direction += 1
        self.direction %= 4
        return self.pid_turn(angle_deg=angle, type="left")


    def turn_right(self, angle=90, angular_speed=0.25):
        self.direction -= 1
        self.direction %= 4
        return self.pid_turn(angle_deg=-angle, type="right")

    def get_feedback(self):
        return self.feedback
    
    def tof_front_callback(self, msg):
    # msg.ranges is a list, for 1-sample ray sensor it will have one value
        if msg.ranges:
            self.tof_front_distance = msg.ranges[0]

    def tof_left_callback(self, msg):
    # msg.ranges is a list, for 1-sample ray sensor it will have one value
        if msg.ranges:
            self.tof_left_distance = msg.ranges[0]

    def tof_right_callback(self, msg):
    # msg.ranges is a list, for 1-sample ray sensor it will have one value
        if msg.ranges:
            self.tof_right_distance = msg.ranges[0]

    def get_tof_distance(self):
        return self.tof_front_distance
    
    def imu_callback(self, msg):
        self.imu_orientation = msg.orientation

    def pid_turn(self, angle_deg=90, type="left"):
        
        # Wait for odometry
        while self.feedback is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
        self.prev_distance = self.distance_to_goal()  # Update previous distance to goal

        start_q = self.imu_orientation
        # start_yaw = self.quaternion_to_yaw(start_q)
        target_yaw = (self.direction * (math.pi/2)) - math.pi
        if self.direction == 0 and type == "left":
            target_yaw = math.pi
        elif self.direction == 1 and type == "left":
            self.turn(4)
        elif self.direction == 3 and type == "right":
            self.turn(-4)                           #logic correction for specific cases
        
        pid= PID(2.5, 0.0, 0.5, setpoint=target_yaw) #change kp, ki, kd here
        pid.output_limits = (-0.5, 0.5)             #max and min angular speed
        
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            
            
            current_q = self.imu_orientation
            current_yaw = self.quaternion_to_yaw(current_q)
            
            error = self.shortest_angular_distance(current_yaw, target_yaw)
            
            if abs(error) < math.radians(0.5):
                break
            
            omega = pid(current_yaw)
            
            move_cmd = Twist()
            move_cmd.angular.z = omega
            self.cmd_vel_pub.publish(move_cmd)
            
        self.cmd_vel_pub.publish(Twist())
        print("Current direction:", self.direction, "Current yaw:", math.degrees(self.quaternion_to_yaw(self.imu_orientation)))
        return self.feedback
    

    # rl related methods
    def perform_action(self, action):
        # 0: forward, 1: left, 2: right
        if action == 0:
            print("Moving forward")
            self.move_forward(speed=0.3)
        elif action == 1:
            print("Turning left")
            self.turn_left()
        elif action == 2:
            print("Turning right")
            self.turn_right()

    def get_state(self):
        def normalize_state(state):
            x, y, theta, front, left, right = state
            x /= 16
            y /= 16
            theta /= np.pi
            front = min(front, 3.0) / 2.0
            left = min(left, 3.0) / 2.0
            right = min(right, 3.0) / 2.0
            return np.array([x, y, theta, front, left, right], dtype=np.float32)
        # Return [x, y, theta] or lidar scan
        rel_x = (self.feedback.pose.pose.position.x - (-1.5)) / 0.25
        rel_y = (self.feedback.pose.pose.position.y - (-1.5)) / 0.25
        theta = self.quaternion_to_yaw(self.feedback.pose.pose.orientation)
        return normalize_state((rel_x, rel_y, theta, self.tof_front_distance, self.tof_left_distance, self.tof_right_distance))

    def get_reward(self):
        # 1. Compute progress toward goal
        current_distance = self.distance_to_goal()
        delta = self.prev_distance - current_distance
        self.prev_distance = current_distance

        progress_reward = 20.0 * delta  # Encourage approaching the goal
        print("progress reward: ", progress_reward)
        step_penalty = -0.5            # Penalize time-wasting
        goal_reward = 100.0            # Big reward at goal
        collision_penalty = -100.0     # Big penalty on collision
        wall_proximity_penalty = 0.0   # Initialize

        # 2. Penalize being too close to a wall (e.g., < 0.04 m)
        tof_readings = [self.tof_front_distance, self.tof_left_distance, self.tof_right_distance]
        danger_threshold = 0.04
        for distance in tof_readings:
            if distance < danger_threshold:
                wall_proximity_penalty -= 5.0  # per sensor too close

        # 3. Combine rewards
        reward = step_penalty + progress_reward + wall_proximity_penalty

        # 4. Check for terminal conditions
        if self.at_goal():
            reward += goal_reward
        if self.collided():  # Optional, or inferred via ToF spikes or odom stuck
            reward += collision_penalty

        return reward
    
    def at_goal(self):
        current_distance = self.distance_to_goal()
        return current_distance < 0.1  # Close enough to goal
    
    def collided(self):
        # return true if odom stuck or pitch or roll is non zero
        if self.feedback is None:
            return False
        
        if self.tof_front_distance is not None and self.tof_front_distance < 0.015:
            return True
        position = self.feedback.pose.pose.position
        orientation = self.feedback.pose.pose.orientation
        roll = math.atan2(2.0 * (orientation.w * orientation.x + orientation.y * orientation.z),
                          1.0 - 2.0 * (orientation.x * orientation.x + orientation.y * orientation.y))
        pitch = math.asin(2.0 * (orientation.w * orientation.y - orientation.x * orientation.z))
        return (roll > 0.1 or roll < -0.1 or pitch > 0.1 or pitch < -0.1 or
                position.x < -10 or position.x > 10 or
                position.y < -10 or position.y > 10)

    def distance_to_goal(self):
        rel_x = (self.feedback.pose.pose.position.x - (-1.5))/0.25
        rel_y = (self.feedback.pose.pose.position.y - (-1.5))/0.25
        return np.linalg.norm(np.array([rel_x, rel_y]) - np.array([8, 8]))

    def check_done(self):
        # Done if reached goal or collision
        return self.at_goal() or self.collided()

    def reset_simulation(self):
        print("deleting robot...")
        subprocess.run([
            "ros2", "service", "call", "/delete_entity", "gazebo_msgs/DeleteEntity",
            "{name: 'micromouse'}"
        ])
        print("respawning robot...")
        subprocess.run([
            "ros2", "run", "gazebo_ros", "spawn_entity.py",
            "-topic", "robot_description",
            "-entity", "micromouse",
            "-x", "-1.5", "-y", "-2.32", "-z", "0.08"
        ])

        # reset attributes
        initial_pose = Pose()
        initial_pose.position = Point(x=-1.5, y=-2.32, z=0.08)
        initial_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        self.feedback = Odometry()
        self.feedback.pose.pose = initial_pose
        self.tof_front_distance = float('inf')
        self.tof_left_distance = float('inf')
        self.tof_right_distance = float('inf')
        self.prev_distance = np.linalg.norm(np.array([8, 8]) - np.array([0, 0]))
        self.imu_orientation = None  # Reset IMU orientation

        print("Waiting for IMU orientation after reset...")
        timeout = time.time() + 5  # wait up to 5 seconds
        while self.imu_orientation is None and time.time() < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        print("IMU orientation received.")

        print("Resetting simulation...")

    def shutdown(self):
        # Clean up ROS 2 stuff
        self.cmd_vel_pub.publish(Twist())  # Ensure robot stops
        self.destroy_node()
        pass


def main():
    rclpy.init()
    simulator = RosSimulator()

    try:
        # Example usage:
        simulator.move_forward()
        rel_x = (simulator.feedback.pose.pose.position.x - (-1.5))/0.25
        print(rel_x)
        simulator.move_forward()
        rel_x = (simulator.feedback.pose.pose.position.x - (-1.5))/0.25
        print(rel_x)
    except KeyboardInterrupt:
        pass
    finally:
        simulator.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
