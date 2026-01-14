import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float32MultiArray, Float32
import pandas as pd
import numpy as np
import math
import os
from transforms3d.euler import quat2euler

# --- CONFIG ---
CSV_PATH = '/root/sim_ws/src/f1tenth_gym_ros/racelines/FTMHalle_ws25.csv'
WB = 0.33
K_SOFT = 1.0

class StanleyController(Node):
    def __init__(self):
        super().__init__('stanley_controller')
        
        # 1. Load Waypoints
        if not os.path.exists(CSV_PATH):
            self.get_logger().error(f"CSV not found: {CSV_PATH}")
            exit()
        df = pd.read_csv(CSV_PATH)
        self.waypoints = df[['x', 'y', 'yaw']].values  # We assume no speed col
        
        # 2. Control Variables (Controlled by RL)
        self.k_gain = 1.0   # Default start
        self.target_speed = 2.0 

        # 3. Communication
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        
        # RL INTERFACE
        # Publisher: Send State TO the Brain
        self.obs_pub = self.create_publisher(Float32MultiArray, '/rl/observation', 10)
        
        # Subscribers: Receive Actions FROM the Brain
        self.gain_sub = self.create_subscription(Float32, '/rl/k_gain', self.gain_cb, 10)
        self.speed_sub = self.create_subscription(Float32, '/rl/speed', self.speed_cb, 10)
        
        # Odometry (Main Loop)
        self.odom_sub = self.create_subscription(Odometry, '/ego_racecar/odom', self.drive_callback, 10)

    def gain_cb(self, msg): self.k_gain = msg.data
    def speed_cb(self, msg): self.target_speed = msg.data

    def drive_callback(self, msg):
        # --- A. STATE ESTIMATION ---
        pos_x = msg.pose.pose.position.x
        pos_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, car_yaw = quat2euler([q.w, q.x, q.y, q.z])
        
        # Front Axle Calc
        front_x = pos_x + WB * math.cos(car_yaw)
        front_y = pos_y + WB * math.sin(car_yaw)

        # Find Nearest Waypoint
        dists = np.sum((self.waypoints[:, :2] - np.array([front_x, front_y]))**2, axis=1)
        target_idx = np.argmin(dists)
        target_pt = self.waypoints[target_idx]

        # --- B. ERROR CALCULATION ---
        # 1. Cross Track Error
        dx = target_pt[0] - front_x
        dy = target_pt[1] - front_y
        cte = -math.sin(car_yaw)*dx + math.cos(car_yaw)*dy
        
        # 2. Heading Error
        track_yaw = target_pt[2]
        heading_error = track_yaw - car_yaw
        while heading_error > math.pi: heading_error -= 2*math.pi
        while heading_error < -math.pi: heading_error += 2*math.pi

        # 3. LOOKAHEAD CURVATURE (Crucial for Speed Control)
        # Look 10 indices ahead (approx 1 meter if points are dense)
        look_idx = (target_idx + 10) % len(self.waypoints)
        future_yaw = self.waypoints[look_idx, 2]
        
        curvature = future_yaw - track_yaw
        while curvature > math.pi: curvature -= 2*math.pi
        while curvature < -math.pi: curvature += 2*math.pi

        # --- C. SEND TO RL BRAIN ---
        # Order must match your Training Wrapper!
        # [CTE, Heading, Current_Speed, Curvature]
        obs_msg = Float32MultiArray()
        # Note: We use self.target_speed as proxy for current speed here if odom speed is noisy
        obs_msg.data = [float(cte), float(heading_error), float(self.target_speed), float(curvature)]
        self.obs_pub.publish(obs_msg)

        # --- D. STANLEY CONTROL EXECUTION ---
        # Use the latest variables set by the RL agent
        crosstrack_term = math.atan2(self.k_gain * cte, self.target_speed + K_SOFT)
        steering_angle = heading_error + crosstrack_term
        steering_angle = max(min(steering_angle, 0.4), -0.4)

        # Publish Drive
        drive_msg = AckermannDriveStamped()
        drive_msg.drive.steering_angle = float(steering_angle)
        drive_msg.drive.speed = float(self.target_speed)
        self.drive_pub.publish(drive_msg)

def main(args=None):
    rclpy.init(args=args)
    node = StanleyController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()