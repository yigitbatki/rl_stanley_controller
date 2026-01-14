import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float32
from stable_baselines3 import PPO
import numpy as np
import os

# --- CONFIG ---
# Path to your trained zip file
MODEL_PATH = '/root/sim_ws/src/f1tenth_gym_ros/models/ppo_agent.zip'

class RLInferenceNode(Node):
    def __init__(self):
        super().__init__('rl_inference_node')
        
        # Load Model
        if not os.path.exists(MODEL_PATH):
            self.get_logger().error(f"Model missing: {MODEL_PATH}")
            return
        self.model = PPO.load(MODEL_PATH)
        self.get_logger().info("RL Brain Loaded!")

        # Pubs/Subs
        self.obs_sub = self.create_subscription(Float32MultiArray, '/rl/observation', self.infer_cb, 10)
        
        self.gain_pub = self.create_publisher(Float32, '/rl/k_gain', 10)
        self.speed_pub = self.create_publisher(Float32, '/rl/speed', 10)

    def infer_cb(self, msg):
        # 1. Unpack Observation
        obs = np.array(msg.data, dtype=np.float32)
        
        # 2. Predict (Deterministic = No Random Noise)
        action, _ = self.model.predict(obs, deterministic=True)
        
        # 3. Publish Results
        # Action[0] = Gain, Action[1] = Speed
        gain_msg = Float32()
        gain_msg.data = float(action[0])
        self.gain_pub.publish(gain_msg)
        
        speed_msg = Float32()
        speed_msg.data = float(action[1])
        self.speed_pub.publish(speed_msg)

def main(args=None):
    rclpy.init(args=args)
    node = RLInferenceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()