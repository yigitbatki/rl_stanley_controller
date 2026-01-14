f1tenth_gym_ros/
├── config/
│   └── FTMHalle_ws25.csv       # Your map waypoints
├── models/
│   └── ppo_agent.zip           # Your trained RL model file
├── f1tenth_gym_ros/            # Python package folder
│   ├── __init__.py
│   ├── stanley_controller.py   # NODE 1: The "Muscle" (Physics & Lidar)
│   └── rl_inference_node.py    # NODE 2: The "Brain" (PPO Model)
├── setup.py
└── package.xml
