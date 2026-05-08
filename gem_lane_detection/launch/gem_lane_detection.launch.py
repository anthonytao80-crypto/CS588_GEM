import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # 1. 获取包的安装路径
    pkg_dir = get_package_share_directory('gem_lane_detection')

    # 2. 定义 RViz 配置文件路径
    # 注意：在 ROS 2 习惯中，建议将配置文件放在包的 config 文件夹下
    # 如果你依然想放在 launch 文件夹下，请确保 setup.py 里包含了该路径
    rviz_config_path = os.path.join(pkg_dir, 'launch', 'config.rviz')

    # 3. 创建 Launch 描述
    return LaunchDescription([
        
        # 启动车道线检测节点 (对应原 XML 中被注释的部分)
        Node(
            package='gem_lane_detection',
            executable='student_vision', # 注意：这里是 setup.py 里 entry_points 定义的名字
            name='lane_detection',
            output='screen'
        ),

        # 启动 RViz2 节点
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config_path],
            output='screen'
        )
    ])