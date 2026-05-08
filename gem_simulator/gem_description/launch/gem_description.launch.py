import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # ================================
    # 1. 声明命名空间参数 (兼容 gem_vehicle.launch 传参)
    # ================================
    namespace_arg = DeclareLaunchArgument(
        'namespace', 
        default_value='', 
        description='Namespace for the vehicle'
    )
    namespace = LaunchConfiguration('namespace')

    # ================================
    # 2. 定位 Xacro / URDF 模型文件
    # ================================
    pkg_share = FindPackageShare('gem_description')
    xacro_file = PathJoinSubstitution([pkg_share, 'urdf', 'gem.urdf.xacro'])

    # 使用 Command 动态运行 xacro 进行模型解析
    # 这等价于 ROS 1 中的 <param name="robot_description" command="$(find xacro)/xacro ..." />
    robot_description_content = Command(['xacro ', xacro_file])

    # ================================
    # 3. 启动 robot_state_publisher 节点
    # ================================
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        namespace=namespace,
        output='screen',
        parameters=[{
            'robot_description': robot_description_content,
            'publish_frequency': 50.0  # TF 树发布频率，可根据仿真需求调整
        }]
    )

    # ================================
    # 4. 返回 Launch 描述
    # ================================
    return LaunchDescription([
        namespace_arg,
        robot_state_publisher_node
    ])