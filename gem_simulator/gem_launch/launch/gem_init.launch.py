import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # ================================
    # 1. 声明参数
    # ================================
    world_name_arg = DeclareLaunchArgument('world_name', default_value='example.world')
    x_arg = DeclareLaunchArgument('x', default_value='0.0')
    y_arg = DeclareLaunchArgument('y', default_value='0.0')
    yaw_arg = DeclareLaunchArgument('yaw', default_value='0.0')

    # 获取参数
    world_name = LaunchConfiguration('world_name')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    yaw = LaunchConfiguration('yaw')

    # ================================
    # 2. 启动 Gazebo World
    # ================================
    # 构造 world 文件的绝对路径: gem_gazebo/worlds/$(arg world_name)
    world_path = PathJoinSubstitution([
        FindPackageShare('gem_gazebo'), 'worlds', world_name
    ])

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={'world': world_path}.items()
    )

    # ================================
    # 3. 生成 GEM 小车
    # ================================
    # 对应原代码的 include gem_vehicle.launch
    gem_vehicle_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gem_gazebo'), 'launch', 'gem_gazebo.launch.py'])
        ]),
        launch_arguments={
            'x': x,
            'y': y,
            'yaw': yaw
        }.items()
    )

    # ================================
    # 4. 启动 RViz2
    # ================================
    # 注意：ROS 2 中 rviz 节点变成了 rviz2
    rviz_config_file = PathJoinSubstitution([
        FindPackageShare('gem_launch'), 'config_rviz', 'customed_view.rviz'
    ])
    
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        #arguments=['-d', rviz_config_file],
        output='screen'
    )

    # ================================
    # 5. 返回总启动配置
    # ================================
    return LaunchDescription([
        world_name_arg,
        x_arg, y_arg, yaw_arg,
        gazebo_launch,
        gem_vehicle_launch,
        rviz_node
    ])