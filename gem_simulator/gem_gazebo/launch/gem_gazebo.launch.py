import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # ================================
    # 1. 声明 Launch 参数 (Arguments)
    # ================================
    namespace_arg = DeclareLaunchArgument('namespace', default_value='', description='Namespace for the vehicle')
    cmd_timeout_arg = DeclareLaunchArgument('cmd_timeout', default_value='0.5', description='Command timeout')
    
    # 车辆初始位姿参数
    x_arg = DeclareLaunchArgument('x', default_value='0.0')
    y_arg = DeclareLaunchArgument('y', default_value='-98.0')
    z_arg = DeclareLaunchArgument('z', default_value='0.3')
    yaw_arg = DeclareLaunchArgument('yaw', default_value='0.0')
    roll_arg = DeclareLaunchArgument('roll', default_value='0.0')
    pitch_arg = DeclareLaunchArgument('pitch', default_value='0.0')

    # 获取参数值
    namespace = LaunchConfiguration('namespace')
    cmd_timeout = LaunchConfiguration('cmd_timeout')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    z = LaunchConfiguration('z')
    yaw = LaunchConfiguration('yaw')
    roll = LaunchConfiguration('roll')
    pitch = LaunchConfiguration('pitch')

    # ================================
    # 2. 包含其他 Launch 文件
    # ================================
    # 相当于 <include file="$(find gem_description)/launch/gem_description.launch">
    # 注意：前提是你也把 gem_description 的 launch 改成了 .launch.py
    gem_description_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gem_description'), 'launch', 'gem_description.launch.py'])
        ]),
        launch_arguments={'namespace': namespace}.items()
    )

    # ================================
    # 3. 定义节点 (Nodes)
    # ================================
    
    # 相当于 <node name="spawn_model" pkg="gazebo_ros" type="spawn_model" ... />
    # ROS 2 中通过订阅 robot_state_publisher 发布的 robot_description 话题来生成模型
    spawn_entity_node = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'gem',
            '-topic', 'robot_description', 
            '-x', x, '-y', y, '-z', z,
            '-R', roll, '-P', pitch, '-Y', yaw
        ],
        output='screen'
    )

    # 相当于 <node name="joint_state_publisher" ... />
    joint_state_publisher_node = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        parameters=[{'rate': 0.1, 'use_gui': False}],
        output='screen'
    )

    # 相当于 <node name="ackermann_controller" pkg="gem_gazebo" type="gem_control.py" ... />
    # 自动加载 yaml 配置并传入 cmd_timeout 参数
    gem_control_node = Node(
        package='gem_gazebo',
        # 注意：如果你在 setup.py 的 entry_points 里注册的是 gem_control，这里就写 gem_control
        executable='gem_control', 
        name='ackermann_controller',
        parameters=[
            {'cmd_timeout': cmd_timeout},
            PathJoinSubstitution([FindPackageShare('gem_gazebo'), 'config', 'gem_ackermann_control_params.yaml'])
        ],
        output='screen'
    )

    # ================================
    # 4. 组装 Namespace Group
    # ================================
    # 相当于 <group ns="$(arg namespace)">
    namespace_group = GroupAction([
        PushRosNamespace(namespace),
        spawn_entity_node,
        joint_state_publisher_node,
        gem_control_node,
        
        # ⚠️ 注意：ROS 1 的 controller_manager spawner 在这里被省略了。
        # 在 ROS 2 中，底层关节控制通常由 ros2_control 框架接管。
        # 如果你的 URDF 里已经配好了 gazebo_ros2_control 插件，你需要使用下面这种节点：
        # Node(
        #     package='controller_manager',
        #     executable='spawner',
        #     arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
        # ),
    ])

    # ================================
    # 5. 返回 LaunchDescription
    # ================================
    return LaunchDescription([
        # 添加参数声明
        namespace_arg,
        cmd_timeout_arg,
        x_arg, y_arg, z_arg, yaw_arg, roll_arg, pitch_arg,
        
        # 启动描述
        gem_description_launch,
        namespace_group
    ])