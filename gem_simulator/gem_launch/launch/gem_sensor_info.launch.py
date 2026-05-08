from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    
    # 对应原代码 <node name="gem_sensor_info" pkg="gem_gazebo" type="gem_sensor_info.py"/>
    sensor_info_node = Node(
        package='gem_gazebo',
        executable='gem_sensor_info', # 注意这里要和 gem_gazebo 中 setup.py 里 entry_points 注册的名字一致
        name='gem_sensor_info',
        output='screen'
    )

    return LaunchDescription([
        sensor_info_node
    ])