from setuptools import setup
import os
from glob import glob

package_name = 'gem_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        # 必须有的 ROS2 包注册标记
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        # 安装 package.xml
        ('share/' + package_name, ['package.xml']),
        
        # 如果你有 Launch 文件，取消下面这行的注释
        # (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anthony (Zhe Tao)',
    maintainer_email='htliang517@gmail.com',
    description='Controller and utility nodes for GEM vehicle in ROS 2',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 1. 主控制器节点
            'controller_node = gem_controller.controller:main',
            
            # 2. Gazebo 模型位置设置工具 (之前修改的 set_pos.py)
            'set_pos = gem_controller.set_pos:main',
            
            # 3. Twist 转 Ackermann 桥接节点 (之前修改的 velcmd_to_ackermann.py)
            'cmd_vel_to_ackermann = gem_controller.velcmd_to_ackermann:main',
        ],
    },
)
