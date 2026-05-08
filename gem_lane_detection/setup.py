from setuptools import setup
import os
from glob import glob

package_name = 'gem_lane_detection'

setup(
    name=package_name,
    version='0.0.0',
    # 确保安装包内所有子模块
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        
        # [关键] 安装 Launch 文件
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        
        # [关键] 安装 RViz 配置文件（根据你之前的路径，假设在 launch 文件夹下）
        (os.path.join('share', package_name, 'launch'), glob('launch/*.rviz')),
        
        # [关键] 安装 YOLO 权重文件 (确保路径与你代码中 get_package_share_directory 对应)
        (os.path.join('share', package_name, 'weights'), glob('weights/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anthony (Zhe Tao)',
    maintainer_email='htliang517@gmail.com',
    description='Lane detection and perception fusion for GEM vehicle in ROS 2',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 实车 ZED2 节点
            'student_vision = gem_lane_detection.studentVision:main',
            
            # Gazebo 仿真节点
            'student_vision_gazebo = gem_lane_detection.studentVision_gazebo:main',
            
            # YOLOpv2 融合感知节点 (ZED2 实车)
            'yolop_zed = gem_lane_detection.yolopv2:main',
            
            # YOLOpv2 锥桶绕行节点 (仿真/特定场景)
            'yolop_cone = gem_lane_detection.yolop_cone:main',
        ],
    },
)