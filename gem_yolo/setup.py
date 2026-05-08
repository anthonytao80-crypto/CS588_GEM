from setuptools import setup
import os
from glob import glob

package_name = 'gem_yolo'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        
        # [关键修改] 路径必须与你源码包中的文件夹名称完全一致
        # 如果你的文件夹叫 weight，这里就写 weight/*.pt
        (os.path.join('share', package_name, 'weight'), glob('weight/*.pt')),
        
        # 如果有 launch 文件，也请包含进来
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Anthony (Zhe Tao)',
    maintainer_email='htliang517@gmail.com',
    description='YOLO detection nodes for GEM vehicle in ROS 2',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 1. 基础 YOLO 节点 (yolo.py)
            'yolo_node = gem_yolo.yolo:main',
            
            # 2. CUDA 加速版 (yolo_cuda.py)
            'yolo_cuda = gem_yolo.yolo_cuda:main',
            
            # 3. 带安全区域判定的完整版 (yolo_cuda2.py)
            'yolo_safe_zone = gem_yolo.yolo_cuda2:main',
        ],
    },
)