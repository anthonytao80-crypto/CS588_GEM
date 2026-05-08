import os
from setuptools import setup

package_name = 'gem_launch'

def get_data_files():
    data_files = [
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]
    
    # 核心：拷贝 launch 文件和 rviz 配置文件
    directories_to_copy = ['launch', 'config_rviz']
    
    for directory in directories_to_copy:
        for path, _, files in os.walk(directory):
            file_list = [os.path.join(path, f) for f in files if not f.startswith('.')]
            if file_list:
                install_path = os.path.join('share', package_name, path)
                data_files.append((install_path, file_list))
                
    return data_files

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name], # 同样需要 gem_launch/gem_launch/__init__.py 空包
    data_files=get_data_files(),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='htliang517',
    maintainer_email='htliang517@gmail.com',
    description='GEM Vehicle Simulation Launch Package for ROS 2',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)