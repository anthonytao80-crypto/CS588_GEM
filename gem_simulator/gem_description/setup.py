import os
from setuptools import setup

package_name = 'gem_description'

# 自动递归遍历复制所有模型、网格和启动文件的函数
def get_data_files():
    data_files = [
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]
    
    # 核心：将这些文件夹完整打包
    directories_to_copy = ['launch', 'meshes', 'urdf']
    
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
    packages=[package_name], # 注意：这要求你建一个同名的 gem_description 空文件夹
    data_files=get_data_files(),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='htliang517',
    maintainer_email='htliang517@gmail.com',
    description='GEM Vehicle URDF and Meshes for ROS 2',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 此包主要提供模型，没有需要直接运行的 Python 节点脚本，留空即可
        ],
    },
)