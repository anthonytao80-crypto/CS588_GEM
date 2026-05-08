import os
from setuptools import setup

package_name = 'gem_gazebo'

# 🌟 这个函数可以自动递归遍历所有文件夹，把你的模型、贴图完整地拷到 ROS 2 系统里
def get_data_files():
    data_files = [
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]
    
    # 将这里面列出的文件夹原封不动地安装到 ROS 2 的 share 目录下
    # 根据包的内容，可以增减：'launch', 'worlds', 'models', 'config', 'media', 'urdf', 'meshes'
    directories_to_copy = ['launch', 'worlds', 'models', 'config', 'media']
    
    for directory in directories_to_copy:
        for path, _, files in os.walk(directory):
            # 过滤掉隐藏文件
            file_list = [os.path.join(path, f) for f in files if not f.startswith('.')]
            if file_list:
                install_path = os.path.join('share', package_name, path)
                data_files.append((install_path, file_list))
                
    return data_files

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],  # 这就是为什么你要新建一个同名 Python 文件夹
    data_files=get_data_files(), # 调用上面的拷贝函数
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='htliang517',
    maintainer_email='htliang517@gmail.com',
    description='GEM Gazebo Simulator ROS 2',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 🌟 注册你移到 gem_gazebo 文件夹里的 Python 节点
            # 例如：'控制台命令名 = 包名.文件名:主函数名'
            'gem_control = gem_gazebo.gem_control:main',
            'gem_sensor_info = gem_gazebo.gem_sensor_info:main',
        ],
    },
)