#!/usr/bin/env python3

import sys
import argparse
import math

# ROS 2 Headers
import rclpy
from rclpy.node import Node

# ROS 2 Gazebo 服务和消息类型
from gazebo_msgs.srv import SetEntityState
from gazebo_msgs.msg import EntityState

# 纯数学的欧拉角转四元数（替代原来的 util 导入，避免兼容性问题）
def euler_to_quaternion(yaw, pitch=0.0, roll=0.0):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    q = [0]*4
    q[0] = sr * cp * cy - cr * sp * sy # x
    q[1] = cr * sp * cy + sr * cp * sy # y
    q[2] = cr * cp * sy - sr * sp * cy # z
    q[3] = cr * cp * cy + sr * sp * sy # w
    return q

class SetPosNode(Node):
    def __init__(self):
        super().__init__('set_pos_node')
        
        # [关键修改] 使用 ROS 2 的 EntityState 服务
        self.cli = self.create_client(SetEntityState, '/set_entity_state')
        
        # 等待仿真服务启动
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('/set_entity_state 服务未就绪，等待仿真环境启动...')
            
    def set_position(self, x, y, yaw):
        req = SetEntityState.Request()
        
        state = EntityState()
        state.name = 'gem'  # 你的车辆模型名称
        
        # 默认线速度和角速度都是 0，这里只需设置位置
        state.pose.position.x = float(x)
        state.pose.position.y = float(y)
        state.pose.position.z = 1.0
        
        # 设置朝向
        q = euler_to_quaternion(yaw)
        state.pose.orientation.x = q[0]
        state.pose.orientation.y = q[1]
        state.pose.orientation.z = q[2]
        state.pose.orientation.w = q[3]
        
        req.state = state
        
        self.get_logger().info(f"正在将车辆移动到 X: {x}, Y: {y}, Yaw: {yaw}")
        
        # 异步调用服务并等待结果
        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        
        response = future.result()
        if response is not None and response.success:
            self.get_logger().info('位置设置成功！')
        else:
            self.get_logger().error('位置设置失败！请确认模型名称是否正确。')

def main():
    parser = argparse.ArgumentParser(description='Set the x, y position of the vehicle')
    
    # 默认值
    x_default = 0.0
    y_default = -98.0
    yaw_default = 0.0

    parser.add_argument('--x', type=float, help='x position of the vehicle.', default=x_default)
    parser.add_argument('--y', type=float, help='y position of the vehicle.', default=y_default)
    parser.add_argument('--yaw', type=float, help='yaw of the vehicle.', default=yaw_default)

    # [关键修改] 使用 parse_known_args 分离自定义参数和 ROS 2 底层参数
    argv = sys.argv
    parsed_args, ros_args = parser.parse_known_args(argv)

    # 将剥离出来的 ros_args 传给 rclpy.init
    rclpy.init(args=ros_args)
    
    node = SetPosNode()
    
    # 执行位姿设置
    node.set_position(parsed_args.x, parsed_args.y, parsed_args.yaw)
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()