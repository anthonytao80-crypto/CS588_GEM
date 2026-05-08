#!/usr/bin/env python3

import math
import numpy as np

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry  # [关键修改] 替代 Gazebo 服务，用于获取车速

class PredefinedVehicleController(Node):

    def __init__(self):
        super().__init__('predefined_test_node')
        
        self.hz = 10.0
        
        # [关键修改] 创建 Publisher
        self.controlPub = self.create_publisher(AckermannDrive, '/ackermann_cmd', 10)
        
        # [关键修改] 创建 Subscriber 替代 Gazebo 服务获取车速
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.L = 1.75  
        self.max_accel = 0.48  

        self.ackermann_msg = AckermannDrive()
        self.ackermann_msg.acceleration = 0.0
        self.ackermann_msg.steering_angle = 0.0

        self.curr_vel = 0.0
        
        # 时间记录变量
        self.start_time = None

        # [关键修改] 使用定时器替代 while 循环
        self.timer = self.create_timer(1.0 / self.hz, self.control_loop)
        self.get_logger().info("Predefined Controller Initialized. Waiting to start...")

    # [关键修改] 从里程计中获取真实车速
    def odom_callback(self, msg):
        vel_x = msg.twist.twist.linear.x
        vel_y = msg.twist.twist.linear.y
        self.curr_vel = np.sqrt(vel_x**2 + vel_y**2)

    def front2steer(self, f_angle):
        if(f_angle > 35):
            f_angle = 35
        if (f_angle < -35):
            f_angle = -35
        if (f_angle > 0):
            steer_angle = round(-0.1084*f_angle**2 + 21.775*f_angle, 2)
        elif (f_angle < 0):
            f_angle = -f_angle
            steer_angle = -round(-0.1084*f_angle**2 + 21.775*f_angle, 2)
        else:
            steer_angle = 0.0
        return steer_angle

    def control_loop(self):
        # [关键修改] ROS 2 获取当前时间的方式
        current_time = self.get_clock().now().nanoseconds / 1e9

        # 初始化启动时间 (代替原本的 rospy.sleep(1))
        if self.start_time is None:
            self.start_time = current_time + 1.0  # 延迟 1 秒后算作正式启动
            return

        # 如果还在那最初的 1 秒等待期内，就什么都不做
        if current_time < self.start_time:
            return

        elapsed_time = round(current_time - self.start_time, 1)
        # self.get_logger().info(f"Time elapsed: {elapsed_time}")

        # 预编程的时间轨迹
        if elapsed_time < 33.4:
            target_velocity = 1.0 # m/s
            target_steering = 0.0 # rad
        elif elapsed_time < 54.0:
            target_velocity = 1.0 # m/s
            target_steering = 0.38 # rad
        elif elapsed_time < 61.2:
            target_velocity = 1.0 # m/s
            target_steering = -0.38 # rad
        elif elapsed_time < 80.0:
            target_velocity = 1.0 # m/s
            target_steering = 0.0 # rad
        else:
            target_velocity = 0.0 # m/s
            target_steering = 0.0 # rad

        # 转换为角度用于打印 (与原代码保持一致)
        target_steering_deg = np.degrees(target_steering)
        # target_steering_deg = self.front2steer(target_steering_deg)

        self.get_logger().info("-----")
        self.get_logger().info(f"Time elapsed:        {elapsed_time} s")
        self.get_logger().info(f"target_velocity[m/s]: {round(target_velocity, 2)}")
        self.get_logger().info(f"target_steering[deg]: {round(target_steering_deg, 2)}")

        # 再次转换回弧度发布
        final_steering_rad = np.radians(target_steering_deg)

        # 简单的 P 控制计算油门
        acc = target_velocity - self.curr_vel

        if acc > 0.64 :
            throttle_percent = self.max_accel
        elif acc < 0.0 :
            throttle_percent = 0.0
        else:
            throttle_percent = acc / 0.64 * self.max_accel  

        # 打包并发布命令
        self.ackermann_msg.speed = target_velocity 
        self.ackermann_msg.acceleration = throttle_percent 
        self.ackermann_msg.steering_angle = final_steering_rad 

        self.controlPub.publish(self.ackermann_msg)

# 标准的 ROS 2 入口
def main(args=None):
    rclpy.init(args=args)
    vc = PredefinedVehicleController()
    
    try:
        rclpy.spin(vc)
    except KeyboardInterrupt:
        pass
    finally:
        vc.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
