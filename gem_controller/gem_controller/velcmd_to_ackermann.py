#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from ackermann_msgs.msg import AckermannDrive

class CmdVelToAckermann(Node):
    def __init__(self):
        # 初始化节点
        super().__init__('cmd_vel_to_ackermann')
        
        # [关键修改] 创建订阅者
        # 订阅 /cmd_vel 话题，消息类型为 Twist
        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.callback,
            10) # 队列深度为 10
            
        # [关键修改] 创建发布者
        # 发布到 /ackermann_cmd 话题，消息类型为 AckermannDrive
        self.control_pub = self.create_publisher(
            AckermannDrive, 
            '/ackermann_cmd', 
            10)

        self.get_logger().info("CmdVel to Ackermann Bridge Node Initialized.")

    def callback(self, msg):
        # 从 Twist 消息中提取线速度和角速度
        linear_velocity = msg.linear.x
        angular_velocity = msg.angular.z

        # [关键修改] 使用 ROS 2 日志系统
        self.get_logger().info(
            f"Received cmd_vel - Speed: {linear_velocity:.2f}, Turn: {angular_velocity:.2f}",
            throttle_duration_sec=0.5 # 防止打印过快，每 0.5 秒打印一次
        )

        # 打包 Ackermann 指令
        new_ackermann_cmd = AckermannDrive()
        new_ackermann_cmd.speed = linear_velocity
        # 这里直接将 angular.z 映射为 steering_angle
        # 注意：在实际车辆中，可能需要根据轴距 L 进行转换：tan(delta) = L * omega / v
        new_ackermann_cmd.steering_angle = angular_velocity

        # 发布指令
        self.control_pub.publish(new_ackermann_cmd)

# ROS 2 标准入口函数
def main(args=None):
    rclpy.init(args=args)
    node = CmdVelToAckermann()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
