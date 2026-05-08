#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from pacmod2_msgs.msg import PacmodCmd, PositionWithSpeed
from ackermann_msgs.msg import AckermannDrive

class PacmodToAckermann(Node):
    def __init__(self):
        # 初始化节点
        super().__init__('pacmod_to_ackermann')

        # [关键修改] 创建发布者，队列长度设为 10
        self.ackermann_pub = self.create_publisher(
            AckermannDrive, 
            '/ackermann_cmd', 
            10
        )

        # [关键修改] 创建订阅者
        self.steer_sub = self.create_subscription(
            PositionWithSpeed, 
            '/pacmod/as_rx/steer_cmd', 
            self.steer_callback, 
            10
        )
        self.accel_sub = self.create_subscription(
            PacmodCmd, 
            '/pacmod/as_rx/accel_cmd', 
            self.accel_callback, 
            10
        )
        self.brake_sub = self.create_subscription(
            PacmodCmd, 
            '/pacmod/as_rx/brake_cmd', 
            self.brake_callback, 
            10
        )

        # 内部状态变量
        self.current_steer = 0.0
        self.current_accel = 0.0
        self.current_brake = 0.0
        
        self.get_logger().info("Pacmod to Ackermann bridge node started.")

    def steer_callback(self, msg):
        self.current_steer = msg.angular_position
        self.publish_ackermann()

    def accel_callback(self, msg):
        self.current_accel = msg.f64_cmd  # 假设这是加速度值
        self.publish_ackermann()

    def brake_callback(self, msg):
        self.current_brake = msg.f64_cmd  # 假设这是刹车值
        self.publish_ackermann()

    def publish_ackermann(self):
        ackermann_msg = AckermannDrive()
        ackermann_msg.steering_angle = self.current_steer
        
        # 减去刹车值以获得净速度
        ackermann_msg.speed = self.current_accel - self.current_brake  

        # 发布到 /ackermann_cmd
        self.ackermann_pub.publish(ackermann_msg)

        # [关键修改] 使用 ROS 2 格式的日志打印
        self.get_logger().info(
            f"Publishing Ackermann - Speed: {ackermann_msg.speed:.2f}, Steering Angle: {ackermann_msg.steering_angle:.2f}"
        )

# [关键修改] ROS 2 标准的主函数入口
def main(args=None):
    rclpy.init(args=args)
    node = PacmodToAckermann()
    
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