#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from rclpy.qos import qos_profile_sensor_data # 图像传输专用 QoS

class WebcamPublisher(Node):
    def __init__(self):
        super().__init__('webcam_publisher_node')

        # [关键修改] 使用传感器专用 QoS 策略（Best Effort）
        self.image_pub = self.create_publisher(
            Image, 
            '/camera/color/image_raw', 
            qos_profile_sensor_data)

        self.bridge = CvBridge()

        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

        if not self.cap.isOpened():
            self.get_logger().error("无法打开摄像头，请检查设备是否连接！")
            return

        self.get_logger().info("Webcam publisher node 已启动，正在发布视频流...")

        # [关键修改] 创建定时器替代 while 循环 (10Hz)
        timer_period = 0.1  # 秒
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def timer_callback(self):
        # 捕捉一帧图像
        ret, frame = self.cap.read()

        if ret:
            # 将 OpenCV 图像转换为 ROS 2 消息
            image_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            
            # [关键修改] 填充时间戳，这对下游节点（如 YOLO）做数据对齐至关重要
            image_msg.header.stamp = self.get_clock().now().to_msg()
            image_msg.header.frame_id = "camera_link"

            # 发布图像
            self.image_pub.publish(image_msg)
        else:
            self.get_logger().warn("未能从摄像头捕获图像...")

    def cleanup(self):
        # 释放资源
        if self.cap.isOpened():
            self.cap.release()
            self.get_logger().info("摄像头已安全释放。")

def main(args=None):
    rclpy.init(args=args)
    node = WebcamPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # [关键修改] 确保硬件资源在节点关闭时被释放
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()