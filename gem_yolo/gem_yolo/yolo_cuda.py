#!/usr/bin/env python3

import os
import time
import numpy as np
import cv2
import torch

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data

# 替代 rospkg 的 ROS 2 路径工具
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

class UltralyticsYoloNode(Node):
    def __init__(self):
        super().__init__('ultralytics_yolo_node')

        # 1. 硬件与路径初始化
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f"Running YOLO model on device: {self.device}")

        try:
            # 动态获取安装后的权重文件路径
            package_share_dir = get_package_share_directory('gem_yolo')
            model_path = os.path.join(package_share_dir, 'weight', 'best.pt')
            self.detection_model = YOLO(model_path)
            self.get_logger().info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            raise e

        self.bridge = CvBridge()

        # 2. 定义参数 (保持与原代码一致)
        self.STOP_SIGN_HEIGHT = 0.4 
        self.HUMAN_HEIGHT     = 1.7 
        self.CONE_HEIGHT      = 0.6 
        self.FOCAL_LENGTH     = 528  
        self.IMAGE_WIDTH      = 1280
        self.IMAGE_HEIGHT     = 720

        # 3. 创建发布者
        self.det_image_pub = self.create_publisher(Image, "/ultralytics_yolo/detection/image", 5)
        self.stop_signal_pub = self.create_publisher(Bool, "/ultralytics_yolo/stop_sign_detection/detected", 5)
        self.human_pub = self.create_publisher(Bool, "/ultralytics_yolo/human_detection/detected", 5)
        self.cone_pub = self.create_publisher(Bool, "/ultralytics_yolo/cone_detection/detected", 5)

        # 4. 创建订阅者 (使用 SensorData QoS 优化 ZED2 接收)
        self.create_subscription(
            Image, 
            "/zed2/zed_node/rgb/image_rect_color", 
            self.img_callback, 
            qos_profile_sensor_data)

        self.get_logger().info("Ultralytics YOLO ROS 2 Node Started.")

    def calculate_distance(self, known_height, pixel_height):
        """计算物体到摄像头的距离"""
        return (known_height * self.FOCAL_LENGTH) / max(pixel_height, 1)

    def calculate_offsets(self, center_x, center_y, distance):
        """计算相对于摄像头中心的横向和纵向偏移"""
        lateral_offset = (center_x - self.IMAGE_WIDTH / 2) * distance / self.FOCAL_LENGTH
        vertical_offset = (center_y - self.IMAGE_HEIGHT / 2) * distance / self.FOCAL_LENGTH
        return lateral_offset, vertical_offset

    def img_callback(self, data):
        try:
            # 使用 cv_bridge 将 ROS Image 转换为 OpenCV 格式 (BGR)
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return

        # 推理逻辑
        # 只有在有人查看可视化图像时，才执行推理并绘图
        det_result = self.detection_model(cv_image, verbose=False)

        if self.det_image_pub.get_subscription_count() > 0:
            det_annotated = det_result[0].plot(show=False)
            out_msg = self.bridge.cv2_to_imgmsg(det_annotated, encoding="bgr8")
            out_msg.header = data.header # 保持时间戳同步
            self.det_image_pub.publish(out_msg)

        # 遍历检测框
        for box in det_result[0].boxes:
            class_id = int(box.cls.cpu().numpy())
            class_name = self.detection_model.names[class_id]
            xyxy = box.xyxy.cpu().numpy()[0]

            # 计算长宽和中心点
            w = xyxy[2] - xyxy[0]
            h = xyxy[3] - xyxy[1]
            cx = xyxy[0] + w / 2.0
            cy = xyxy[1] + h / 2.0

            # 具体的检测触发逻辑
            if class_name == "cone":
                # print(f"----- CONE -----\nSize: {w:.1f}x{h:.1f}, Center: ({cx:.1f}, {cy:.1f})")
                
                # 保持原代码参数：阈值判断
                if w > 69 and h > 79:
                    msg = Bool()
                    msg.data = True
                    self.cone_pub.publish(msg)
                    self.get_logger().info("Cone Detected!", throttle_duration_sec=1.0)

            elif class_name == "stop sign":
                if w > 90 and h > 90:
                    msg = Bool()
                    msg.data = True
                    self.stop_signal_pub.publish(msg)
                    self.get_logger().info("Stop Sign Detected!", throttle_duration_sec=1.0)

            elif class_name == "person":
                if w > 50 and h > 150:
                    msg = Bool()
                    msg.data = True
                    self.human_pub.publish(msg)
                    self.get_logger().info("Human Detected!", throttle_duration_sec=1.0)

def main(args=None):
    rclpy.init(args=args)
    node = UltralyticsYoloNode()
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