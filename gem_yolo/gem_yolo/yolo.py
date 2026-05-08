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
from rclpy.qos import qos_profile_sensor_data # 图像专用 QoS

# YOLO 与 路径工具
from ultralytics import YOLO
from ament_index_python.packages import get_package_share_directory

class UltralyticsYoloNode(Node):
    def __init__(self):
        super().__init__('ultralytics_yolo_node')

        # 1. 初始化硬件
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f"Running YOLO model on device: {self.device}")

        # 2. 动态定位权重文件
        try:
            package_share_dir = get_package_share_directory('gem_yolo')
            model_path = os.path.join(package_share_dir, 'weight', 'yolov8m.pt')
            self.model = YOLO(model_path)
            self.get_logger().info(f"Model loaded: {model_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            raise e

        self.bridge = CvBridge()

        # 3. 创建发布者
        self.det_image_pub = self.create_publisher(Image, "/ultralytics_yolo/detection/image", 5)
        self.stop_signal_pub = self.create_publisher(Bool, "/ultralytics_yolo/stop_sign_detection/detected", 5)
        self.human_pub = self.create_publisher(Bool, "/ultralytics_yolo/human_detection/detected", 5)

        # 4. 创建订阅者 (使用 SensorData QoS 优化接收)
        # 注意：此处使用 Gazebo 仿真常用的 /front_single_camera/image_raw
        self.create_subscription(
            Image, 
            "/front_single_camera/image_raw", 
            self.image_callback, 
            qos_profile_sensor_data)

        self.get_logger().info("Ultralytics YOLO Node Initialized.")

    def image_callback(self, data):
        try:
            # 替换 ros_numpy，使用 cv_bridge
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error: {e}")
            return

        # 执行推理
        # verbose=False 避免终端被 YOLO 每一帧的日志刷屏
        det_result = self.model(cv_image, verbose=False)

        # 只有在有人看图时才发布标注图，节省带宽和计算
        if self.det_image_pub.get_subscription_count() > 0:
            det_annotated = det_result[0].plot(show=False)
            out_msg = self.bridge.cv2_to_imgmsg(det_annotated, encoding="bgr8")
            out_msg.header = data.header # 保持时间戳一致
            self.det_image_pub.publish(out_msg)

        # 逻辑判定
        for box in det_result[0].boxes:
            class_id = int(box.cls.cpu().numpy()[0])
            class_name = self.model.names[class_id]
            
            if class_name == "stop sign":
                xyxy = box.xyxy.cpu().numpy()[0]
                w = xyxy[2] - xyxy[0]
                h = xyxy[3] - xyxy[1]
                
                # 打印调试信息（建议增加频率限制）
                # self.get_logger().info(f"Stop sign size: {w:.1f}x{h:.1f}", throttle_duration_sec=1.0)

                if w > 30 and h > 30:
                    self.stop_signal_pub.publish(Bool(data=True))
                    self.get_logger().info("Stop Sign Detected!", throttle_duration_sec=1.0)

            elif class_name == "person":
                self.human_pub.publish(Bool(data=True))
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