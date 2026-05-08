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
from std_msgs.msg import Bool, Float32MultiArray
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data

# 替代 rospkg 的工具
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

class SafeZoneYoloNode(Node):
    def __init__(self):
        super().__init__('safe_zone_yolo_node')

        # 1. 硬件与模型路径初始化
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            pkg_share = get_package_share_directory('gem_yolo')
            # 使用 yolov8m.pt 作为默认权重
            model_path = os.path.join(pkg_share, 'weight', 'yolov8m.pt')
            self.get_logger().info(f"Loading YOLO from: {model_path} on {self.device}")
            self.model = YOLO(model_path)
        except Exception as e:
            self.get_logger().error(f"Model init failed: {e}")
            raise e

        self.bridge = CvBridge()

        # 2. 参数设置 (保持与原代码一致)
        self.STOP_SIGN_HEIGHT = 0.4 
        self.HUMAN_HEIGHT     = 1.7 
        self.CONE_HEIGHT      = 0.6 
        self.FOCAL_LENGTH     = 528  
        self.IMAGE_WIDTH      = 1280
        self.IMAGE_HEIGHT     = 720

        # 3. 状态变量
        self.left_fit = [0.0, 0.0, 0.0]
        self.right_fit = [0.0, 0.0, 0.0]
        self.lane_fits_received = False

        # 4. 创建发布者
        self.det_image_pub = self.create_publisher(Image, "/ultralytics_yolo/detection/image", 5)
        self.stop_signal_pub = self.create_publisher(Bool, "/ultralytics_yolo/stop_sign_detection/detected", 5)
        self.human_pub = self.create_publisher(Bool, "/ultralytics_yolo/human_detection/detected", 5)
        self.cone_pub = self.create_publisher(Bool, "/ultralytics_yolo/cone_detection/detected", 5)

        # 5. 创建订阅者
        self.create_subscription(Image, "/zed2/zed_node/rgb/image_rect_color", self.img_callback, qos_profile_sensor_data)
        self.create_subscription(Float32MultiArray, "/lane_detection/linefits", self.linefits_callback, 10)

        self.get_logger().info("SafeZone YOLO Node Started.")

    def linefits_callback(self, msg):
        """同步车道线拟合系数"""
        if len(msg.data) >= 6:
            self.left_fit = msg.data[:3]
            self.right_fit = msg.data[3:6]
            self.lane_fits_received = True

    def calculate_distance(self, known_height, pixel_height):
        return (known_height * self.FOCAL_LENGTH) / max(pixel_height, 1e-6)

    def is_inside_safe_zone(self, px, py, expand_margin=10):
        """判定点 (px, py) 是否在拟合车道线构成的安全区内"""
        if not self.lane_fits_received:
            return False

        ploty = np.linspace(0, self.IMAGE_HEIGHT - 1, self.IMAGE_HEIGHT)
        
        # 计算车道线 X 坐标
        l_fitx = self.left_fit[0] * ploty**2 + self.left_fit[1] * ploty + self.left_fit[2]
        r_fitx = self.right_fit[0] * ploty**2 + self.right_fit[1] * ploty + self.right_fit[2]

        # 扩展边缘并构建多边形掩码
        pts_left = np.array([np.transpose(np.vstack([l_fitx - expand_margin, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([r_fitx + expand_margin, ploty])))])
        safe_poly = np.hstack((pts_left, pts_right))

        mask = np.zeros((self.IMAGE_HEIGHT, self.IMAGE_WIDTH), dtype=np.uint8)
        cv2.fillPoly(mask, np.int_([safe_poly]), 255)

        # 透视变换处理 (ZED2 标定参考)
        src = np.float32([[610, 216], [630, 216], [200, 717], [1056, 717]])
        dst = np.float32([[0, 0], [self.IMAGE_WIDTH, 0], [0, self.IMAGE_HEIGHT], [self.IMAGE_WIDTH, self.IMAGE_HEIGHT]])
        M = cv2.getPerspectiveTransform(src, dst)
        
        # 变换检测点坐标
        point = np.array([[[px, py]]], dtype=np.float32)
        trans_point = cv2.perspectiveTransform(point, M)[0][0]
        tx, ty = int(trans_point[0]), int(trans_point[1])

        if 0 <= ty < self.IMAGE_HEIGHT and 0 <= tx < self.IMAGE_WIDTH:
            return mask[ty, tx] > 0
        return False

    def img_callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error: {e}")
            return

        # 执行推理
        results = self.model(cv_image, verbose=False)
        det_annotated = results[0].plot(show=False)

        flag_inside = False
        flag_outside = False

        for box in results[0].boxes:
            cls_id = int(box.cls.cpu().numpy()[0])
            name = self.model.names[cls_id]
            xyxy = box.xyxy.cpu().numpy()[0]
            
            w, h = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
            cx, cy = xyxy[0] + w/2, xyxy[1] + h/2

            # 行人判定与安全区逻辑
            if name == "person":
                # 计算行人底部中心点
                feet_x, feet_y = cx, xyxy[3]
                
                inside = self.is_inside_safe_zone(feet_x, feet_y, expand_margin=10)
                
                if inside:
                    flag_inside = True
                    self.human_pub.publish(Bool(data=True))
                    self.get_logger().info("!!! PERSON INSIDE SAFE ZONE !!!", throttle_duration_sec=1.0)
                else:
                    flag_outside = True

            # 停止标志判定
            elif name == "stop sign":
                if w > 90 and h > 90:
                    self.stop_signal_pub.publish(Bool(data=True))
                    self.get_logger().info("Stop Sign Detected!", throttle_duration_sec=1.0)

            # 锥桶判定
            elif name == "cone":
                if w > 69 and h > 79:
                    self.cone_pub.publish(Bool(data=True))

        # 可视化增强
        if flag_inside:
            cv2.putText(det_annotated, "PERSON INSIDE", (240, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)
        elif flag_outside:
            cv2.putText(det_annotated, "PERSON OUTSIDE", (240, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)

        # 发布标注图像
        if self.det_image_pub.get_subscription_count() > 0:
            out_msg = self.bridge.cv2_to_imgmsg(det_annotated, "bgr8")
            out_msg.header = data.header
            self.det_image_pub.publish(out_msg)

def main(args=None):
    rclpy.init(args=args)
    node = SafeZoneYoloNode()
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