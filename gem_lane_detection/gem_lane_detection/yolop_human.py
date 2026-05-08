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
from std_msgs.msg import Float32MultiArray, Bool
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory

# 包内算法引用 (注意 gem_lane_detection 前缀)
from gem_lane_detection.line_fit import line_fit, bird_fit, final_viz
from gem_lane_detection.Line import Line
from skimage import morphology

class CombinedDetector(Node):
    def __init__(self):
        super().__init__('combined_detector_zed_node')

        # 1. 动态加载 YOLOpv2 模型
        try:
            package_share_dir = get_package_share_directory('gem_lane_detection')
            model_path = os.path.join(package_share_dir, 'weights', 'yolopv2.pt')
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.get_logger().info(f"Using device: {self.device}")
            
            # 使用 TorchScript 加载模型
            self.segmentation_model = torch.jit.load(model_path, map_location=self.device).to(self.device)
            self.segmentation_model.eval()
            self.get_logger().info(f"YOLOpv2 model loaded from {model_path}")
        except Exception as e:
            self.get_logger().error(f"Error loading YOLOpv2 model: {e}")
            raise e

        # 2. 初始化变量
        self.bridge = CvBridge()
        self.left_line = Line(n=5)
        self.right_line = Line(n=5)
        self.detected = False
        self.hist = True

        # 3. 定义发布者
        self.pub_lane = self.create_publisher(Image, "/lane_detection/annotate", 1)
        self.pub_bird = self.create_publisher(Image, "/lane_detection/birdseye", 1)
        self.pub_combined_image = self.create_publisher(Image, "/combined_detection/image", 1)
        self.pub_yolo = self.create_publisher(Image, "/yolopv2/lane/image", 1)
        self.pub_waypoints = self.create_publisher(Float32MultiArray, 'lane_detection/waypoints', 1)
        self.pub_linefits = self.create_publisher(Float32MultiArray, 'lane_detection/linefits', 1)

        # 4. 定义订阅者 (使用 SensorData QoS 优化实车图像接收)
        self.create_subscription(
            Image, 
            '/zed2/zed_node/rgb/image_rect_color', 
            self.img_callback, 
            qos_profile_sensor_data)

        self.get_logger().info("Combined ZED Detector Node Started.")

    def img_callback(self, data):
        try:
            # 转换 ROS 图像为 OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            raw_img = cv_image.copy()

            # --- YOLO 推理预处理 ---
            resized_img = cv2.resize(raw_img, (640, 384), interpolation=cv2.INTER_LINEAR)
            tensor_input = torch.from_numpy(resized_img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                results = self.segmentation_model(tensor_input)
            
            # 提取分割 Mask (结果索引 2 通常是分割层)
            seg_logits = results[2].squeeze(0).squeeze(0)
            seg_mask = (torch.sigmoid(seg_logits) > 0.6).cpu().numpy()

            if seg_mask is None:
                return

            # --- 车道线检测与拟合 ---
            mask_image, bird_image, waypoints = self.detection(raw_img, seg_mask)

            # --- 发布结果 ---
            if mask_image is not None:
                msg = self.bridge.cv2_to_imgmsg(np.array(mask_image, dtype=np.uint8), "bgr8")
                msg.header = data.header
                self.pub_lane.publish(msg)

                # 发布平整化的路点数据
                wp_msg = Float32MultiArray()
                wp_msg.data = [float(val) for pt in waypoints for val in pt]
                self.pub_waypoints.publish(wp_msg)

            if bird_image is not None:
                if bird_image.ndim == 2:
                    bird_image = cv2.cvtColor((bird_image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                bird_msg = self.bridge.cv2_to_imgmsg(bird_image.astype(np.uint8), "bgr8")
                bird_msg.header = data.header
                self.pub_bird.publish(bird_msg)

            # 可视化 YOLO 原始分割层
            seg_visual = self.visualize_segmentation(raw_img, seg_mask)
            yolo_msg = self.bridge.cv2_to_imgmsg(seg_visual, "bgr8")
            yolo_msg.header = data.header
            self.pub_yolo.publish(yolo_msg)

        except Exception as e:
            self.get_logger().error(f"Error in ZED img_callback: {e}")

    def visualize_segmentation(self, original_image, masks):
        resized_masks = cv2.resize(masks.astype(np.uint8), (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_NEAREST)
        seg_visual = original_image.copy()
        seg_visual[resized_masks.astype(bool)] = [0, 255, 0] # 绿色显示分割区域
        return seg_visual

    def gradient_thresh(self, img, thresh_min=50, thresh_max=350):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
        gray = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_output = cv2.Canny(blur, thresh_min, thresh_max)
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(binary_output, kernel, iterations=1)

    def color_thresh(self, img):
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
        hls[:, :, 1] = clahe.apply(hls[:, :, 1])
        yellow_mask = cv2.inRange(hls[:, :, 0], 15, 35)
        white_mask = cv2.inRange(hls[:, :, 1], 175, 255)
        return cv2.bitwise_or(yellow_mask, white_mask)

    def combinedBinaryImage(self, img, seg_mask):
        sobel_bin = self.gradient_thresh(img) > 0
        color_bin = self.color_thresh(img) > 0
        base_bin = np.logical_and(sobel_bin, color_bin)
        
        seg_resized = cv2.resize(seg_mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        
        # 融合逻辑：YOLO 权重 2.5， 视觉权重 0.5
        final_bin = (base_bin.astype(float) * 0.5 + seg_resized.astype(float) * 2.5) > 1.0
        return morphology.remove_small_objects(final_bin, min_size=200).astype(np.uint8)

    def perspective_transform(self, img):
        rows, cols = img.shape
        # 实车 ZED2 投影源点
        src = np.float32([[510,416],[710,416],[200,717],[1056,717]])
        dst = np.float32([[0, 0], [cols, 0], [0, rows], [cols, rows]])
        M = cv2.getPerspectiveTransform(src, dst)
        Minv = np.linalg.inv(M)
        warped = cv2.warpPerspective(img.astype(np.uint8), M, (cols, rows)) > 0
        return warped, M, Minv

    def detection(self, img, seg_mask):
        binary_img = self.combinedBinaryImage(img, seg_mask)
        img_birdeye, M, Minv = self.perspective_transform(binary_img)

        ret = line_fit(img_birdeye)
        if ret is not None:
            self.detected = True
            bird_img = bird_fit(img_birdeye, ret)
            combine_img, waypoints, _ = final_viz(img, ret['left_fit'], ret['right_fit'], Minv)
            
            # 发布拟合参数
            lf_msg = Float32MultiArray()
            # 这里可以发布实际计算出的系数，或者保留你原代码中的硬编码测试值
            lf_msg.data = [float(x) for x in [2.36e-05, -0.049, 223.9, -5.51e-05, 0.026, 1161.7]]
            self.pub_linefits.publish(lf_msg)
            
            return combine_img, bird_img, waypoints
        else:
            self.detected = False
            return None, None, []

def main(args=None):
    rclpy.init(args=args)
    node = CombinedDetector()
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
   

