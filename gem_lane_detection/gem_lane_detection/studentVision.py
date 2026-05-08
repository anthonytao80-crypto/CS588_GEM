#!/usr/bin/env python3

import time
import math
import numpy as np
import cv2

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data # 图像传输必备 QoS

# 包内算法引用 (注意必须带上包名 gem_lane_detection)
from gem_lane_detection.line_fit import line_fit, bird_fit, final_viz
from gem_lane_detection.Line import Line
from skimage import morphology

class LaneNetDetector(Node):
    def __init__(self):
        super().__init__('lanenet_detector_node')

        self.bridge = CvBridge()
        
        # [关键修改] 使用 SensorData QoS 订阅 ZED2 图像话题，确保低延迟
        self.sub_image = self.create_subscription(
            Image, 
            '/zed2/zed_node/rgb/image_rect_color', 
            self.img_callback, 
            qos_profile_sensor_data)

        # 定义发布者
        self.pub_image = self.create_publisher(Image, "lane_detection/annotate", 1)
        self.pub_bird = self.create_publisher(Image, "lane_detection/birdseye", 1)
        self.pub_combine_thresh = self.create_publisher(Image, "lane_detection/combine_thresh", 1)

        self.left_line = Line(n=5)
        self.right_line = Line(n=5)
        self.detected = False
        self.hist = True

        self.get_logger().info("ROS 2 ZED LaneNet Detector Initialized.")

    def img_callback(self, data):
        try:
            # 将 ROS 图像转换为 OpenCV 格式
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return

        raw_img = cv_image.copy()

        # 裁剪感兴趣区域 (ROI)，涂黑非车道区域以减少计算压力
        rows, cols, _ = raw_img.shape
        x_clip = int(cols // 5)
        y_clip = int(rows // 2)

        raw_img[:y_clip, :] = [60, 60, 60]
        raw_img[:, :x_clip] = [60, 60, 60]
        raw_img[:, 4*x_clip:] = [60, 60, 60]

        # 执行核心检测逻辑
        mask_image, bird_image = self.detection(raw_img)

        if mask_image is not None and bird_image is not None:
            # 转换回 ROS 2 消息并发布
            out_img_msg = self.bridge.cv2_to_imgmsg(mask_image, 'bgr8')
            out_bird_msg = self.bridge.cv2_to_imgmsg(bird_image, 'bgr8')
            
            # 保持 Header 同步（关键，用于 TF 坐标同步）
            out_img_msg.header = data.header
            out_bird_msg.header = data.header

            self.pub_image.publish(out_img_msg)
            self.pub_bird.publish(out_bird_msg)

        # 发布二值化调试图像
        combine_image = self.combinedBinaryImage(raw_img)
        combine_image_uint8 = (combine_image * 255).astype(np.uint8)
        if combine_image_uint8 is not None:
            debug_msg = self.bridge.cv2_to_imgmsg(combine_image_uint8, 'mono8')
            debug_msg.header = data.header
            self.pub_combine_thresh.publish(debug_msg)

    def gradient_thresh(self, img, thresh_min=100, thresh_max=300):
        """Canny 边缘检测"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10,10))
        gray = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_output = cv2.Canny(blur, thresh_min, thresh_max)
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(binary_output, kernel, iterations=1)

    def color_thresh(self, img):
        """HLS 颜色过滤（针对黄线和白线）"""
        hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
        L = hls[:,:,1]
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10,10))
        hls[:,:,1] = clahe.apply(L)

        yellow_mask = cv2.inRange(hls[:,:,0], 15, 35)
        white_mask = cv2.inRange(hls[:,:,1], 175, 255)
        return cv2.bitwise_or(yellow_mask, white_mask)

    def combinedBinaryImage(self, img):
        """结合颜色和边缘特征"""
        SobelMono = self.gradient_thresh(img)
        ColorMono = self.color_thresh(img)
        
        binaryImage = np.zeros_like(SobelMono)
        binaryImage[(ColorMono > 0) & (SobelMono > 0)] = 1
        
        # 降噪：移除过小的目标
        return morphology.remove_small_objects(binaryImage.astype('bool'), min_size=200, connectivity=2)

    def perspective_transform(self, img):
        """鸟瞰图变换"""
        img_uint8 = np.uint8(img * 255)
        rows, cols = img_uint8.shape
        
        # 定义 ZED2 实车的投影源点
        src = np.float32([[410, 516], [810, 516], [200, 717], [1056, 717]])
        dst = np.float32([[0, 0], [cols, 0], [0, rows], [cols, rows]])

        M = cv2.getPerspectiveTransform(src, dst)
        Minv = np.linalg.inv(M)
        warped_img = cv2.warpPerspective(img_uint8, M, (cols, rows)) > 0
        return warped_img, M, Minv

    def detection(self, img):
        """全流程检测任务"""
        binary_img = self.combinedBinaryImage(img)
        img_birdeye, M, Minv = self.perspective_transform(binary_img)

        # 拟合逻辑
        ret = line_fit(img_birdeye)
        
        if ret is not None:
            left_fit = ret['left_fit']
            right_fit = ret['right_fit']
            self.detected = True
            
            # 生成可视化结果图像
            bird_fit_img = bird_fit(img_birdeye, ret)
            # 注意：这里 final_viz 只需要返回图像，实车版本暂不带路点处理
            combine_fit_img, _, _ = final_viz(img, left_fit, right_fit, Minv)
            
            return combine_fit_img, bird_fit_img
        else:
            self.detected = False
            return None, None

def main(args=None):
    rclpy.init(args=args)
    detector = LaneNetDetector()
    try:
        rclpy.spin(detector)
    except KeyboardInterrupt:
        pass
    finally:
        detector.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()