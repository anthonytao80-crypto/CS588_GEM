#!/usr/bin/env python3

import time
import math
import numpy as np
import cv2

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Bool
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data # 用于优化传感器数据传输

# 包内算法引用 (注意必须带上包名 gem_lane_detection)
from gem_lane_detection.line_fit_gazebo import line_fit, bird_fit, final_viz
from gem_lane_detection.Line import Line
from skimage import morphology

class LaneNetDetector(Node):
    def __init__(self):
        super().__init__('lanenet_detector_node')

        self.bridge = CvBridge()
        
        # [关键修改] 使用 SensorData QoS 订阅图像，减少延迟
        self.sub_image = self.create_subscription(
            Image, 
            '/front_single_camera/image_raw', 
            self.img_callback, 
            qos_profile_sensor_data)

        # 定义发布者
        self.pub_image = self.create_publisher(Image, "lane_detection/annotate", 1)
        self.pub_bird = self.create_publisher(Image, "lane_detection/birdseye", 1)
        self.pub_combine_thresh = self.create_publisher(Image, "lane_detection/combine_thresh", 1)
        self.pub_waypoints = self.create_publisher(Float32MultiArray, 'lane_detection/waypoints', 1)

        # 订阅检测信号
        self.create_subscription(Bool, '/ultralytics_yolo/human_detection/detected', self.yolo_human_callback, 10)
        self.create_subscription(Bool, '/ultralytics_yolo/stop_sign_detection/detected', self.yolo_stopsign_callback, 10)

        self.detect_human    = False
        self.detect_stopsign = False
        self.lane_records    = [0, 0]
        self.timer_start_detour = 0.0

        self.left_line = Line(n=5)
        self.right_line = Line(n=5)
        self.detected = False
        self.hist = True

        self.get_logger().info("ROS 2 LaneNet Detector Initialized.")

    def yolo_human_callback(self, msg):
        self.detect_human = msg.data

    def yolo_stopsign_callback(self, msg):
        self.detect_stopsign = msg.data

    def img_callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return

        raw_img = cv_image.copy()

        # 裁剪感兴趣区域 (ROI)
        rows, cols, _ = raw_img.shape
        y_clip = int(rows // 2)
        raw_img[:y_clip, :] = [60, 60, 60] # 涂黑上半部分减少干扰

        # 核心检测逻辑
        mask_image, bird_image, waypoints = self.detection(raw_img)

        if mask_image is not None and bird_image is not None:
            # 转换为 ROS 2 消息
            out_img_msg = self.bridge.cv2_to_imgmsg(mask_image, 'bgr8')
            out_bird_msg = self.bridge.cv2_to_imgmsg(bird_image, 'bgr8')
            
            # 保持 Header 同步
            out_img_msg.header = data.header
            out_bird_msg.header = data.header

            self.pub_image.publish(out_img_msg)
            self.pub_bird.publish(out_bird_msg)

            # 发布路点
            wp_msg = Float32MultiArray()
            # 将 [(x1,y1), (x2,y2)...] 打平为 [x1, y1, x2, y2...]
            wp_msg.data = [float(val) for point in waypoints for val in point]
            self.pub_waypoints.publish(wp_msg)

    def gradient_thresh(self, img, thresh_min=100, thresh_max=300):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10,10))
        gray = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_output = cv2.Canny(blur, thresh_min, thresh_max)
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(binary_output, kernel, iterations=1)

    def color_thresh(self, img):
        hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
        L = hls[:,:,1]
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10,10))
        hls[:,:,1] = clahe.apply(L)

        h_thresh_y = (15, 35)
        l_thresh_w = (175, 255)
        yellow_mask = cv2.inRange(hls[:,:,0], h_thresh_y[0], h_thresh_y[1])
        white_mask = cv2.inRange(hls[:,:,1], l_thresh_w[0], l_thresh_w[1])
        return cv2.bitwise_or(yellow_mask, white_mask)

    def combinedBinaryImage(self, img):
        SobelMono8 = self.gradient_thresh(img)
        ColorMono8 = self.color_thresh(img)
        
        binaryImage = np.zeros_like(SobelMono8)
        binaryImage[(ColorMono8 > 0) & (SobelMono8 > 0)] = 1
        
        # 移除噪声
        return morphology.remove_small_objects(binaryImage.astype('bool'), min_size=200, connectivity=2)

    def perspective_transform(self, img):
        img_uint8 = np.uint8(img * 255)
        rows, cols = img_uint8.shape
        
        # Gazebo 5m x 4m 投影点
        src = np.float32([[227, 312], [411, 312], [0, 480], [640, 480]])
        dst = np.float32([[0, 0], [cols, 0], [0, rows], [cols, rows]])

        M = cv2.getPerspectiveTransform(src, dst)
        Minv = np.linalg.inv(M)
        warped_img = cv2.warpPerspective(img_uint8, M, (cols, rows)) > 0
        return warped_img, M, Minv

    def detection(self, img):
        binary_img = self.combinedBinaryImage(img)
        img_birdeye, M, Minv = self.perspective_transform(binary_img)

        # 拟合逻辑
        ret = line_fit(img_birdeye)
        
        if ret is not None:
            left_fit = ret['left_fit']
            right_fit = ret['right_fit']
            self.detected = True
            
            bird_fit_img = bird_fit(img_birdeye, ret)
            combine_fit_img, waypoints, self.lane_records = final_viz(
                img, left_fit, right_fit, Minv, self.detect_stopsign, self.lane_records)
            
            # 处理绕行/变道状态机
            now_sec = self.get_clock().now().nanoseconds / 1e9
            if self.lane_records == [1, 1]:
                self.lane_records = [2, 2]
                self.timer_start_detour = now_sec
                self.get_logger().info("Finish lane change")
            elif self.lane_records == [2, 2]:
                if (now_sec - self.timer_start_detour) > 20:
                    self.lane_records = [3, 3]
                    self.get_logger().info("Return to normal lane")
            elif self.lane_records == [4, 4]:
                self.lane_records = [0, 0]
                self.detect_stopsign = False
                self.get_logger().info("Finish detour")
            
            return combine_fit_img, bird_fit_img, waypoints
        else:
            self.detected = False
            return None, None, []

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