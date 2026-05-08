#!/usr/bin/env python3

import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge # [关键修改] 使用 cv_bridge 替代 ros_numpy
from ultralytics import YOLO

# 用于动态获取包路径
from ament_index_python.packages import get_package_share_directory

class YoloNode(Node):
    def __init__(self):
        super().__init__('ultralytics_yolo_node')
        
        # 初始化 CvBridge 工具
        self.bridge = CvBridge()

        # [关键修改] 动态获取权重文件的绝对路径
        pkg_share_dir = get_package_share_directory('gem_yolo')
        det_weight_path = os.path.join(pkg_share_dir, 'weights', 'yolov8m.pt')
        seg_weight_path = os.path.join(pkg_share_dir, 'weights', 'yolov8m-seg.pt')

        self.get_logger().info("正在加载 YOLOv8 模型...")
        # 如果你不需要在终端看到 YOLO 疯狂刷屏输出，可以加上 verbose=False
        self.detection_model = YOLO(det_weight_path)
        self.segmentation_model = YOLO(seg_weight_path)
        self.get_logger().info("模型加载完成！")

        # 定义 Publishers
        self.det_image_pub = self.create_publisher(Image, "/ultralytics/detection/image", 5)
        self.seg_image_pub = self.create_publisher(Image, "/ultralytics/segmentation/image", 5)
        # self.classes_pub = self.create_publisher(String, "/ultralytics/detection/classes", 5)

        # 定义 Subscriber
        # 注意：如果你使用的是 ZED2 相机，话题名为 "/zed2/zed_node/rgb/image_rect_color"
        self.create_subscription(Image, "/zed2/zed_node/rgb/image_rect_color", self.image_callback, 5)
        # self.create_subscription(Image, "/front_single_camera/image_raw", self.image_callback, 5)


    def image_callback(self, msg):
        """Callback function to process image and publish annotated images."""
        try:
            # [关键修改] 将 ROS Image 转换为 OpenCV 格式 (numpy array)
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")
            return

        # 获取订阅者数量：如果没有其他节点在订阅处理后的图像，就不浪费算力去推理
        # get_num_connections() 在 ROS2 中变成了 get_subscription_count()
        if self.det_image_pub.get_subscription_count() > 0:
            det_result = self.detection_model(cv_image, verbose=False)
            det_annotated = det_result[0].plot(show=False)
            
            # [关键修改] 将处理后的图像转回 ROS Image
            det_msg = self.bridge.cv2_to_imgmsg(det_annotated, encoding="rgb8")
            det_msg.header = msg.header # 保持时间戳一致
            self.det_image_pub.publish(det_msg)

        if self.seg_image_pub.get_subscription_count() > 0:
            seg_result = self.segmentation_model(cv_image, verbose=False)
            seg_annotated = seg_result[0].plot(show=False)
            
            # [关键修改] 将处理后的图像转回 ROS Image
            seg_msg = self.bridge.cv2_to_imgmsg(seg_annotated, encoding="rgb8")
            seg_msg.header = msg.header
            self.seg_image_pub.publish(seg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()
    
    try:
        # rclpy.spin 将阻塞并接管回调循环，替代了之前的 while True
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()