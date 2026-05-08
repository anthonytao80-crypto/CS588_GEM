#!/usr/bin/env python3

#================================================================
# File name: gem_sensor_info.py                                                                  
# Description: show sensor info in Rviz (ROS 2 Version)                                                              
#================================================================

# Python Headers
import math
import numpy as np

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, Imu
from std_msgs.msg import ColorRGBA

# 💡 注意：ROS 2 中通常使用 jsk_rviz_plugins 的 ROS2 移植版 
# 如果你遇到了包找不到的错误，请考虑安装或替换为 rviz_2d_overlay_msgs
from jsk_rviz_plugins.msg import OverlayText

# Gazebo Headers (ROS 2 使用 GetEntityState)
from gazebo_msgs.srv import GetEntityState

def euler_from_quaternion(x, y, z, w):
    """
    轻量级四元数转欧拉角函数，替代被 ROS 2 废弃的 tf.transformations
    """
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch = math.asin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)

    return roll, pitch, yaw


class GEMOverlay(Node):

    def __init__(self):
        super().__init__('gem_sensor_info')
          
        self.sensor_info_pub = self.create_publisher(OverlayText, "/gem/sensor_info", 1)
        self.gps_sub         = self.create_subscription(NavSatFix, "/gps/fix", self.gps_callback, 10)
        self.imu_sub         = self.create_subscription(Imu, "/imu", self.imu_callback, 10)

        # 初始化 Gazebo 服务客户端
        self.gazebo_client   = self.create_client(GetEntityState, '/gazebo/get_entity_state')

        self.sensor_overlaytext = self.init_sensor_overlaytext()

        self.lat         = 0.0
        self.lon         = 0.0
        self.alt         = 0.0
        self.imu_yaw     = 0.0

        self.x          = 0.0
        self.y          = 0.0
        self.x_dot      = 0.0
        self.y_dot      = 0.0
        self.gazebo_yaw = 0.0

        # 使用定时器替代 while 循环 (10Hz)
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info("GEM Sensor Info Overlay Node Started.")


    def gps_callback(self, msg):
        self.lat = round(msg.latitude, 6)
        self.lon = round(msg.longitude, 6)
        self.alt = round(msg.altitude, 6)


    def imu_callback(self, msg):
        q = msg.orientation
        _, _, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        self.imu_yaw = round(yaw, 6)   


    def timer_callback(self):
        # 检查服务是否就绪
        if not self.gazebo_client.wait_for_service(timeout_sec=0.1):
            return

        # 异步请求 Gazebo 获取模型真实状态
        request = GetEntityState.Request()
        request.name = 'gem' 
        
        future = self.gazebo_client.call_async(request)
        # 绑定服务响应回调
        future.add_done_callback(self.gazebo_response_callback)


    def gazebo_response_callback(self, future):
        try:
            response = future.result()
            if response.success:
                # 解析返回值
                self.x = round(response.state.pose.position.x, 3)
                self.y = round(response.state.pose.position.y, 3)

                q = response.state.pose.orientation
                _, _, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
                self.gazebo_yaw = round(yaw, 3)

                self.x_dot = round(response.state.twist.linear.x, 3)
                self.y_dot = round(response.state.twist.linear.y, 3)

                f_vel = round(np.sqrt(self.x_dot**2 + self.y_dot**2), 3)

                # 更新文本
                sensor_text = f"""----------------------
Sensor (Measurement):
Lat = {self.lat}
Lon = {self.lon}
Alt = {self.alt}
Yaw = {self.imu_yaw}
----------------------
Gazebo (Ground Truth):
X_pos = {self.x}
Y_pos = {self.y}
X_dot = {self.x_dot}
Y_dot = {self.y_dot}
F_vel = {f_vel}
Yaw   = {self.gazebo_yaw}
----------------------"""
                self.sensor_overlaytext.text = sensor_text
                self.sensor_info_pub.publish(self.sensor_overlaytext)

        except Exception as e:
            self.get_logger().error(f"Gazebo Service call failed: {e}")


    def init_sensor_overlaytext(self):
        text            = OverlayText()
        text.width      = 230
        text.height     = 290
        text.left       = 10
        text.top        = 10
        text.text_size  = 12
        text.line_width = 2
        text.font       = "DejaVu Sans Mono"
        text.text       = "Waiting for Gazebo..."
        text.fg_color   = ColorRGBA(r=25 / 255.0, g=1.0, b=240.0 / 255.0, a=1.0)
        text.bg_color   = ColorRGBA(r=0.0, g=0.0, b=0.0, a=0.2)
        return text


def main(args=None):
    rclpy.init(args=args)
    node = GEMOverlay()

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