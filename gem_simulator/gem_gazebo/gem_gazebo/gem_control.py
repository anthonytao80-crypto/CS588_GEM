#!/usr/bin/env python3

#================================================================
# File name: gem_control.py                                                                  
# Description: take care of GEM control in Gazebo (ROS 2 Version)                                                             
#================================================================

import math
import numpy as np
import threading

import rclpy
from rclpy.node import Node

from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from ackermann_msgs.msg import AckermannDrive
from std_msgs.msg import Float64

PI = 3.141592653589739


def get_steer_angle(phi):
    if phi >= 0.0:
        return (PI / 2) - phi
    return (-PI / 2) - phi


class GEMController(Node):

    def __init__(self):
        # 允许接收来自 YAML 的未显式声明的参数
        super().__init__('gem_ackermann_controller', 
                         allow_undeclared_parameters=True, 
                         automatically_declare_parameters_from_overrides=True)

        self.right_rear_link = None

        # 获取前轮和后轮参数 (注意在 ROS2 中，嵌套参数使用 '.' 替代 '/')
        (self.left_steer_link, left_steer_controller, left_front_wheel_controller, self.left_front_inv_circ) = \
            self.get_front_wheel_params("left_front_wheel.")

        (self.right_steer_link, right_steer_controller, right_front_wheel_controller, self.right_front_inv_circ) = \
            self.get_front_wheel_params("right_front_wheel.")

        (self.left_rear_link, left_rear_wheel_controller, self.left_rear_inv_circ) =  \
            self.get_rear_wheel_params("left_rear_wheel.")

        (self.right_rear_link, right_rear_wheel_controller, self.right_rear_inv_circ) =  \
            self.get_rear_wheel_params("right_rear_wheel.")

        self.cmd_timeout = self.get_parameter("cmd_timeout").get_parameter_value().double_value
        self.pub_freq = self.get_parameter_or("publishing_frequency", 30.0)

        self.last_cmd_time = self.get_time_sec()

        # 初始化 TF2 Buffer 和 Listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 控制状态变量
        self.ackermann_cmd_lock = threading.Lock()

        self.steer_ang             = 0.0   
        self.steer_ang_vel         = 0.0   
        self.speed                 = 0.0
        self.accel                 = 0.0   
        self.last_steer_ang        = 0.0   
        self.theta_left            = 0.0   
        self.theta_left_old        = 0.0
        self.theta_right           = 0.0
        self.theta_right_old       = 0.0   
        self.last_speed            = 0.0
        self.last_accel_limit      = 0.0   
        self.left_front_ang_vel    = 0.0
        self.right_front_ang_vel   = 0.0
        self.left_rear_ang_vel     = 0.0
        self.right_rear_ang_vel    = 0.0

        # ROS 2 Publishers
        self.left_steer_pub        = self.create_publisher(Float64, left_steer_controller + "/command", 1)
        self.right_steer_pub       = self.create_publisher(Float64, right_steer_controller + "/command", 1)
        self.left_front_wheel_pub  = self.create_publisher(Float64, left_front_wheel_controller + "/command", 1)
        self.right_front_wheel_pub = self.create_publisher(Float64, right_front_wheel_controller + "/command", 1)
        self.left_rear_wheel_pub   = self.create_publisher(Float64, left_rear_wheel_controller + "/command", 1)
        self.right_rear_wheel_pub  = self.create_publisher(Float64, right_rear_wheel_controller + "/command", 1)
        
        # ROS 2 Subscriber
        self.gem_ackermann_sub     = self.create_subscription(AckermannDrive, "ackermann_cmd", self.ackermann_callback, 1)

        # 状态机：等待 TF 树建立
        self.is_initialized = False
        self.last_time = self.get_time_sec()
        
        # 使用 Timer 替代 rospy.sleep 的 while 循环
        self.timer = self.create_timer(1.0 / self.pub_freq, self.control_loop)
        self.get_logger().info("Waiting for TF transforms to initialize parameters...")

    #def get_parameter_or(self, name, default):
    #    if self.has_parameter(name):
    #        return self.get_parameter(name).value
    #    return default
    # 修改后：
    def get_custom_parameter(self, name, default):
        if self.has_parameter(name):
            return self.get_parameter(name).value
        return default

    def get_time_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def get_front_wheel_params(self, prefix):
        steer_link = self.get_parameter(prefix + "steering_link_name").value
        steer_controller = self.get_parameter(prefix + "steering_controller_name").value
        wheel_controller = self.get_parameter(prefix + "axle_controller_name").value
        diameter = float(self.get_parameter(prefix + "diameter").value)
        return steer_link, steer_controller, wheel_controller, 1 / (PI * diameter)

    def get_rear_wheel_params(self, prefix):
        link = self.get_parameter(prefix + "link_name").value
        wheel_controller = self.get_parameter(prefix + "axle_controller_name").value
        diameter = float(self.get_parameter(prefix + "diameter").value)
        return link, wheel_controller, 1 / (PI * diameter)

    def get_link_position(self, target_frame, source_frame):
        try:
            # 尝试获取坐标变换
            t = self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time())
            return np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
        except TransformException as ex:
            return None

    def ackermann_callback(self, ackermann_cmd):
        self.last_cmd_time = self.get_time_sec()
        with self.ackermann_cmd_lock:
            self.steer_ang = ackermann_cmd.steering_angle
            self.steer_ang_vel = ackermann_cmd.steering_angle_velocity
            self.speed = ackermann_cmd.speed
            self.accel = ackermann_cmd.acceleration

    def control_loop(self):
        t = self.get_time_sec()

        # 初始化阶段：确保能获取到车辆物理尺寸 TF
        if not self.is_initialized:
            ls = self.get_link_position(self.right_rear_link, self.left_steer_link)
            rs = self.get_link_position(self.right_rear_link, self.right_steer_link)
            lrw = self.get_link_position(self.right_rear_link, self.left_rear_link)
            rrw = np.array([0.0, 0.0, 0.0]) # 自己到自己的变换为 0

            if ls is not None and rs is not None and lrw is not None:
                self.steer_joint_dist_div_2 = np.linalg.norm(ls - rs) / 2.0
                self.wheelbase = np.linalg.norm((ls + rs) / 2.0 - (lrw + rrw) / 2.0)
                self.wheelbase_inv = 1 / (self.wheelbase * 1.0)
                self.wheelbase_sqr = self.wheelbase ** 2
                
                self.is_initialized = True
                self.last_time = t
                self.get_logger().info("TF Initialized! GEM Controller is now running.")
            else:
                return # 继续等待下一次 timer 回调
        
        # 正常控制循环阶段
        delta_t = t - self.last_time
        self.last_time = t

        if (self.cmd_timeout > 0.0 and (t - self.last_cmd_time > self.cmd_timeout)):
            steer_ang_changed, center_y = self.control_steering(self.last_steer_ang, 0.0, 0.001)
            self.control_wheels(0.0, 0.0, 0.0, steer_ang_changed, center_y)

        elif delta_t > 0.0:
            with self.ackermann_cmd_lock:
                steer_ang     = self.steer_ang
                steer_ang_vel = self.steer_ang_vel
                speed         = self.speed
                accel         = self.accel

            steer_ang_changed, center_y = self.control_steering(steer_ang, steer_ang_vel, delta_t)
            self.control_wheels(speed, accel, delta_t, steer_ang_changed, center_y)

        # 发布控制命令
        self.left_steer_pub.publish(Float64(data=self.theta_left))
        self.right_steer_pub.publish(Float64(data=self.theta_right))

        if self.left_front_wheel_pub:
            self.left_front_wheel_pub.publish(Float64(data=self.left_front_ang_vel))

        if self.right_front_wheel_pub:
            self.right_front_wheel_pub.publish(Float64(data=self.right_front_ang_vel))

        if self.left_rear_wheel_pub:
            self.left_rear_wheel_pub.publish(Float64(data=self.left_rear_ang_vel))

        if self.right_rear_wheel_pub:
            self.right_rear_wheel_pub.publish(Float64(data=self.right_rear_ang_vel))

    def control_steering(self, steer_ang, steer_ang_vel_limit, delta_t):
        if steer_ang_vel_limit > 0.0:
            ang_vel = (steer_ang - self.last_steer_ang) / delta_t
            ang_vel = max(-steer_ang_vel_limit, min(ang_vel, steer_ang_vel_limit))
            theta = self.last_steer_ang + ang_vel * delta_t
        else:
            theta = steer_ang

        center_y = self.wheelbase * math.tan((PI/2)-theta)
        steer_ang_changed = theta != self.last_steer_ang

        if steer_ang_changed:
            self.last_steer_ang = theta
            self.theta_left = get_steer_angle(math.atan(self.wheelbase_inv * (center_y - self.steer_joint_dist_div_2)))
            self.theta_right = get_steer_angle(math.atan(self.wheelbase_inv * (center_y + self.steer_joint_dist_div_2)))

        return steer_ang_changed, center_y

    def control_wheels(self, speed, accel_limit, delta_t, steer_ang_changed, center_y):
        if accel_limit > 0.0:
            self.last_accel_limit = accel_limit
            accel = (speed - self.last_speed) / delta_t
            accel = max(-accel_limit, min(accel, accel_limit))
            veh_speed = self.last_speed + accel * delta_t
        else:
            self.last_accel_limit = accel_limit
            veh_speed = speed

        if veh_speed != self.last_speed or steer_ang_changed:
            self.last_speed = veh_speed
            left_dist = center_y - self.steer_joint_dist_div_2
            right_dist = center_y + self.steer_joint_dist_div_2
            gain = (2 * PI) * veh_speed / abs(center_y) 
            r = math.sqrt(left_dist ** 2 + self.wheelbase_sqr)
            self.left_front_ang_vel = gain * r * self.left_front_inv_circ
            r = math.sqrt(right_dist ** 2 + self.wheelbase_sqr)
            self.right_front_ang_vel = gain * r * self.right_front_inv_circ
            gain = (2 * PI) * veh_speed / center_y
            self.left_rear_ang_vel = gain * left_dist * self.left_rear_inv_circ
            self.right_rear_ang_vel = gain * right_dist * self.right_rear_inv_circ

def main(args=None):
    rclpy.init(args=args)
    controller = GEMController()
    
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()