#!/usr/bin/env python3

import math
import numpy as np

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

# GEM PACMod Headers (必须使用 pacmod2_msgs)
from pacmod2_msgs.msg import PositionWithSpeed, PacmodCmd, SystemRptFloat, VehicleSpeedRpt

class PredefinedGemController(Node):

    def __init__(self):
        super().__init__('predefined_gem_controller_node')
        
        self.hz = 10.0
        self.L = 1.75  

        self.desired_speed = 0.6  
        self.max_accel = 0.48 

        # 创建 Subscriber
        self.create_subscription(VehicleSpeedRpt, "/pacmod/parsed_tx/vehicle_speed_rpt", self.speed_callback, 10)
        self.speed = 0.0

        self.create_subscription(SystemRptFloat, "/pacmod/parsed_tx/steer_rpt", self.steer_callback, 10)
        self.steer = 0.0 

        # -------------------- PACMod setup --------------------
        self.gem_enable    = False
        self.pacmod_enable = False

        self.create_subscription(Bool, '/pacmod/as_rx/enable', self.pacmod_enable_callback, 10)

        # 创建 Publisher
        self.gear_pub  = self.create_publisher(PacmodCmd, '/pacmod/as_rx/shift_cmd', 1)
        self.brake_pub = self.create_publisher(PacmodCmd, '/pacmod/as_rx/brake_cmd', 1)
        self.accel_pub = self.create_publisher(PacmodCmd, '/pacmod/as_rx/accel_cmd', 1)
        self.turn_pub  = self.create_publisher(PacmodCmd, '/pacmod/as_rx/turn_cmd', 1)
        self.steer_pub = self.create_publisher(PositionWithSpeed, '/pacmod/as_rx/steer_cmd', 1)

        self.gear_cmd = PacmodCmd()
        self.gear_cmd.ui16_cmd = 2 # SHIFT_NEUTRAL

        self.brake_cmd = PacmodCmd()
        self.brake_cmd.enable = False
        self.brake_cmd.clear  = True
        self.brake_cmd.ignore = True

        self.accel_cmd = PacmodCmd()
        self.accel_cmd.enable = False
        self.accel_cmd.clear  = True
        self.accel_cmd.ignore = True

        self.turn_cmd = PacmodCmd()
        self.turn_cmd.ui16_cmd = 1 # None

        self.steer_cmd = PositionWithSpeed()
        self.steer_cmd.angular_position = 0.0 
        self.steer_cmd.angular_velocity_limit = 2.0 

        # 计时器状态
        self.start_time = None

        # 创建定时器循环
        self.timer = self.create_timer(1.0 / self.hz, self.control_loop)
        self.get_logger().info("GEM Predefined Controller Initialized. Waiting for PACMod Enable...")


    def pacmod_enable_callback(self, msg):
        self.pacmod_enable = msg.data

    def speed_callback(self, msg):
        self.speed = round(msg.vehicle_speed, 3) 

    def steer_callback(self, msg):
        self.steer = round(np.degrees(msg.output), 1)

    def front2steer(self, f_angle):
        if(f_angle > 35): f_angle = 35
        if (f_angle < -35): f_angle = -35
        if (f_angle > 0):
            steer_angle = round(-0.1084*f_angle**2 + 21.775*f_angle, 2)
        elif (f_angle < 0):
            f_angle = -f_angle
            steer_angle = -round(-0.1084*f_angle**2 + 21.775*f_angle, 2)
        else:
            steer_angle = 0.0
        return steer_angle

    def control_loop(self):
        current_time = self.get_clock().now().nanoseconds / 1e9

        # 强制更新 PACMod 使能状态 (如果不依赖外部订阅，可以保留强制 True)
        self.pacmod_enable = True

        if not self.pacmod_enable:
            return

        if not self.gem_enable:
            # 首次使能：发送启动指令，并记录启动时间
            self.gear_cmd.ui16_cmd = 3
            self.brake_cmd.enable, self.brake_cmd.clear, self.brake_cmd.ignore, self.brake_cmd.f64_cmd = True, False, False, 0.0
            self.accel_cmd.enable, self.accel_cmd.clear, self.accel_cmd.ignore, self.accel_cmd.f64_cmd = True, False, False, 0.0
            
            self.gear_pub.publish(self.gear_cmd)
            self.turn_pub.publish(self.turn_cmd)
            self.brake_pub.publish(self.brake_cmd)
            self.accel_pub.publish(self.accel_cmd)
            
            self.get_logger().info("Forward Engaged! Brake Engaged! Gas Engaged!")
            
            self.gem_enable = True
            
            # [关键修改] 在第一次使能时记录时间，并人为延迟 1 秒
            self.start_time = current_time + 1.0  
            return

        # 在最初的 1 秒等待期内不执行动作
        if current_time < self.start_time:
            return

        elapsed_time = round(current_time - self.start_time, 1)
        # self.get_logger().info(f"Time elapsed: {elapsed_time}")

        if elapsed_time < 33.4:
            target_velocity = 1.0 # m/s
            target_steering = 0.0 # rad
        elif elapsed_time < 54.0:
            target_velocity = 1.0 # m/s
            target_steering = 0.38 # rad
        elif elapsed_time < 61.2:
            target_velocity = 1.0 # m/s
            target_steering = -0.38 # rad
        elif elapsed_time < 80.0:
            target_velocity = 1.0 # m/s
            target_steering = 0.0 # rad
        else:
            target_velocity = 0.0 # m/s
            target_steering = 0.0 # rad


        target_steering_deg = np.degrees(target_steering)
        target_steering_deg = self.front2steer(target_steering_deg)

        self.get_logger().info("-----")
        self.get_logger().info(f"target_velocity[m/s]: {round(target_velocity, 2)}")
        self.get_logger().info(f"target_steering[deg]: {round(target_steering_deg, 2)}")

        acc = target_velocity - self.speed

        if acc > 0.64 :
            throttle_percent = self.max_accel
        elif acc < 0.0 :
            throttle_percent = 0.0
        else:
            throttle_percent = acc / 0.64 * self.max_accel  

        if (target_steering_deg <= 45 and target_steering_deg >= -45):
            self.turn_cmd.ui16_cmd = 1
        elif(target_steering_deg > 45):
            self.turn_cmd.ui16_cmd = 2 
        else:
            self.turn_cmd.ui16_cmd = 0 

        self.accel_cmd.f64_cmd = throttle_percent
        self.steer_cmd.angular_position = np.radians(target_steering_deg)

        self.accel_pub.publish(self.accel_cmd)
        self.steer_pub.publish(self.steer_cmd)
        self.turn_pub.publish(self.turn_cmd)

def main(args=None):
    rclpy.init(args=args)
    vc = PredefinedGemController()
    
    try:
        rclpy.spin(vc)
    except KeyboardInterrupt:
        pass
    finally:
        vc.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()