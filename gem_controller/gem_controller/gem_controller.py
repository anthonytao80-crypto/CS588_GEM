#!/usr/bin/env python3

# Python Headers
import os 
import math
import numpy as np
import scipy.signal as signal

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32MultiArray

from pacmod2_msgs.msg import PositionWithSpeed, PacmodCmd, SystemRptFloat, VehicleSpeedRpt

class PID(object):
    def __init__(self, kp, ki, kd, wg=None):
        self.iterm  = 0
        self.last_t = None
        self.last_e = 0
        self.kp     = kp
        self.ki     = ki
        self.kd     = kd
        self.wg     = wg
        self.derror = 0

    def reset(self):
        self.iterm  = 0
        self.last_e = 0
        self.last_t = None

    def get_control(self, t, e, fwd=0):
        if self.last_t is None:
            self.last_t = t
            de = 0
        else:
            dt = t - self.last_t
            if dt > 0:
                de = (e - self.last_e) / dt
            else:
                de = 0

        if abs(e - self.last_e) > 0.5:
            de = 0

        if self.last_t is not None:
            self.iterm += e * (t - self.last_t)

        # take care of integral winding-up
        if self.wg is not None:
            if self.iterm > self.wg:
                self.iterm = self.wg
            elif self.iterm < -self.wg:
                self.iterm = -self.wg

        self.last_e = e
        self.last_t = t
        self.derror = de

        return fwd + self.kp * e + self.ki * self.iterm + self.kd * de
    
class OnlineFilter(object):
    def __init__(self, cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        self.b, self.a = signal.butter(order, normal_cutoff, btype='low', analog=False)
        self.z = signal.lfilter_zi(self.b, self.a)
    
    def get_data(self, data):
        filted, self.z = signal.lfilter(self.b, self.a, [data], zi=self.z)
        return filted[0] # 注意这里要取 [0]
    
# 关键修改 1：继承 Node 类
class VehicleController(Node):

    def __init__(self):
        super().__init__('gem_controller_node')
        
        self.hz = 5.0 ### CHECK THIS PARAMETER

        self.L = 1.75  # Wheelbase of GEMe2

        self.desired_speed = 0.3  # m/s, Normal lane following
        self.max_accel = 0.48  # % of acceleration
        self.pid_speed     = PID(0.5, 0.0, 0.1, wg=20)
        self.speed_filter  = OnlineFilter(1.2, 30, 4)

        self.prev_accel = 0.0
        self.prev_steer = 0.0
        self.init_steer = True

        # 关键修改 2：替换为 create_subscription
        self.create_subscription(VehicleSpeedRpt, "/pacmod/parsed_tx/vehicle_speed_rpt", self.speed_callback, 10)
        self.speed = 0.0

        self.create_subscription(SystemRptFloat, "/pacmod/parsed_tx/steer_rpt", self.steer_callback, 10)
        self.steer = 0.0 # degrees

        self.create_subscription(Float32MultiArray, 'lane_detection/waypoints', self.waypoints_callback, 10)
        self.waypoints = [[2.0,0.0],[2.0,4.0],[2.0,7.0],[2.0,10.0],[2.0,13.0],[2.0,17.0]]

        self.create_subscription(Bool, '/ultralytics_yolo/human_detection/detected', self.yolo_human_callback, 10)
        self.create_subscription(Bool, '/ultralytics_yolo/stop_sign_detection/detected', self.yolo_stopsign_callback, 10)
        self.create_subscription(Bool, '/ultralytics_yolo/cone_detection/detected', self.yolo_cone_callback, 10)

        self.detect_human    = False
        self.detect_stopsign = False
        self.detect_cone     = False
        self.ignore_timer    = 0.0
        self.ignore_init     = True
        self.ignore_waitsec  = 500.0 # Ignore stop sign for waitsec

        # 状态机：记录需要等待到的目标时间戳
        self.stop_resume_time = 0.0  
        self.is_stopping = False 

        self.t_turn = [0,0,0,0,0]

        # -------------------- PACMod setup --------------------
        self.gem_enable    = False
        self.pacmod_enable = False

        self.create_subscription(Bool, '/pacmod/as_rx/enable', self.pacmod_enable_callback, 10)

        # 关键修改 3：替换为 create_publisher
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

        # 关键修改 4：使用定时器替代 while 循环
        self.timer = self.create_timer(1.0 / self.hz, self.control_loop)
        self.get_logger().info("GEM Controller Node Initialized.")


    def pacmod_enable_callback(self, msg):
        self.pacmod_enable = msg.data

    def speed_callback(self, msg):
        self.speed = round(msg.vehicle_speed, 3) 

    def steer_callback(self, msg):
        self.steer = round(np.degrees(msg.output), 1)

    def waypoints_callback(self, msg):
        if len(msg.data) > 0:
            self.waypoints = [(msg.data[i], msg.data[i+1]) for i in range(0, len(msg.data), 2)]

    def yolo_human_callback(self, msg):
        self.detect_human = msg.data

    def yolo_stopsign_callback(self, msg):
        if self.ignore_timer <= 0:
            self.detect_stopsign = msg.data

    def yolo_cone_callback(self, msg):
        if self.ignore_timer <= 0:
            self.detect_cone = msg.data

    def longititudal_controller(self):
        curr_x, curr_y = self.waypoints[-1]
        wp1_x,   wp1_y = self.waypoints[1]
        wp2_x,   wp2_y = self.waypoints[0]

        vec1_x, vec1_y =             0, wp1_y - curr_y
        vec2_x, vec2_y = wp2_x - wp1_x, wp2_y - wp1_y

        mag1 = np.sqrt(vec1_x**2 + vec1_y**2)
        mag2 = np.sqrt(vec2_x**2 + vec2_y**2)
        
        if mag1 * mag2 == 0:
            return self.desired_speed
            
        cos_theta = (vec1_x * vec2_x + vec1_y * vec2_y) / (mag1 * mag2)

        if cos_theta > 0.98:  
            target_velocity = self.desired_speed
        else:
            target_velocity = self.desired_speed * cos_theta

        if target_velocity < 0.3:
            target_velocity = 0.3

        return target_velocity

    def pure_pursuit_lateral_controller(self):
        curr_x, curr_y = self.waypoints[-1]
        wp0_x,   wp0_y = self.waypoints[-2]
        wp1_x,   wp1_y = self.waypoints[-3]
        wp2_x,   wp2_y = self.waypoints[-4]
        wp4_x,   wp4_y = self.waypoints[0]

        vec2_x, vec2_y = wp2_x - curr_x, -(wp2_y - curr_y)

        if abs(vec2_x / (vec2_y + 1e-6)) > 0.1:
            ld1 = np.sqrt((wp2_x - curr_x)**2 + (wp2_y - curr_y)**2)
            angle_curr_to_wp  = np.arctan2(vec2_y, vec2_x)
            alpha1 = angle_curr_to_wp - np.pi/2
            alpha1 = alpha1 * 1.0 
        else:
            angle_curr_to_wp  = np.arctan2(vec2_y, vec2_x)
            ld1 = np.sqrt((wp1_x - curr_x)**2 + (wp1_y - curr_y)**2)
            alpha1 = angle_curr_to_wp - np.pi/2
            alpha1 = alpha1 * 0.5 

        alpha = np.arctan2(np.sin(alpha1), np.cos(alpha1))   
        if ld1 == 0:
            target_steering = 0.0
        else:
            target_steering = np.arctan(2 * self.L * np.sin(alpha) / ld1)

        if target_steering > np.radians(35): target_steering = np.radians(35)
        if target_steering < np.radians(-35): target_steering = np.radians(-35)

        return target_steering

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

    # 工具函数：执行硬刹车
    def apply_brake(self, brake_amount=0.6):
        self.accel_cmd.f64_cmd = 0.0
        self.brake_cmd.f64_cmd = brake_amount
        self.brake_cmd.enable = True
        self.brake_pub.publish(self.brake_cmd)
        self.accel_pub.publish(self.accel_cmd)

    # 工具函数：释放刹车
    def release_brake(self):
        self.brake_cmd.f64_cmd = 0.0
        self.brake_cmd.enable = False
        self.brake_pub.publish(self.brake_cmd)

    # 关键修改 5：控制主循环 (非阻塞)
    def control_loop(self):
        # 强制更新 PACMod 使能状态（如果之前你的逻辑是强制设为 True，这里保留）
        self.pacmod_enable = True
        
        current_time = self.get_clock().now().nanoseconds / 1e9

        if not self.pacmod_enable:
            return

        if not self.gem_enable:
            self.gear_cmd.ui16_cmd = 3
            self.brake_cmd.enable, self.brake_cmd.clear, self.brake_cmd.ignore, self.brake_cmd.f64_cmd = True, False, False, 0.0
            self.accel_cmd.enable, self.accel_cmd.clear, self.accel_cmd.ignore, self.accel_cmd.f64_cmd = True, False, False, 0.0
            
            self.gear_pub.publish(self.gear_cmd)
            self.turn_pub.publish(self.turn_cmd)
            self.brake_pub.publish(self.brake_cmd)
            self.accel_pub.publish(self.accel_cmd)
            self.get_logger().info("GEM Control Engaged!")
            self.gem_enable = True
            return

        ##### 1. Emergency Stop for Human Detection (非阻塞) #####
        if self.detect_human:
            self.get_logger().info("Human Detected! Stopping...", throttle_duration_sec=1.0)
            self.apply_brake(0.6)
            self.is_stopping = True
            return 
        elif self.is_stopping and not self.detect_human and not self.detect_stopsign and not self.detect_cone:
            # 如果之前在刹车，现在没障碍物了，释放刹车
            self.get_logger().info("Obstacle cleared, restarting controller.")
            self.release_brake()
            self.is_stopping = False

        ##### 2. Temporary Stop for Stop Sign Detection (状态机) #####
        if self.detect_stopsign:
            if self.ignore_init:
                self.get_logger().info("Stop Sign Detected! Initiating 5s stop.")
                self.stop_resume_time = current_time + 5.0
                self.ignore_init = False
                
            if current_time < self.stop_resume_time:
                self.get_logger().info(f"Waiting at Stop Sign... {round(self.stop_resume_time - current_time, 1)}s left", throttle_duration_sec=1.0)
                self.apply_brake(0.6)
                self.is_stopping = True
                return
            else:
                self.get_logger().info("Stop sign timeout passed. Proceeding.")
                self.release_brake()
                self.is_stopping = False
                self.ignore_timer = self.ignore_waitsec
                self.detect_stopsign = False

        ##### 3. Temporary Stop for Cone Detection (状态机) #####
        if self.detect_cone:
            if self.ignore_init:
                self.get_logger().info("Cone Detected! Initiating 3s stop.")
                self.stop_resume_time = current_time + 3.0
                self.ignore_init = False
                
            if current_time < self.stop_resume_time:
                self.get_logger().info(f"Waiting at Cone... {round(self.stop_resume_time - current_time, 1)}s left", throttle_duration_sec=1.0)
                self.apply_brake(0.6)
                self.is_stopping = True
                return
            else:
                self.get_logger().info("Cone timeout passed. Proceeding.")
                self.release_brake()
                self.is_stopping = False
                self.ignore_timer = self.ignore_waitsec
                self.detect_cone = False

        # 处理忽略标志的冷却倒计时
        if not self.ignore_init:
            if self.ignore_timer > 0.0:
                self.ignore_timer -= 1.0 / self.hz
            else:
                self.ignore_init = True 

        ##### 4. 正常行驶控制计算 #####
        target_velocity = self.longititudal_controller()
        target_steering = self.pure_pursuit_lateral_controller()

        target_steering = np.degrees(target_steering)
        target_steering = self.front2steer(target_steering)
        target_steering = target_steering * 2.0 ### CHECK THIS PARAMETER

        if abs(target_steering - self.prev_steer) > 300 and target_steering*self.prev_steer < 0:
            target_steering = self.prev_steer
                                                                                            
        if self.init_steer:
            target_steering = 0.0
            self.init_steer = False
        else:
            if target_steering - self.prev_steer > 90:
                target_steering = self.prev_steer + 90
            elif target_steering - self.prev_steer < -90:
                target_steering = self.prev_steer - 90

        pub_steering = target_steering
        self.prev_steer = target_steering

        # T turn problem
        self.t_turn[:-1] = self.t_turn[1:] 
        self.t_turn[-1] = target_steering
        count = sum(1 for x in self.t_turn if abs(target_steering - x) > 200)
        
        if count == 5:
            pub_steering = 0

        ##### 5. 速度与 PID 计算 #####
        filt_vel = self.speed_filter.get_data(self.speed)
        acc = self.pid_speed.get_control(current_time, self.desired_speed - filt_vel)

        thresh_acc       = 0.325 
        min_acc          = 0.325 
        cruise_acc       = 0.300 
        
        throttle_percent = 0.10 
        acc = acc + 0.1 
        if filt_vel < target_velocity:
            acc = acc + 0.1 

        if acc > self.max_accel:
            throttle_percent = min(self.prev_accel + 0.005, self.max_accel)
        elif acc >= thresh_acc:
            throttle_percent = self.prev_accel + 0.005 if acc > self.prev_accel else self.prev_accel - 0.005
        elif acc < 0:
            throttle_percent = max(self.prev_accel - 0.005, cruise_acc)
        else: 
            throttle_percent = max(self.prev_accel - 0.005, min_acc)
            
        self.prev_accel = throttle_percent

        self.get_logger().info(f"Target Vel: {target_velocity:.2f} m/s, Steer: {target_steering:.2f} deg")

        if (target_steering <= 45 and target_steering >= -45):
            self.turn_cmd.ui16_cmd = 1
        elif(target_steering > 45):
            self.turn_cmd.ui16_cmd = 2 
        else:
            self.turn_cmd.ui16_cmd = 0 

        self.accel_cmd.f64_cmd = throttle_percent
        self.steer_cmd.angular_position = np.radians(pub_steering)

        self.accel_pub.publish(self.accel_cmd)
        self.steer_pub.publish(self.steer_cmd)
        self.turn_pub.publish(self.turn_cmd)

def main(args=None):
    rclpy.init(args=args)
    vc = VehicleController()
    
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
