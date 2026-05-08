#!/usr/bin/env python3

# Python Headers
import os 
import math
import numpy as np
from numpy import linalg as la
import scipy.signal as signal

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDrive
from std_msgs.msg import Bool, Float32MultiArray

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
        return filted[0] # 取出数组中的标量值
    
# 关键修改 1：继承 Node
class VehicleController(Node):

    def __init__(self):
        super().__init__('gem_controller_node')
        
        self.hz = 10.0
        
        self.L = 1.75  # Wheelbase of GEMe2

        self.desired_speed = 0.3  # m/s
        self.max_accel = 0.48  # % of acceleration
        self.pid_speed     = PID(0.5, 0.0, 0.1, wg=20)
        self.speed_filter  = OnlineFilter(1.2, 30, 4)

        self.prev_accel = 0.0
        self.prev_steer = 0.0
        self.init_steer = True

        self.speed      = 0.0
        self.steer      = 0.0 # degrees

        # 关键修改 2：使用 create_subscription
        self.create_subscription(Float32MultiArray, 'lane_detection/waypoints', self.waypoints_callback, 10)
        self.waypoints = [[2.0,0.0],[2.0,4.0],[2.0,7.0],[2.0,10.0],[2.0,17.0]]

        # 正确的话题名：与 YOLO 节点发布的完全一致
        self.create_subscription(Bool, '/ultralytics_yolo/human_detection/detected', self.yolo_human_callback, 10)
        self.detect_human = False

        self.create_subscription(Bool, '/ultralytics_yolo/stop_sign_detection/detected', self.yolo_stopsign_callback, 10)
        
        self.detect_stopsign         = False
        self.ignore_stopsign_timer   = 0.0
        self.ignore_stopsign_init    = True
        self.ignore_stopsign_waitsec = 5.0 # Ignore stop sign for waitsec
        
        # 状态机：记录需要等待到的目标系统时间戳
        self.stop_resume_time = 0.0

        self.pacmod_enable = True
        self.gem_enable = True
        self.t_turn = [0,0,0,0,0]

        # 关键修改 3：使用定时器替代 execute 里的 while 循环
        self.timer = self.create_timer(1.0 / self.hz, self.control_loop)
        self.get_logger().info("GEM Controller Node Initialized.")

    def waypoints_callback(self, msg):
        if len(msg.data) > 0:
            self.waypoints = [(msg.data[i], msg.data[i+1]) for i in range(0, len(msg.data), 2)]

    def yolo_human_callback(self, msg):
        self.detect_human = msg.data

    def yolo_stopsign_callback(self, msg):
        if self.ignore_stopsign_timer <= 0:
            self.detect_stopsign = msg.data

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
        wp3_x,   wp3_y = self.waypoints[-5]

        vec2_x, vec2_y = wp2_x - curr_x, -(wp2_y - curr_y)

        if abs(vec2_x / (vec2_y + 1e-6)) > 0.1:
            ld1 = np.sqrt((wp2_x - curr_x)**2 + (wp2_y - curr_y)**2)
            angle_curr_to_wp  = np.arctan2(vec2_y, vec2_x)
        else:
            vec2_x, vec2_y = wp1_x - curr_x, -(wp1_y - curr_y)
            vec2_x = vec2_x * 0.1
            angle_curr_to_wp  = np.arctan2(vec2_y, vec2_x)
            ld1 = np.sqrt((wp1_x - curr_x)**2 + (wp1_y - curr_y)**2)
            
        alpha1 = angle_curr_to_wp - np.pi/2

        alpha = alpha1
        ld = ld1

        alpha = np.arctan2(np.sin(alpha), np.cos(alpha)) 
        
        if ld == 0:
            target_steering = 0.0
        else:
            target_steering = np.arctan(2 * self.L * np.sin(alpha) / ld)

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

    # 关键修改 4：非阻塞控制循环
    def control_loop(self):
        current_time = self.get_clock().now().nanoseconds / 1e9
        
        self.pacmod_enable = True
        self.gem_enable = True

        ##### 1. Emergency Stop for Human Detection #####
        if self.detect_human:
            self.get_logger().info("Human Detected! Stopping the vehicle. Waiting to move away...", throttle_duration_sec=2.0)
            # 在这里，不执行后续计算，直接 return 相当于刹车等待
            # 如果你有 Publisher，这里应当发布速度 0
            return 
            
        ##### 2. Emergency Stop for Stop Sign Detection (状态机倒计时) #####
        if self.detect_stopsign:
            if self.ignore_stopsign_init:
                self.get_logger().info("Stop Sign Detected! Stopping the vehicle for 5 seconds.")
                self.stop_resume_time = current_time + 5.0
                self.ignore_stopsign_init = False
                
            if current_time < self.stop_resume_time:
                self.get_logger().info(f"Waiting at Stop Sign... {round(self.stop_resume_time - current_time, 1)}s left", throttle_duration_sec=1.0)
                # 等待期间不进行正常行驶控制计算
                return
            else:
                self.get_logger().info("Restarting the controller after stop sign.")
                self.ignore_stopsign_timer = self.ignore_stopsign_waitsec
                self.detect_stopsign = False

        # 处理忽略标志的冷却倒计时
        if not self.ignore_stopsign_init:
            if self.ignore_stopsign_timer > 0.0:
                self.ignore_stopsign_timer -= 1.0 / self.hz
                self.get_logger().info(f"### Ignoring Stop Sign for {round(self.ignore_stopsign_timer, 1)} sec ###", throttle_duration_sec=1.0)
            else:
                self.ignore_stopsign_init = True 

        ##### 3. 正常行驶计算 #####
        target_velocity = self.longititudal_controller()
        target_steering = self.pure_pursuit_lateral_controller()

        target_steering = np.degrees(target_steering)
        target_steering = self.front2steer(target_steering)
        target_steering = target_steering * 1.6

        if abs(target_steering - self.prev_steer) > 200 and target_steering*self.prev_steer < 0:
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

        self.t_turn[:-1] = self.t_turn[1:] 
        self.t_turn[-1] = target_steering
        count = sum(1 for x in self.t_turn if x < -200)
        
        if count == 5:
            pub_steering = 0

        filt_vel = self.speed_filter.get_data(self.speed)
        acc = self.pid_speed.get_control(current_time, self.desired_speed - filt_vel)

        thresh_acc       = 0.33
        min_acc          = 0.33
        acc = acc + 0.1

        if acc > self.max_accel:
            throttle_percent = min(self.prev_accel + 0.005, self.max_accel)
        elif acc >= thresh_acc:
            throttle_percent = self.prev_accel + 0.005 if acc > self.prev_accel else self.prev_accel - 0.005
        elif acc < 0:
            throttle_percent = max(self.prev_accel - 0.005, 0.31)
        else: 
            throttle_percent = max(self.prev_accel - 0.005, min_acc)
            
        self.prev_accel = throttle_percent

        self.get_logger().info("-----")
        self.get_logger().info(f"target_velocity[m/s]: {round(target_velocity, 2)}")
        self.get_logger().info(f"target_steering[deg]: {round(target_steering, 2)}")
        self.get_logger().info(f"pub_steering[deg]: {round(pub_steering, 2)}")
        self.get_logger().info(f"- current_speed:    {round(float(filt_vel), 3)}")
        self.get_logger().info(f"- current_accel:    {round(float(acc), 3)}")
        self.get_logger().info(f"- throttle_percent: {round(float(throttle_percent), 3)}")

# 关键修改 5：ROS 2 主入口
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

