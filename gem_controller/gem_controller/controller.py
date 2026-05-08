#!/usr/bin/env python3

import math
import numpy as np
import scipy.signal as signal
import time

# ROS 2 Headers
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDrive
from std_msgs.msg import Bool, Float32MultiArray
from nav_msgs.msg import Odometry  # 用于替代 Gazebo 服务获取速度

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
        return filted[0]
    
# 关键修改 1：继承 Node
class VehicleController(Node):

    def __init__(self):
        super().__init__('gem_controller_node')
        
        self.hz = 100
        
        # 关键修改 2：使用 create_publisher
        self.controlPub = self.create_publisher(AckermannDrive, '/ackermann_cmd', 10)

        self.L = 1.75  
        self.desired_speed = 0.6  
        self.max_accel = 0.48  
        self.pid_speed     = PID(0.5, 0.0, 0.1, wg=20)
        self.speed_filter  = OnlineFilter(1.2, 30, 4)

        self.prev_accel = 0.0
        self.prev_steer = 0.0
        self.init_steer = True

        self.speed = 0.0
        self.steer = 0.0 

        self.ackermann_msg = AckermannDrive()
        self.ackermann_msg.acceleration = 0.0
        self.ackermann_msg.steering_angle = 0.0

        # 关键修改 3：使用 create_subscription
        self.create_subscription(Float32MultiArray, 'lane_detection/waypoints', self.waypoints_callback, 10)
        self.waypoints = [[2.0,0.0],[2.0,4.0],[2.0,7.0],[2.0,10.0],[2.0,17.0]]

        self.create_subscription(Bool, '/ultralytics_yolo/human_detection/detected', self.yolo_human_callback, 10)
        self.detect_human = False

        self.create_subscription(Bool, '/ultralytics_yolo/stop_sign_detection/detected', self.yolo_stopsign_callback, 10)
        self.detect_stopsign         = False
        self.ignore_stopsign_init    = True
        self.ignore_stopsign_timer   = 0.0
        self.ignore_stopsign_waitsec = 105.0 
        
        # 状态机时间戳（解决 time.sleep 死锁问题）
        self.stop_sign_resume_time = 0.0

        self.t_turn = [0,0,0,0,0]

        # 关键修改 4：彻底抛弃 Gazebo 服务，改为订阅里程计获取车速
        # 提示：如果在实车上，你可能需要订阅 PACMod 的速度话题，替换掉 '/odom'
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # 关键修改 5：使用 Timer 替代 while 循环
        self.timer = self.create_timer(1.0 / self.hz, self.control_loop)
        self.get_logger().info("GEM Controller Initialized and Running.")

    def waypoints_callback(self, msg):
        if len(msg.data) > 0:
            self.waypoints = [(msg.data[i], msg.data[i+1]) for i in range(0, len(msg.data), 2)]

    def yolo_human_callback(self, msg):
        self.detect_human = msg.data

    def yolo_stopsign_callback(self, msg):
        # 只要没有在忽略期内，就接受停车标志
        if self.ignore_stopsign_timer <= 0:
            self.detect_stopsign = msg.data

    def odom_callback(self, msg):
        # 从 odom 中提取当前车速
        vel_x = msg.twist.twist.linear.x
        vel_y = msg.twist.twist.linear.y
        self.speed = np.sqrt(vel_x**2 + vel_y**2)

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

        dot_product = vec1_x * vec2_x + vec1_y * vec2_y
        cos_theta = dot_product / (mag1 * mag2)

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

        if wp1_x - curr_x < -0.25 and wp4_x - wp1_x > 0.25:
            ld1 = np.sqrt((wp0_x - curr_x)**2 + (wp0_y - curr_y)**2)
            alpha1 = -1.4
        elif wp1_x - curr_x > 0.25 and wp4_x - wp1_x < -0.25:
            ld1 = np.sqrt((wp0_x - curr_x)**2 + (wp0_y - curr_y)**2)
            alpha1 = 1.4
        else:
            if abs(vec2_x / (vec2_y + 1e-6)) > 0.1:
                ld1 = np.sqrt((wp2_x - curr_x)**2 + (wp2_y - curr_y)**2)
                angle_curr_to_wp  = np.arctan2(vec2_y, vec2_x)
                alpha1 = angle_curr_to_wp - np.pi/2
                alpha1 = alpha1 * 2.0
            else:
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

    def publish_hard_stop(self):
        self.ackermann_msg.speed = 0.0
        self.ackermann_msg.acceleration = -10.0
        self.controlPub.publish(self.ackermann_msg)

    # 关键修改 6：将 while 循环改写为非阻塞回调逻辑
    def control_loop(self):
        # 获取当前时间秒数
        current_time = self.get_clock().now().nanoseconds / 1e9

        ##### 1. 处理行人检测 (非阻塞) #####
        if self.detect_human:
            self.get_logger().info("Human Detected! Stopping the vehicle...", throttle_duration_sec=1.0)
            self.publish_hard_stop()
            return  # 提前结束本轮控制，等待下次检查

        ##### 2. 处理停止标志 (非阻塞状态机) #####
        if self.detect_stopsign:
            if self.ignore_stopsign_init:
                self.get_logger().info("Stop Sign Detected! Initiating 5 sec stop.")
                # 设定恢复行驶的时间点
                self.stop_sign_resume_time = current_time + 5.0
                self.ignore_stopsign_init = False
            
            if current_time < self.stop_sign_resume_time:
                # 正在停车倒计时中
                self.get_logger().info(f"Waiting at Stop Sign... {round(self.stop_sign_resume_time - current_time, 1)}s left", throttle_duration_sec=1.0)
                self.publish_hard_stop()
                return
            else:
                # 5秒停完了，进入冷却忽略期
                self.get_logger().info("Restarting the controller after stop sign.")
                self.ignore_stopsign_timer = self.ignore_stopsign_waitsec
                self.detect_stopsign = False

        # 处理忽略标志的冷却倒计时
        if not self.ignore_stopsign_init:
            if self.ignore_stopsign_timer > 0.0:
                self.ignore_stopsign_timer -= 1.0 / self.hz
            else:
                self.ignore_stopsign_init = True # 冷却结束，可以再次检测停止标志

        ##### 3. 正常行驶控制 #####
        target_velocity = self.longititudal_controller() * 2.0
        target_steering = self.pure_pursuit_lateral_controller()

        target_steering_gazebo = np.degrees(target_steering)
        target_steering = self.front2steer(target_steering_gazebo)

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
        count = sum(1 for x in self.t_turn if abs(target_steering - x) > 200)
        
        if count == 5:
            pub_steering = 0

        filt_vel = self.speed_filter.get_data(self.speed)
        acc = self.pid_speed.get_control(current_time, self.desired_speed - filt_vel)

        thresh_acc = 0.33
        min_acc = 0.33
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

        t0d = target_steering_gazebo
        t0w = self.front2steer(target_steering_gazebo)
        
        if t0w != 0:
            pub_steering = t0d * pub_steering / t0w
        else:
            pub_steering = 0.0

        target_steering = np.radians(pub_steering)

        self.ackermann_msg.speed = target_velocity 
        self.ackermann_msg.acceleration = throttle_percent 
        self.ackermann_msg.steering_angle = target_steering 

        self.controlPub.publish(self.ackermann_msg)

# 关键修改 7：标准的 ROS 2 主函数入口
def main(args=None):
    rclpy.init(args=args)
    vc = VehicleController()
    
    try:
        rclpy.spin(vc)
    except KeyboardInterrupt:
        pass
    finally:
        vc.destroy_node()
        # rclpy.shutdown() 被安全地放在最外层调用处，避免异常报错
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
