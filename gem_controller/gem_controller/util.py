#!/usr/bin/env python3

"""
Utility functions for kinematics and angle conversions.
This module relies only on pure mathematics (numpy) and is 
100% compatible with both ROS 1 and ROS 2.
"""

import numpy as np
from typing import List, Tuple

def euler_to_quaternion(r: List[float]) -> List[float]:
    """
    Convert Euler angles to Quaternion.
    
    :param r: A list or tuple containing [roll, pitch, yaw] in radians.
    :return: A list containing quaternion [qx, qy, qz, qw].
    """
    (roll, pitch, yaw) = (r[0], r[1], r[2])
    
    qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
    qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
    qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
    qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
    
    return [qx, qy, qz, qw]

def quaternion_to_euler(x: float, y: float, z: float, w: float) -> List[float]:
    """
    Convert Quaternion to Euler angles.
    
    :param x: Quaternion x component
    :param y: Quaternion y component
    :param z: Quaternion z component
    :param w: Quaternion w component
    :return: A list containing Euler angles [roll, pitch, yaw] in radians.
    """
    # Roll (x-axis rotation)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(t0, t1)
    
    # Pitch (y-axis rotation)
    t2 = +2.0 * (w * y - z * x)
    # Clip t2 to the valid range for arcsin [-1.0, 1.0] to prevent NaN errors
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch = np.arcsin(t2)
    
    # Yaw (z-axis rotation)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(t3, t4)
    
    return [roll, pitch, yaw]