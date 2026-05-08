#!/usr/bin/env python3

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Optional

# ==============================================================================
# GEM e2 在 Gazebo 中的参数配置
# ==============================================================================
image_w   = 640 # px
image_h   = 480  # px
lane_w_px = 460  # px
lane_h_px = 480  # px
lane_w_m  = 3.1  # m
lane_h_m  = 5.0  # m
camera_to_rearwheel = 3.46 # m

def find_lane_startP(binary_warped: np.ndarray, threshold: int = 50) -> Tuple[Optional[int], Optional[int]]:
    """
    通过底部直方图寻找车道线起点
    """
    selected_area_top = 6 * binary_warped.shape[0] // 7
    selected_area_bottom = 9 * binary_warped.shape[0] // 10
    histogram_bottom = np.sum(binary_warped[selected_area_top:selected_area_bottom, :], axis=0)
    midpoint = int(histogram_bottom.shape[0] // 2)

    # 获取左右直方图（避开边缘 10px）
    left_histogram = histogram_bottom[10:midpoint]
    right_histogram = histogram_bottom[midpoint:-10]
    
    left_argmax = np.argmax(left_histogram)
    right_argmax = np.argmax(right_histogram)
    
    left_max_value = left_histogram[left_argmax]
    right_max_value = right_histogram[right_argmax]
    
    # 应用阈值
    left_lane_startP = (left_argmax + 10) if left_max_value >= threshold else None
    right_lane_startP = (right_argmax + midpoint) if right_max_value >= threshold else None

    return left_lane_startP, right_lane_startP

def line_fit(binary_warped: np.ndarray) -> Optional[Dict]:
    """
    滑动窗口车道线拟合
    """
    leftx_base, rightx_base = find_lane_startP(binary_warped, threshold=15)

    out_img = (np.dstack((binary_warped, binary_warped, binary_warped)) * 255).astype('uint8')
    nwindows = 19
    window_height = int(binary_warped.shape[0] // nwindows)
    
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    margin = 50
    minpix = 50
    
    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []
    max_aparted = 200

    lane_case = "Nothing"
    if leftx_base is not None and rightx_base is not None: lane_case = "Both"
    elif leftx_base is not None: lane_case = "Left"
    elif rightx_base is not None: lane_case = "Right"

    # 滑动窗口逻辑
    if lane_case == "Both":
        for window in range(nwindows):
            y_t, y_b = binary_warped.shape[0] - window*window_height, binary_warped.shape[0] - (window+1)*window_height
            l_xl, l_xr = leftx_current - margin, leftx_current + margin
            r_xl, r_xr = rightx_current - margin, rightx_current + margin
            
            cv2.rectangle(out_img, (l_xl, y_t), (l_xr, y_b), (0,255,0), 2)
            cv2.rectangle(out_img, (r_xl, y_t), (r_xr, y_b), (255,0,0), 2)
            
            good_l = ((nonzeroy >= y_b) & (nonzeroy < y_t) & (nonzerox >= l_xl) & (nonzerox < l_xr)).nonzero()[0]
            good_r = ((nonzeroy >= y_b) & (nonzeroy < y_t) & (nonzerox >= r_xl) & (nonzerox < r_xr)).nonzero()[0]
            
            if len(good_l) > 0 and abs(leftx_current - int(np.mean(nonzerox[good_l]))) < max_aparted:
                left_lane_inds.append(good_l)
                if len(good_l) > minpix: leftx_current = int(np.mean(nonzerox[good_l]))
            if len(good_r) > 0 and abs(rightx_current - int(np.mean(nonzerox[good_r]))) < max_aparted:
                right_lane_inds.append(good_r)
                if len(good_r) > minpix: rightx_current = int(np.mean(nonzerox[good_r]))

    elif lane_case == "Left":
        for window in range(nwindows):
            y_t, y_b = binary_warped.shape[0] - window*window_height, binary_warped.shape[0] - (window+1)*window_height
            l_xl, l_xr = leftx_current - margin*5, leftx_current + margin*5
            cv2.rectangle(out_img, (l_xl, y_t), (l_xr, y_b), (0,255,0), 2)
            good_l = ((nonzeroy >= y_b) & (nonzeroy < y_t) & (nonzerox >= l_xl) & (nonzerox < l_xr)).nonzero()[0]
            if len(good_l) > 0 and abs(leftx_current - int(np.mean(nonzerox[good_l]))) < max_aparted:
                left_lane_inds.append(good_l)
                if len(good_l) > minpix: leftx_current = int(np.mean(nonzerox[good_l]))

    elif lane_case == "Right":
        for window in range(nwindows):
            y_t, y_b = binary_warped.shape[0] - window*window_height, binary_warped.shape[0] - (window+1)*window_height
            r_xl, r_xr = rightx_current - margin*5, rightx_current + margin*5
            cv2.rectangle(out_img, (r_xl, y_t), (r_xr, y_b), (255,0,0), 2)
            good_r = ((nonzeroy >= y_b) & (nonzeroy < y_t) & (nonzerox >= r_xl) & (nonzerox < r_xr)).nonzero()[0]
            if len(good_r) > 0 and abs(rightx_current - int(np.mean(nonzerox[good_r]))) < max_aparted:
                right_lane_inds.append(good_r)
                if len(good_r) > minpix: rightx_current = int(np.mean(nonzerox[good_r]))

    # 拟合多项式
    left_fit, right_fit = None, None
    try:
        if left_lane_inds:
            left_lane_inds = np.concatenate(left_lane_inds)
            left_fit = np.polyfit(nonzeroy[left_lane_inds], nonzerox[left_lane_inds], 2)
        if right_lane_inds:
            right_lane_inds = np.concatenate(right_lane_inds)
            right_fit = np.polyfit(nonzeroy[right_lane_inds], nonzerox[right_lane_inds], 2)
    except (TypeError, ValueError):
        return None

    return {
        'left_fit': left_fit, 'right_fit': right_fit,
        'nonzerox': nonzerox, 'nonzeroy': nonzeroy,
        'out_img': out_img, 'left_lane_inds': left_lane_inds, 'right_lane_inds': right_lane_inds
    }

def final_viz(undist: np.ndarray, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray], m_inv: np.ndarray) -> Tuple[np.ndarray, List]:
    """
    可视化并将路点转换到世界坐标系
    """
    ploty = np.linspace(0, undist.shape[0]-1, undist.shape[0])
    color_warp = np.zeros((image_h, image_w, 3), dtype='uint8')

    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2] if left_fit is not None else None
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2] if right_fit is not None else None

    def get_arc_points(fitx, ploty, offset):  
        waypoint_idx = np.linspace(0, len(fitx)-1, 50, dtype=int)
        wpts = [(fitx[i], ploty[i]) for i in waypoint_idx]
        offset_points = []
        ratio = (float(lane_h_px) / lane_h_m) * (float(lane_w_m) / lane_w_px)
        for i in range(1, len(wpts) - 1):
            tangent = np.array(wpts[i+1]) - np.array(wpts[i-1])
            norm_vec = np.array([-tangent[1], tangent[0]])
            norm = np.linalg.norm(norm_vec)
            if norm == 0: continue
            norm_vec = norm_vec / norm
            p = np.array(wpts[i]) + [offset * norm_vec[0], offset * norm_vec[1] * ratio]
            offset_points.append(tuple(p))
        return offset_points

    offset = lane_w_px / 2.0
    waypoint_px = []
    
    # 逻辑判断：选择拟合质量更好的线作为基准生成中心路点
    if left_fitx is not None and right_fitx is not None:
        # 简单判定哪根线更直
        l_var = np.mean([np.std(left_fitx[i:i+10]) for i in range(0, len(left_fitx), 10)])
        r_var = np.mean([np.std(right_fitx[i:i+10]) for i in range(0, len(right_fitx), 10)])
        if r_var < l_var:
            pts = get_arc_points(right_fitx, ploty, offset)
        else:
            pts = get_arc_points(left_fitx, ploty, -offset)
    elif right_fitx is not None:
        pts = get_arc_points(right_fitx, ploty, offset)
    elif left_fitx is not None:
        pts = get_arc_points(left_fitx, ploty, -offset)
    else:
        pts = []

    if pts:
        indices = np.linspace(0, len(pts)-1, 5, dtype=int)
        waypoint_px = [pts[i] for i in indices]

    # px -> m 转换
    waypoints_m = []
    waypoints_transformed = []
    if waypoint_px:
        for (x, y) in waypoint_px:
            waypoints_m.append((float(x * lane_w_m / lane_w_px), float(y * lane_h_m / lane_h_px)))
        
        # 增加车辆中心参考点 (后轴)
        birdeye_w_m = float(lane_w_m * image_w) / lane_w_px
        waypoints_m.append((float(birdeye_w_m / 2.0), float(lane_h_m + camera_to_rearwheel)))

        # 投影路点回原图以便可视化
        for (x, y) in waypoint_px:
            p_homo = np.array([x, y, 1], dtype=np.float32).reshape(3, 1)
            p_trans = np.dot(m_inv, p_homo)
            waypoints_transformed.append((int(p_trans[0] / p_trans[2]), int(p_trans[1] / p_trans[2])))

    # 生成叠加层
    newwarp = cv2.warpPerspective(color_warp, m_inv, (undist.shape[1], undist.shape[0]))
    for (x, y) in waypoints_transformed:
        cv2.circle(newwarp, (x, y), 5, (0, 255, 255), -1)

    result = cv2.addWeighted(undist.astype(np.uint8), 1, newwarp.astype(np.uint8), 0.3, 0)
    return result, waypoints_m