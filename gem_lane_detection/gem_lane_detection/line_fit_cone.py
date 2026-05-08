#!/usr/bin/env python3

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Optional

# ==============================================================================
# 车辆参数配置 (GEM e2)
# ==============================================================================
image_w   = 1280 # px
image_h   = 720  # px
lane_w_px = 960  # px
lane_h_px = 720  # px
lane_w_m  = 3.1  # m
lane_h_m  = 10.3 # m
camera_to_rearwheel = 3.46 # m

def find_lane_startP(binary_warped: np.ndarray, threshold: int = 50) -> Tuple[Optional[int], Optional[int]]:
    """
    通过直方图寻找车道线的起始点（图像底部）
    """
    selected_area_top = 6 * binary_warped.shape[0] // 7
    selected_area_bottom = 9 * binary_warped.shape[0] // 10
    histogram_bottom = np.sum(binary_warped[selected_area_top:selected_area_bottom, :], axis=0)
    midpoint = int(histogram_bottom.shape[0] / 2)

    # 获取左侧和右侧的直方图（避开边缘 100px）
    left_histogram = histogram_bottom[100:midpoint]
    right_histogram = histogram_bottom[midpoint:-100]

    left_argmax = np.argmax(left_histogram)
    right_argmax = np.argmax(right_histogram)
    
    left_max_value = left_histogram[left_argmax]
    right_max_value = right_histogram[right_argmax]
    
    left_lane_startP = (left_argmax + 100) if left_max_value >= threshold else None
    right_lane_startP = (right_argmax + midpoint) if right_max_value >= threshold else None

    return left_lane_startP, right_lane_startP

def line_fit(binary_warped: np.ndarray) -> Optional[Dict]:
    """
    使用滑动窗口法拟合车道线
    """
    leftx_base, rightx_base = find_lane_startP(binary_warped, threshold=15)

    out_img = (np.dstack((binary_warped, binary_warped, binary_warped)) * 255).astype('uint8')
    nwindows = 9
    window_height = int(binary_warped.shape[0] / nwindows)
    
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    margin = 100
    minpix = 50
    
    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []

    # 过滤噪声点：距离当前窗口中心太远的点将被剔除
    lefty_current = image_h
    righty_current = image_h
    max_aparted = 300

    lane_case = "Nothing"
    if leftx_base is not None and rightx_base is not None:
        lane_case = "Both"
    elif leftx_base is not None:
        lane_case = "Left"
    elif rightx_base is not None:
        lane_case = "Right"

    if lane_case == "Both":
        for window in range(nwindows):
            y_top = binary_warped.shape[0] - window * window_height
            y_bottom = binary_warped.shape[0] - (window + 1) * window_height
            
            l_xl, l_xr = leftx_current - margin, leftx_current + margin
            r_xl, r_xr = rightx_current - margin, rightx_current + margin
            
            cv2.rectangle(out_img, (l_xl, y_top), (l_xr, y_bottom), (0, 255, 0), 3)
            cv2.rectangle(out_img, (r_xl, y_top), (r_xr, y_bottom), (255, 0, 0), 3)
            
            good_l = ((nonzeroy >= y_bottom) & (nonzeroy < y_top) & (nonzerox >= l_xl) & (nonzerox < l_xr)).nonzero()[0]
            good_r = ((nonzeroy >= y_bottom) & (nonzeroy < y_top) & (nonzerox >= r_xl) & (nonzerox < r_xr)).nonzero()[0]
            
            if len(good_l) > 0:
                if abs(leftx_current - int(np.mean(nonzerox[good_l]))) < max_aparted:
                    left_lane_inds.append(good_l)
                    if len(good_l) > minpix:
                        leftx_current = int(np.mean(nonzerox[good_l]))
            if len(good_r) > 0:
                if abs(rightx_current - int(np.mean(nonzerox[good_r]))) < max_aparted:
                    right_lane_inds.append(good_r)
                    if len(good_r) > minpix:
                        rightx_current = int(np.mean(nonzerox[good_r]))

    elif lane_case == "Left":
        for window in range(nwindows):
            y_top = binary_warped.shape[0] - window * window_height
            y_bottom = binary_warped.shape[0] - (window + 1) * window_height
            l_xl, l_xr = leftx_current - margin * 5, leftx_current + margin * 5
            cv2.rectangle(out_img, (l_xl, y_top), (l_xr, y_bottom), (0, 255, 0), 3)
            good_l = ((nonzeroy >= y_bottom) & (nonzeroy < y_top) & (nonzerox >= l_xl) & (nonzerox < l_xr)).nonzero()[0]
            if len(good_l) > 0:
                left_lane_inds.append(good_l)
                if len(good_l) > minpix:
                    leftx_current = int(np.mean(nonzerox[good_l]))

    elif lane_case == "Right":
        for window in range(nwindows):
            y_top = binary_warped.shape[0] - window * window_height
            y_bottom = binary_warped.shape[0] - (window + 1) * window_height
            r_xl, r_xr = rightx_current - margin * 5, rightx_current + margin * 5
            cv2.rectangle(out_img, (r_xl, y_top), (r_xr, y_bottom), (255, 0, 0), 3)
            good_r = ((nonzeroy >= y_bottom) & (nonzeroy < y_top) & (nonzerox >= r_xl) & (nonzerox < r_xr)).nonzero()[0]
            if len(good_r) > 0:
                right_lane_inds.append(good_r)
                if len(good_r) > minpix:
                    rightx_current = int(np.mean(nonzerox[good_r]))

    # 拟合多项式
    left_fit, right_fit = None, None
    try:
        if left_lane_inds:
            left_lane_inds = np.concatenate(left_lane_inds)
            left_fit = np.polyfit(nonzeroy[left_lane_inds], nonzerox[left_lane_inds], 2)
        if right_lane_inds:
            right_lane_inds = np.concatenate(right_lane_inds)
            right_fit = np.polyfit(nonzeroy[right_lane_inds], nonzerox[right_lane_inds], 2)
    except (TypeError, ValueError, np.RankWarning):
        return None

    return {
        'left_fit': left_fit, 'right_fit': right_fit,
        'nonzerox': nonzerox, 'nonzeroy': nonzeroy,
        'out_img': out_img,
        'left_lane_inds': left_lane_inds if left_lane_inds is not None else np.array([]),
        'right_lane_inds': right_lane_inds if right_lane_inds is not None else np.array([])
    }

def bird_fit(binary_warped: np.ndarray, ret: Dict) -> np.ndarray:
    """
    可视化鸟瞰图下的拟合效果
    """
    left_fit = ret['left_fit']
    right_fit = ret['right_fit']
    nonzerox, nonzeroy = ret['nonzerox'], ret['nonzeroy']
    left_lane_inds, right_lane_inds = ret['left_lane_inds'], ret['right_lane_inds']

    out_img = (np.dstack((binary_warped, binary_warped, binary_warped)) * 255).astype('uint8')
    window_img = np.zeros_like(out_img)
    
    ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
    margin = 100
    
    if left_fit is not None:
        left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
        l_w1 = np.array([np.transpose(np.vstack([left_fitx - margin, ploty]))])
        l_w2 = np.array([np.flipud(np.transpose(np.vstack([left_fitx + margin, ploty])))])
        cv2.fillPoly(window_img, np.int_([np.hstack((l_w1, l_w2))]), (0, 255, 255))
        
    if right_fit is not None:
        right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
        r_w1 = np.array([np.transpose(np.vstack([right_fitx - margin, ploty]))])
        r_w2 = np.array([np.flipud(np.transpose(np.vstack([right_fitx + margin, ploty])))])
        cv2.fillPoly(window_img, np.int_([np.hstack((r_w1, r_w2))]), (0, 255, 255))

    return cv2.addWeighted(out_img, 1, window_img, 0.3, 0)

def final_viz(undist: np.ndarray, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray], 
              m_inv: np.ndarray, detect_cone: bool = False, lane_records: List[int] = [0,0]) -> Tuple[np.ndarray, List, List]:
    """
    将检测结果投影回原始图像
    """
    ploty = np.linspace(0, undist.shape[0]-1, undist.shape[0])
    color_warp = np.zeros((image_h, image_w, 3), dtype='uint8')
    
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2] if left_fit is not None else None
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2] if right_fit is not None else None

    # 计算路点偏移 (Arc Points)
    def get_arc_points(line_fitx, ploty, offset):  
        waypoint_idx = np.linspace(0, len(line_fitx)-1, 50, dtype=int)
        waypoints = [(line_fitx[i], ploty[i]) for i in waypoint_idx]
        offset_arc_points = []
        ratio = (lane_h_px / lane_h_m) * (lane_w_m / lane_w_px)
        for i in range(1, len(waypoints) - 1):
            tangent = np.array(waypoints[i+1]) - np.array(waypoints[i-1])
            normal = np.array([-tangent[1], tangent[0]])
            norm = np.linalg.norm(normal)
            if norm == 0: continue
            normal = normal / norm
            offset_point = np.array(waypoints[i]) + [offset * normal[0], offset * normal[1] * ratio]
            offset_arc_points.append(tuple(offset_point))
        return offset_arc_points

    offset = lane_w_px / 2.0
    waypoint = []
    
    # 正常车道保持逻辑
    if not detect_cone:
        if left_fitx is not None and right_fitx is not None:
            # 简单质量评估：选择拟合质量更好的线（此处逻辑简化）
            if np.std(right_fitx) < np.std(left_fitx):
                pts_newway = get_arc_points(right_fitx, ploty, offset)
            else:
                pts_newway = get_arc_points(left_fitx, ploty, -offset)
        elif right_fitx is not None:
            pts_newway = get_arc_points(right_fitx, ploty, offset)
        elif left_fitx is not None:
            pts_newway = get_arc_points(left_fitx, ploty, -offset)
        else:
            pts_newway = []
            
        if pts_newway:
            indices = np.linspace(0, len(pts_newway)-1, 5, dtype=int)
            waypoint = [ (int(pts_newway[i][0]), int(pts_newway[i][1])) for i in indices]

    # 坐标转换 px -> m
    waypoints_m = []
    waypoints_transformed = []
    if waypoint:
        for (x, y) in waypoint:
            waypoints_m.append((float(x * lane_w_m / lane_w_px), float(y * lane_h_m / lane_h_px)))
        
        # 添加车辆自身参考点（后轴中心）
        birdeye_w_m = lane_w_m * image_w / lane_w_px
        waypoints_m.append((float(birdeye_w_m / 2.0), float(lane_h_m + camera_to_rearwheel)))

        # 逆透视变换路点
        for (x, y) in waypoint:
            p_homo = np.array([x, y, 1], dtype=np.float32).reshape(3, 1)
            p_trans = np.dot(m_inv, p_homo)
            waypoints_transformed.append((int(p_trans[0] / p_trans[2]), int(p_trans[1] / p_trans[2])))

    # 绘制路点并叠加
    newwarp = cv2.warpPerspective(color_warp, m_inv, (undist.shape[1], undist.shape[0]))
    for (x, y) in waypoints_transformed:
        cv2.circle(newwarp, (x, y), 5, (0, 255, 255), -1)

    result = cv2.addWeighted(undist.astype(np.uint8), 1, newwarp.astype(np.uint8), 0.3, 0)
    return result, waypoints_m, lane_records