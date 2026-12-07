"""카메라·차량 상태 수신과 제어 출력. PerspectiveNet + Spatio-Temporal Rollout/MPC 통합 제어기."""
import base64
import json
import math
import os
from pathlib import Path
import sys
import threading

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np

from perception import PerspectivePerception, CAM_FORWARD_OFFSET_M
from odom_spine import OdomSpineTracker

WHEELBASE_M = 3.24
EFF_WHEELBASE_M = 3.77  # Calibrated against Box2D CarRacing steering dynamics (3.24 / 0.86)
REAR_AXLE_FROM_CENTER_M = 1.62
CAR_FRONT_FROM_HULL_M = 2.60
CAR_REAR_FROM_HULL_M = 2.40
CAR_HALF_WIDTH_M = 1.38
MAX_WHEEL_ANGLE_RAD = 0.40
MAX_STEER_DEG = 30.0
STEER_RATE_RAD_S = 1.50
MAX_SPEED_KMH = 100.0
DT = 0.02
CAM_FORWARD_OFFSET_M = 1.20


def _clip_f(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class TrackedObstacle:
    """2D decoupled Kalman filter in road-Frenet (y_hull, v_y, q, v_q) with Bayesian existence."""

    def __init__(self, det, speed_mps: float):
        self.y_center = float(det.y_center) + CAM_FORWARD_OFFSET_M
        is_moto = (int(det.cls_id) == 0) or (float(det.width) < 1.25)
        self.v_ob_y = 3.0 if is_moto else 1.55
        self.q = float(det.q_center)
        self.v_q = 0.0

        self.Py = np.array([[0.30, 0.0], [0.0, 0.85]], dtype=np.float64)
        self.Pq = np.array([[0.15, 0.0], [0.0, 0.49]], dtype=np.float64)

        self.cls_probs = np.zeros(3, dtype=np.float64)
        self.cls_probs[int(det.cls_id)] = 1.0
        self.width = float(det.width)
        self.length = float(det.length)
        self.eff_half_w = max(0.5 * self.width, 0.5 * (float(det.q_max) - float(det.q_min)))
        self.last_x_cam = float(det.x_near)
        self.last_y_cam = float(det.y_center)
        self.p_exist = 0.52
        self.hits = 1
        self.missed = 0

    @property
    def cls_id(self) -> int:
        return int(np.argmax(self.cls_probs))

    def predict(self, speed_mps: float, yaw_rate_right: float, kappa_signed: float = 0.0,
                cos_th0: float = 1.0, q0: float = 0.0, dt: float = DT):
        # Ego-motion compensate stored camera coords for observability calculation
        self.last_x_cam += -self.last_y_cam * yaw_rate_right * dt
        self.last_y_cam += (-speed_mps + self.last_x_cam * yaw_rate_right) * dt

        ds_ego = speed_mps * cos_th0 / _clip_f(1.0 - kappa_signed * q0, 0.72, 1.38)
        arc_ob = _clip_f(1.0 - kappa_signed * self.q, 0.72, 1.38)
        if self.missed == 0:
            self.y_center += (self.v_ob_y / arc_ob - ds_ego) * dt
            self.q += self.v_q * dt
        else:
            rel_closing = max(0.70, ds_ego - self.v_ob_y / arc_ob)
            self.y_center -= rel_closing * dt
            self.q += self.v_q * dt
            self.v_q *= (0.94 if self.missed <= 25 else 0.88)

            # Continuous Bayesian existence decay using near-bumper frustum observability
            y_near_hull = self.y_center - 0.35 * self.length
            y_cam_est = self.y_center - CAM_FORWARD_OFFSET_M
            y_near_cam = y_near_hull - CAM_FORWARD_OFFSET_M
            fov_hw = (max(0.5, y_cam_est) + 0.5) * 0.839
            vis_y = _clip_f((y_near_cam - 3.6) / 1.6, 0.0, 1.0)
            vis_x = _clip_f((0.46 * fov_hw - abs(self.last_x_cam)) / max(0.3, 0.16 * fov_hw), 0.0, 1.0)
            in_fov = vis_y * vis_x
            decay_fov = 0.945 if (self.hits >= 5 and y_cam_est < 13.5) else 0.80
            decay_blind = 0.9945 if (self.hits >= 6 and self.y_center < 9.5) else 0.980
            self.p_exist *= (in_fov * decay_fov + (1.0 - in_fov) * decay_blind)

        p00, p01, p11 = self.Py[0, 0], self.Py[0, 1], self.Py[1, 1]
        self.Py[0, 0] = p00 + 2.0 * dt * p01 + dt * dt * p11 + 0.0005
        self.Py[0, 1] = p01 + dt * p11
        self.Py[1, 0] = self.Py[0, 1]
        self.Py[1, 1] = p11 + (0.80 * dt) ** 2

        q00, q01, q11 = self.Pq[0, 0], self.Pq[0, 1], self.Pq[1, 1]
        self.Pq[0, 0] = min(0.50, q00 + 2.0 * dt * q01 + dt * dt * q11 + 0.0020)
        self.Pq[0, 1] = q01 + dt * q11
        self.Pq[1, 0] = self.Pq[0, 1]
        self.Pq[1, 1] = min(1.2, q11 + (0.65 * dt) ** 2)

    def update(self, det, curvature: float, slope_at_obs: float):
        det_c = int(det.cls_id)
        fov_hw_d = (max(0.5, float(det.y_center)) + 0.5) * 0.839
        # Guard class & extent against close/edge perspective cropping
        partial_crop = (self.hits >= 4) and (det_c < self.cls_id) and (det.y_center < 5.5 or abs(det.x_near) > 0.55 * fov_hw_d)
        if not partial_crop:
            one_hot = np.zeros(3, dtype=np.float64)
            one_hot[det_c] = 1.0
            self.cls_probs = 0.75 * self.cls_probs + 0.25 * one_hot
            aw = 0.35 if float(det.width) >= self.width else (0.04 if det.y_center < 5.0 else 0.08)
            al = 0.35 if float(det.length) >= self.length else (0.04 if det.y_center < 5.0 else 0.08)
            self.width = (1.0 - aw) * self.width + aw * float(det.width)
            self.length = (1.0 - al) * self.length + al * float(det.length)
        det_ehw = max(0.5 * self.width, 0.5 * (float(det.q_max) - float(det.q_min)))
        self.eff_half_w = 0.75 * max(self.eff_half_w, 0.5 * self.width) + 0.25 * det_ehw

        cos_r = 1.0 / math.hypot(1.0, slope_at_obs)
        dq_cam_stab = (float(det.x_near) - self.last_x_cam) * cos_r
        self.last_x_cam = float(det.x_near)
        self.last_y_cam = float(det.y_center)

        z_y = float(det.y_center) + CAM_FORWARD_OFFSET_M
        sy = self.Py[0, 0] + (0.18 + 0.02 * max(0.0, z_y)) ** 2
        ky0, ky1 = self.Py[0, 0] / sy, self.Py[1, 0] / sy
        inn_y = z_y - self.y_center
        self.y_center += ky0 * inn_y
        is_moto_now = (self.cls_id == 0) or (self.width < 1.25)
        self.v_ob_y = float(np.clip(self.v_ob_y + ky1 * inn_y, 1.20 if is_moto_now else 0.90, 5.20 if is_moto_now else 1.80))
        p00, p01, p10, p11 = self.Py[0, 0], self.Py[0, 1], self.Py[1, 0], self.Py[1, 1]
        self.Py[0, 0], self.Py[0, 1] = (1.0 - ky0) * p00, (1.0 - ky0) * p01
        self.Py[1, 0], self.Py[1, 1] = p10 - ky1 * p00, max(0.04, p11 - ky1 * p01)

        edge_r = abs(float(det.x_near)) / max(1.0, fov_hw_d)
        rq = (0.24 + 0.02 * max(0.0, z_y) + 2.0 * min(0.10, curvature) + 0.55 * max(0.0, edge_r - 0.55)) ** 2
        sq = self.Pq[0, 0] + rq
        kq0, kq1 = self.Pq[0, 0] / sq, self.Pq[1, 0] / sq
        inn_q_road = float(det.q_center) - self.q
        inn_vq = _clip_f(0.5 * inn_q_road + 0.5 * dq_cam_stab, -0.35, 0.35)
        self.q += kq0 * inn_q_road
        if abs(inn_q_road) < 1.35:
            vq_lim = 0.90 if is_moto_now else 0.22
            self.v_q = float(np.clip(0.90 * self.v_q + kq1 * inn_vq, -vq_lim, vq_lim))
        q00, q01, q10, q11 = self.Pq[0, 0], self.Pq[0, 1], self.Pq[1, 0], self.Pq[1, 1]
        self.Pq[0, 0], self.Pq[0, 1] = (1.0 - kq0) * q00, (1.0 - kq0) * q01
        self.Pq[1, 0], self.Pq[1, 1] = q10 - kq1 * q00, max(0.02, q11 - kq1 * q01)

        self.p_exist = min(1.0, self.p_exist + 0.32 * (1.0 - self.p_exist) + 0.08)
        self.hits += 1
        self.missed = 0


class ObstacleTracker:
    """Multi-object association & probabilistic existence maintenance."""

    def __init__(self):
        self.tracks: list[TrackedObstacle] = []

    def clear_coasted(self):
        self.tracks = [t for t in self.tracks if t.missed == 0]

    def step(self, dets, speed_mps: float, yaw_rate_right: float, hw: float,
             curvature: float, poly_coeffs: np.ndarray, q_ego_nn: float = 0.0) -> list[TrackedObstacle]:
        a, b, c = float(poly_coeffs[0]), float(poly_coeffs[1]), float(poly_coeffs[2])
        norm_b = math.hypot(1.0, b)
        cos_th0 = 1.0 / norm_b
        q0 = _clip_f(-c / min(2.2, norm_b) + CAM_FORWARD_OFFSET_M * (b / max(1.0, norm_b)), -hw - 0.5, hw + 0.5)
        kappa_signed = (2.0 * a) / (norm_b ** 3)
        for tr in self.tracks:
            tr.predict(speed_mps, yaw_rate_right, kappa_signed, cos_th0, q0, DT)
            tr.missed += 1

        used = set()
        for d in dets:
            y_hull = float(d.y_center) + CAM_FORWARD_OFFSET_M
            best_idx, best_cost = -1, 1e9
            for idx, tr in enumerate(self.tracks):
                if idx in used:
                    continue
                dq, dy = abs(float(d.q_center) - tr.q), abs(y_hull - tr.y_center)
                if dq < 1.45 and dy < 3.5:
                    cost = dq * 2.0 + dy
                    if cost < best_cost:
                        best_cost, best_idx = cost, idx
            slope_obs = 2.0 * a * max(0.5, float(d.y_center)) + b
            if best_idx >= 0:
                self.tracks[best_idx].update(d, curvature, slope_obs)
                used.add(best_idx)
            elif d.y_center <= 22.0:
                self.tracks.append(TrackedObstacle(d, speed_mps))

        active = [tr for tr in self.tracks if tr.missed == 0 and tr.hits >= 3]
        kept = []
        for tr in self.tracks:
            if tr.missed > 0:
                tr.q = float(np.clip(tr.q, -hw + 0.20, hw - 0.20))
                if tr.missed >= 3 and any(abs(tr.q - o.q) < 0.95 and abs(tr.y_center - o.y_center) < 2.5 for o in active):
                    continue
            y_front = tr.y_center + 0.5 * tr.length
            if tr.p_exist >= 0.26 and y_front > -2.8 and tr.y_center < 18.0:
                kept.append(tr)

        kept.sort(key=lambda t: (t.missed, -t.p_exist))
        dedup = []
        for tr in kept:
            if tr.missed >= 2 and any(abs(tr.q - o.q) < 0.90 and abs(tr.y_center - o.y_center) < 2.5 for o in dedup):
                continue
            dedup.append(tr)
        self.tracks = dedup[:12]
        return self.tracks



# Experimental empirical ego-pose margin; not a probability guarantee.
_EGO_MARGIN_TREE = {'feature': 4, 'threshold': 0.032887973392850704, 'left': {'feature': 4, 'threshold': 0.0026888974522437897, 'left': {'value': 0.26}, 'right': {'value': 0.3705543562870701}}, 'right': {'feature': 4, 'threshold': 0.06552316608368873, 'left': {'value': 0.4700031054179492}, 'right': {'value': 0.7127187822407395}}}
def _ego_position_margin(perc, q0, b, curvature, speed_mps):
    width = float(getattr(perc, "physical_half_width_est", None) or perc.half_width_est)
    norm = math.hypot(1.0, b)
    q_poly = -float(perc.poly_coeffs[2]) / min(2.2, norm) + 1.2 * b / max(1.0, norm)
    nn = float(perc.q_ego_nn)
    f = (abs(q0), abs(q0)/width, abs(q_poly-nn), abs(q_poly-q0), curvature, speed_mps, width)
    if not all(math.isfinite(x) for x in f):
        return 0.26
    node = _EGO_MARGIN_TREE
    while 'value' not in node:
        node = node['left'] if f[node['feature']] <= node['threshold'] else node['right']
    return max(0.26, float(node['value']))

def _blind_lateral_envelope(tr, is_moto, curvature, speed_mps):
    features = [float(is_moto), tr.missed * 0.02, curvature, abs(tr.x_ego), tr.y_ego, tr.width, speed_mps]
    if features[3] <= 5.602347164240665:
        if features[3] <= 4.862139118183322:
            return 0.9040265364245508
        else:
            return 1.414801092892244
    else:
        if features[4] <= 5.924290946875697:
            return 2.4344984104098892
        else:
            return 1.5340930167684679


class RolloutMPCDriver:
    """Unified Spatio-Temporal (q(t), v(t)) Rollout/MPC Autonomous Driver."""

    def __init__(self, perception):
        self.perception = perception
        self.tracker = OdomSpineTracker()
        self.prev_steer_deg = 0.0
        self.prev_speed_cmd = 15.0
        self.prev_target_q = 0.0
        self.curvature_hold = 0.0
        self.last_valid_q = 0.0
        self.last_valid_b = 0.0
        self.off_road_frames = 0
        self.off_road_active = False

        # Bayesian traffic-light belief state
        self.red_belief = 0.0
        self.green_belief = 0.0
        self.signal_lost_frames = 0
        self.clearing_frames = 0
        self.stop_line_hits = 0
        self.stopping_active = False
        self.holding_stop = False
        self.wait_frames = 0
        self.creep_frames = 0
        self.creep_count = 0
        self.est_stop_dist = None

        # Minimal contact-wedge escape state
        self.stall_frames = 0
        self.unstick_frames = 0
        self.unstick_steer = 0.0
        self.unstick_count = 0
        self.yield_hold_frames = 0
        self.yield_cooldown = 0
        self.curve_crawl_frames = 0

        # Non-uniform 2.2s rollout grid (5*0.08s + 10*0.18s)
        self.dt_steps = np.array([0.08] * 5 + [0.18] * 10, dtype=np.float64)
        self.N = len(self.dt_steps)
        self.t_grid = np.cumsum(self.dt_steps)
        self.v_cands_kmh = np.array([3.5, 7.5, 12.0, 17.0, 23.0, 30.0, 38.0, 46.0, 54.0], dtype=np.float64)

    def _update_traffic_light(self, perc, speed_mps: float):
        """Bayesian belief filter for red-light stopping and green-light clearing."""
        tl = perc.traffic_light
        is_red = 1.0 if tl.state == "RED" else 0.0
        is_grn = 1.0 if tl.state == "GREEN" else 0.0
        self.red_belief = 0.72 * self.red_belief + 0.28 * is_red if tl.state == "RED" else (0.0 if is_grn else self.red_belief * 0.90)
        self.green_belief = 0.65 * self.green_belief + 0.35 * is_grn if tl.state == "GREEN" else 0.0
        self.signal_lost_frames = 0 if (is_red or is_grn) else (self.signal_lost_frames + 1)

        if self.clearing_frames > 0:
            self.clearing_frames -= 1
            self.stop_line_hits = 0
            return None

        stop_bev = (tl.stop_line_y - 1.4) if tl.stop_line_y is not None else None
        stop_pole = (tl.pole_dist_est - 16.4) if tl.pole_dist_est is not None else None
        if stop_bev is not None and 3.0 <= stop_bev <= 22.0 and not is_grn and self.green_belief < 0.15:
            self.stop_line_hits = min(30, self.stop_line_hits + 1)
        else:
            self.stop_line_hits = max(0, self.stop_line_hits - 2)

        if not self.stopping_active:
            cand = stop_bev if stop_bev is not None else stop_pole
            red_trigger = (self.red_belief >= 0.55 and tl.pole_dist_est is not None and tl.pole_dist_est <= 44.0 and cand is not None and cand < 32.0)
            occl_stop_trigger = (self.stop_line_hits >= 10 and self.green_belief < 0.15 and stop_bev is not None and 3.0 <= stop_bev <= 22.0)
            if red_trigger or occl_stop_trigger:
                self.stopping_active = True
                self.holding_stop = False
                self.est_stop_dist = max(1.0, cand if red_trigger else stop_bev)
                self.wait_frames = self.creep_frames = self.creep_count = 0
            else:
                return None

        if self.green_belief >= 0.45:
            self.stopping_active = self.holding_stop = False
            self.clearing_frames = 120
            self.est_stop_dist = None
            return None

        if stop_bev is not None and 0.5 <= stop_bev <= 26.0:
            self.est_stop_dist = stop_bev
        elif stop_pole is not None and stop_pole > 0.0:
            pred = max(0.0, (self.est_stop_dist or stop_pole) - speed_mps * DT)
            self.est_stop_dist = stop_pole if self.est_stop_dist is None else (0.7 * pred + 0.3 * stop_pole)
        elif self.est_stop_dist is not None:
            self.est_stop_dist = max(0.0, self.est_stop_dist - speed_mps * DT)

        lost_lim = 360 if self.holding_stop else (220 if (self.est_stop_dist is not None and self.est_stop_dist < 18.0) else 140)
        if self.signal_lost_frames > lost_lim and stop_bev is None:
            self.stopping_active = self.holding_stop = False
            self.est_stop_dist = None
            return None

        dist = self.est_stop_dist if self.est_stop_dist is not None else 10.0
        dist_to_target = dist - 5.5
        if not self.holding_stop and dist_to_target > 0.6 and not (speed_mps < 0.4 and dist <= 12.5):
            return float(np.clip(math.sqrt(max(0.0, 2.0 * 2.2 * dist_to_target)) * 3.6, 5.0, 32.0))

        self.holding_stop = True
        self.wait_frames += 1
        if self.wait_frames > 135 and (stop_bev is None or stop_bev > 2.0):
            self.creep_frames += 1
            if self.creep_count < 2 and self.signal_lost_frames > 170:
                self.signal_lost_frames = 170
            if self.creep_frames <= 30:
                return 8.0
            self.creep_count += 1
            self.wait_frames = self.creep_frames = 0
        return 0.0

    def _estimate_ego_frenet(self, perc, steering_deg: float):
        hw = perc.half_width_est
        a, b, c = float(perc.poly_coeffs[0]), float(perc.poly_coeffs[1]), float(perc.poly_coeffs[2])
        norm_b = math.hypot(1.0, b)
        q_cam = float(np.clip(-c / min(2.2, norm_b), -hw - 0.5, hw + 0.5))
        q0_poly = float(np.clip(q_cam + CAM_FORWARD_OFFSET_M * (b / max(1.0, norm_b)), -hw - 0.5, hw + 0.5))

        road_cov = getattr(perc, "road_cov", 1.0)
        near_cov = getattr(perc, "near_road_cov", 1.0)
        nn_w = min(1.0, max(0.0, (perc.curvature - 0.032) / 0.055)) if road_cov >= 0.045 else 0.0
        q_nn_c = float(np.clip(perc.q_ego_nn, -hw, hw))
        nn_blend = (0.72 if abs(q_nn_c - q0_poly) <= 1.85 else 0.45) * nn_w
        q0 = (1.0 - nn_blend) * q0_poly + nn_blend * q_nn_c
        # Map-separated calibration of existing ego lateral estimates; RGB-derived only.
        # Preserve the original low-road-coverage fallback.
        if road_cov >= 0.045:
            q0 = float(np.clip(q0 + 0.95 * (q_nn_c - q0), -hw - 0.5, hw + 0.5))

        if not self.off_road_active:
            self.off_road_active = (road_cov < 0.045) or (near_cov < 0.08 and road_cov < 0.16)
        elif near_cov >= 0.35 and road_cov >= 0.25 and perc.y_samples_cnt >= 6:
            self.off_road_active = False
            self.prev_target_q = 0.0
        off_road = self.off_road_active
        self.off_road_frames = (self.off_road_frames + 1) if off_road else 0
        if (not off_road) and (perc.y_samples_cnt >= 3 or near_cov >= 0.25):
            self.last_valid_q, self.last_valid_b = q0, b

        b_nn = float(np.clip(perc.b0_nn, -2.0, 2.0))
        b_w = 0.55 * nn_w
        b_near = (1.0 - b_w) * b + b_w * b_nn
        theta0 = -math.atan(b_near)
        kappa_signed = (2.0 * a) / (norm_b ** 3)
        # Map-separated heading calibration: camera estimate to hull-road frame.
        if road_cov >= 0.045:
            theta_nn = -math.atan(b_nn)
            camera_sweep = kappa_signed * CAM_FORWARD_OFFSET_M * math.cos(theta_nn) / _clip_f(1.0 - kappa_signed * float(perc.q_ego_nn), 0.72, 1.38)
            theta0 = theta0 + 1.0 * (theta_nn - theta0) + 0.6000000000000001 * camera_sweep
            theta0 = math.atan2(math.sin(theta0), math.cos(theta0))
        curv = perc.curvature
        self.curvature_hold = max(curv, self.curvature_hold * (0.982 if abs(steering_deg) >= 8.0 else 0.968))
        eff_curv = max(curv, 0.72 * self.curvature_hold, 0.055 * max(0.0, abs(b) - 0.85))
        return hw, a, b, c, q_cam, q0, theta0, kappa_signed, eff_curv, off_road

    def _build_candidate_grid(self, hw: float, a: float, b: float, c: float, q_cam: float,
                              q0: float, kappa_signed: float, eff_curv: float,
                              tracks: list[TrackedObstacle], tl_cap_kmh):
        s_abs = min(1.4, abs(b))
        cos_th0 = 1.0 / math.hypot(1.0, s_abs)
        wheel_reach0 = 1.10 * cos_th0 + 1.64 * s_abs * cos_th0
        margin_scale = min(1.0, max(0.0, (hw - 3.6) / 1.4))
        chord_buf = 0.34 + 0.10 * margin_scale * min(1.0, eff_curv / 0.04) + 1.25 * min(eff_curv, 0.09) + 1.0 * max(0.0, min(eff_curv, 0.11) - 0.05)
        edge_margin0 = float(np.clip(wheel_reach0 + chord_buf, 1.54, max(1.54, hw - 0.35)))
        # Future target positions need not retain the current ego heading.
        # Actual wheel reach and obstacle clearance are evaluated along each rollout.
        target_reach = CAR_HALF_WIDTH_M + 1.25 * min(eff_curv, 0.09)
        q_safe_lim = max(0.30, hw - target_reach)

        extra_q = [float(np.clip(self.prev_target_q, -q_safe_lim, q_safe_lim))]
        if eff_curv > 0.035 and abs(kappa_signed) > 0.015:
            extra_q.append(-math.copysign(min(q_safe_lim, 0.35 * hw), kappa_signed))
        q_cands = np.unique(np.round(np.r_[np.linspace(-q_safe_lim, q_safe_lim, 13), extra_q], 3))

        min_ahead_clear, has_close_lat_obs = 99.0, False
        for tr in tracks:
            y_c_ob = max(0.0, tr.y_center - CAM_FORWARD_OFFSET_M)
            sl_ob = 2.0 * a * y_c_ob + b
            x_ob_ego = (a * y_c_ob * y_c_ob + b * y_c_ob + c) + tr.q / math.hypot(1.0, sl_ob)
            if -1.0 < tr.y_center < 10.5 and (
                abs(tr.q - q0) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 0.70)
                or (tr.y_center > 0.8 and abs(x_ob_ego) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 0.65))
            ):
                has_close_lat_obs = True
            if 0.0 < tr.y_center < 12.0 and (
                abs(tr.q - q0) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 0.32)
                or (tr.y_center > 0.5 and abs(x_ob_ego) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 0.30))
            ):
                min_ahead_clear = min(min_ahead_clear, tr.y_center - 0.5 * tr.length - 2.6)

        v_cands_kmh = self.v_cands_kmh.copy()
        if tl_cap_kmh is not None:
            v_cands_kmh = np.array([0.0], dtype=np.float64) if tl_cap_kmh <= 0.5 else np.minimum(v_cands_kmh, tl_cap_kmh)
        elif self.yield_cooldown == 0 and self.yield_hold_frames < 90 and self.prev_speed_cmd <= 5.5:
            if any(
                tr.hits >= 12 and tr.missed <= 30 and -1.5 <= tr.y_center <= 8.5
                and tr.v_ob_y >= 0.75
                and abs(tr.q - q0) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 2.80)
                for tr in tracks
            ):
                v_cands_kmh = np.r_[0.0, v_cands_kmh]
        v_cands_kmh = np.unique(np.round(v_cands_kmh, 2))
        return q_cands, v_cands_kmh, q_safe_lim, edge_margin0, min_ahead_clear, has_close_lat_obs

    def _rollout_trajectories(self, q0: float, theta0: float, delta0: float, speed_mps: float,
                              kappa_signed: float, eff_curv: float, q_tgt: np.ndarray, v_tgt_mps: np.ndarray):
        K = len(q_tgt)
        q_arr = np.empty((K, self.N), dtype=np.float64)
        s_arr = np.empty((K, self.N), dtype=np.float64)
        th_arr = np.empty((K, self.N), dtype=np.float64)
        v_arr = np.empty((K, self.N), dtype=np.float64)
        alat_arr = np.empty((K, self.N), dtype=np.float64)

        q, s, th = np.full(K, q0, dtype=np.float64), np.zeros(K, dtype=np.float64), np.full(K, theta0, dtype=np.float64)
        v, delta = np.full(K, speed_mps, dtype=np.float64), np.full(K, delta0, dtype=np.float64)
        steer0_deg = np.zeros(K, dtype=np.float64)

        for step_i in range(self.N):
            dt = float(self.dt_steps[step_i])
            dv = v_tgt_mps - v
            tau = np.where(dv >= 0.0, 0.28, 0.14)
            v = np.maximum(0.0, v + dv * (1.0 - np.exp(-dt / tau)))

            la_base = np.clip(5.2 + 0.22 * v - 16.0 * min(eff_curv, 0.11), 3.6, 12.5)
            dq_err = q_tgt - q
            la_dist = np.where(np.abs(dq_err) > 1.0, np.maximum(3.4, 0.72 * la_base), la_base)
            k_loc = kappa_signed * math.exp(-0.45 * float(self.t_grid[step_i]))
            x_la_local = dq_err + 0.5 * k_loc * (la_dist * la_dist)
            sin_t, cos_t = np.sin(th), np.cos(th)
            x_ego = x_la_local * cos_t - la_dist * sin_t
            y_ego = x_la_local * sin_t + la_dist * cos_t + REAR_AXLE_FROM_CENTER_M
            delta_pp = np.arctan2(2.0 * WHEELBASE_M * x_ego, np.maximum(1.5, x_ego * x_ego + y_ego * y_ego))
            delta_st = 0.30 * (-th) + np.arctan2(0.85 * dq_err, np.maximum(v, 2.2))
            d_cmd = np.clip(0.72 * delta_pp + 0.28 * delta_st, -MAX_WHEEL_ANGLE_RAD, MAX_WHEEL_ANGLE_RAD)
            if step_i == 0:
                steer0_deg = (d_cmd / MAX_WHEEL_ANGLE_RAD) * MAX_STEER_DEG
            max_d = STEER_RATE_RAD_S * dt
            delta = delta + np.clip(d_cmd - delta, -max_d, max_d)

            omega_r = (v / EFF_WHEELBASE_M) * np.tan(delta)
            th = th + (omega_r - v * k_loc) * dt
            q = q + v * np.sin(th) * dt
            s = s + v * np.cos(th) * dt
            q_arr[:, step_i], s_arr[:, step_i], th_arr[:, step_i], v_arr[:, step_i], alat_arr[:, step_i] = q, s, th, v, v * np.abs(omega_r)
        return q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg

    def _evaluate_trajectory_cost(self, perc, hw: float, b: float, kappa_signed: float, eff_curv: float,
                                  q_safe_lim: float, min_ahead_clear: float, has_close_lat_obs: bool,
                                  tracks: list[TrackedObstacle], q_tgt: np.ndarray, v_tgt_mps: np.ndarray,
                                  v_cands_kmh: np.ndarray, q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg,
                                  q0: float = 0.0, speed_mps: float = 0.0):
        K, nv = len(q_tgt), len(v_cands_kmh)

        # 1. Road boundary & wheel-reach cost
        wheel_reach = 1.10 * np.cos(th_arr) + 1.50 * np.abs(np.sin(th_arr)) + _ego_position_margin(perc, q0, b, eff_curv, speed_mps) + 1.25 * min(eff_curv, 0.09)
        physical_hw = getattr(perc, "physical_half_width_est", None)
        road_hw = hw if physical_hw is None else float(physical_hw)
        edge_viol = np.maximum(0.0, np.abs(q_arr) + wheel_reach - road_hw)
        near_edge = np.maximum(0.0, np.abs(q_arr) + wheel_reach - (road_hw - 0.20))
        rec_w = np.linspace(0.4, 2.2, self.N)[None, :]
        cost_road = np.sum(rec_w * (2600.0 * edge_viol * edge_viol + 240.0 * edge_viol + 22.0 * near_edge * near_edge), axis=1)

        # 2. Lateral grip + high-heading speed damping (with far-ahead turn preview from road_x_k)
        k_far = 0.0
        rx_k = getattr(perc, "road_x_k", None)
        rv_k = getattr(perc, "road_valid_k", None)
        if rx_k is not None and rv_k is not None:
            b_sq_norm = max(1.0, (1.0 + b * b) ** 1.25)
            c0_road = float(perc.poly_coeffs[2])
            for idx_k, y_k in ((4, 12.0), (5, 16.0), (6, 20.0)):
                if float(rv_k[idx_k]) > 0.55:
                    dx_bend = abs(float(rx_k[idx_k]) - (b * y_k + c0_road))
                    k_far = max(k_far, min(0.115, (2.0 * dx_bend) / (max(36.0, (y_k - 2.0) ** 2) * b_sq_norm)))
        curv_spd = max(eff_curv, 1.25 * k_far)
        a_lat_max = 1.85 + 3.25 * math.exp(-curv_spd / 0.032)
        alat_excess = np.maximum(0.0, np.maximum(alat_arr, (v_arr * v_arr) * curv_spd) - a_lat_max)
        v_hdg_cap = 54.0 / (1.0 + 1.15 * max(0.0, abs(b) - 0.22) + 2.4 * max(0.0, abs(b) - 0.90))
        v_hdg_ex = np.maximum(0.0, v_arr * 3.6 - v_hdg_cap)
        cost_grip = np.sum(120.0 * alat_excess * alat_excess + 20.0 * alat_excess + 0.8 * v_hdg_ex * v_hdg_ex, axis=1)

        # 3. Spatio-temporal 2-circle rigid-body obstacle risk & corridor dwell cost
        cost_obs = np.zeros(K, dtype=np.float64)
        model_overlap = np.zeros(K, dtype=np.float64)
        cost_blind = np.zeros(K, dtype=np.float64)
        apex_vis_scale = 1.0
        sin_th = np.sin(th_arr)
        th0_f = float(th_arr[0, 0])
        s_front_ego, q_front_ego = s_arr + 1.30, q_arr + 1.30 * sin_th
        s_rear_ego, q_rear_ego = s_arr - 1.80, q_arr - 1.00 * math.sin(th0_f)
        w_sub_lat = np.maximum(CAR_HALF_WIDTH_M, 1.18 * np.cos(th_arr) + 1.32 * np.abs(sin_th))
        w_sub_rear = max(CAR_HALF_WIDTH_M, 1.18 * math.cos(th0_f) + 1.32 * abs(math.sin(th0_f)))
        t_vec = self.t_grid[None, :]
        time_w = np.exp(-0.28 * t_vec)

        for tr in tracks:
            if tr.hits < 2 or (tr.hits == 2 and tr.missed >= 2):
                continue
            is_moto = (tr.cls_id == 0) or (tr.width < 1.25)
            if tr.hits < 10 and tr.missed > (18 if is_moto else 10):
                continue
            sharp_c_m = is_moto and tr.hits >= 80 and eff_curv >= 0.085 and tr.missed >= 80
            st_rear_m = is_moto and tr.hits >= 100 and 50 <= tr.missed <= 90 and eff_curv < 0.085 and speed_mps >= 2.8
            curve_rear_m = sharp_c_m or (is_moto and tr.hits >= 80 and tr.missed >= 355)
            if ((tr.y_center + 0.5 * tr.length) < (-11.5 if sharp_c_m else (-8.5 if curve_rear_m else -5.2)) and (getattr(tr, "y_ego", tr.y_center) + 0.5 * tr.length) < (-11.5 if sharp_c_m else (-8.5 if curve_rear_m else -3.8))) or tr.y_center > 26.0:
                continue
            if is_moto:
                if tr.hits >= 80 and (-11.5 if sharp_c_m else (-8.5 if curve_rear_m else 0.0)) <= tr.y_center < 12.0:
                    max_persist = 750 if (0.0 <= tr.y_center < 5.0 and abs(tr.q) < 1.75 and abs(tr.q - q0) < 3.4) else 550
                elif (tr.hits >= 40 and tr.y_center < 9.5) or (tr.hits >= 65 and tr.y_center < 16.5):
                    max_persist = 360
                else:
                    max_persist = 35
            elif tr.hits >= 65 and -3.0 <= tr.y_center < 12.5:
                max_persist = 650
            elif tr.hits >= 28 and tr.y_center < 13.5:
                max_persist = 460
            else:
                max_persist = 180 if (tr.hits >= 12 and tr.y_center < 4.5) else (12 if tr.hits < 10 else 45)
            moto_blind_ok = (tr.y_center < 9.5) or (tr.hits >= 65 and tr.y_center < 16.5)
            if (not is_moto or moto_blind_ok) and tr.hits >= 12 and tr.p_exist >= 0.75 and tr.missed <= max_persist:
                blind_conf = max(0.75, 1.0 / (1.0 + 0.003 * tr.missed))
            elif tr.hits < 10 and tr.missed > 4:
                blind_conf = 1.0 / (1.0 + 0.35 * tr.missed)
            else:
                blind_conf = max(0.35, 1.0 / (1.0 + 0.014 * tr.missed)) if tr.y_center < 4.5 else (1.0 / (1.0 + 0.16 * tr.missed))
            conf = tr.p_exist * blind_conf * (0.45 if (tr.hits < 2 and tr.y_center > 10.0) else 1.0)
            s0_ob = tr.y_center
            if abs(float(getattr(tr, "x_ego", 99.0))) < 2.2 and -0.5 < float(getattr(tr, "y_ego", 99.0)) < 8.0:
                s0_ob = min(s0_ob, float(tr.y_ego))
            if sharp_c_m and -11.5 <= s0_ob < -1.8:
                s0_ob = -1.8
            if is_moto and tr.hits >= 25 and tr.missed >= 15 and speed_mps >= 5.0 and -6.5 <= s0_ob < -2.2 and tr.v_ob_y < 2.8:
                # Motorcycles exiting side FOV while ego passes fast can still overlap ego's rear, without triggering ahead braking.
                s0_ob = min(-1.8, s0_ob + min(2.8, (2.8 - max(0.0, tr.v_ob_y)) * tr.missed * 0.02))
            v_ob_eff = min(tr.v_ob_y, 1.65) if (is_moto and 0.5 < s0_ob < 5.5 and tr.v_ob_y > 2.70) else tr.v_ob_y
            s_ob = s0_ob + v_ob_eff * t_vec
            q_ob = np.clip(tr.q + tr.v_q * t_vec * 0.85, -hw + 0.25, hw - 0.25)
            sig_s = 0.30 + 0.32 * t_vec + 0.30 * min(1.2, math.sqrt(max(0.0, float(tr.Py[0, 0]) - 0.12)))
            if is_moto and tr.hits >= 25 and tr.missed >= 15 and speed_mps >= 5.0 and -6.5 <= tr.y_center < -2.2:
                sig_s = sig_s + min(1.8, 0.03 * tr.missed)
            blind_q_pad = min(0.60, 0.0024 * tr.missed) if (is_moto and tr.missed > 25) else 0.0
            if is_moto and tr.hits >= 25 and tr.missed >= 60 and -2.5 <= tr.y_center <= 8.5 and hw > 3.9 and abs(tr.q - q0) >= 2.5:
                # Wide roads give safe outer room so blind motorcycles cannot weave into an early inward merge.
                blind_q_pad += min(0.50, (hw - 3.9) * 0.55) * min(1.0, (tr.missed - 60) / 90.0)
            if is_moto and tr.hits >= 25 and tr.missed >= 15 and speed_mps >= 5.0 and -5.5 <= tr.y_center <= 4.5 and hw > 3.9 and 2.0 <= abs(tr.q - q0) < 3.6 and abs(b) >= 0.22:
                blind_q_pad += min(0.75, (hw - 3.9) * 1.10) * min(1.0, (tr.missed - 12) / 45.0)
            if is_moto and tr.hits >= 60 and 5 <= tr.missed <= 42 and speed_mps >= 9.0 and -0.5 <= tr.y_center <= 4.5 and abs(tr.q - q0) < 3.55 and tr.v_ob_y < 1.85:
                blind_q_pad += 0.90
            sig_q = 0.24 + (0.28 if is_moto else 0.12) * t_vec + 0.20 * min(0.70, math.sqrt(max(0.0, float(tr.Pq[0, 0]) - 0.05))) + 0.25 * min(1.0, max(0.0, eff_curv - 0.015) * tr.length) + blind_q_pad
            curv_bulge = min(0.14, 0.90 * max(0.0, eff_curv - 0.018))
            if (not is_moto) and tr.length >= 6.5 and eff_curv >= 0.04 and speed_mps >= 2.8 and hw >= 3.7 and abs(tr.q - q0) < 3.6:
                # Account for chord/arc sweep of long trucks/buses when passing closely at normal cornering speed.
                curv_bulge += min(0.32, 0.05 * tr.length * max(0.0, eff_curv - 0.03))
            tx_clip = min(0.22, abs(float(getattr(tr, "tx", 0.0))))
            lat_bulge_w = _clip_f(1.0 - max(0.0, abs(tr.q - q0) - (CAR_HALF_WIDTH_M + 0.5 * tr.width + 1.20)) / 0.55, 0.0, 1.0) if (tr.length >= 6.5 and speed_mps < 2.8 and (tr.y_center < 6.0 or tr.length >= 8.2)) else 1.0
            if lat_bulge_w > 0.0:
                extra_bulge = 0.0
                if (not is_moto) and -3.0 <= tr.y_center < 2.5:
                    extra_bulge = min(0.22, 0.70 * tx_clip + 0.25 * eff_curv)
                elif (not is_moto) and tr.y_center < 2.5:
                    extra_bulge = min(0.22, 0.70 * tx_clip)
                elif (not is_moto) and tr.y_center < 7.5 and abs(b) > 0.40:
                    extra_bulge = min(0.20, 0.35 * (abs(b) - 0.35))
                curv_bulge = max(curv_bulge, curv_bulge + lat_bulge_w * max(0.0, extra_bulge - curv_bulge))
            is_heavy = (not is_moto) and tr.length >= 9.7
            if is_heavy and hw >= 4.1 and -2.0 <= tr.y_center <= 12.0 and (eff_curv >= 0.065 or (eff_curv >= 0.035 and abs(float(getattr(tr, "tx", 0.0))) >= 0.25)):
                curv_bulge = max(curv_bulge, min(0.52, 0.65 * min(0.65, abs(float(getattr(tr, "tx", 0.0)))) + 2.0 * max(0.0, eff_curv - 0.05)))
            ob_eff_hw = 0.5 * tr.width + 0.5 * tr.length * curv_bulge

            # Empirical current-position residual envelope; not an oracle trajectory.
            blind_radius = _blind_lateral_envelope(tr, is_moto, eff_curv, speed_mps) if (
                tr.missed > 0 and tr.hits >= 12 and conf >= 0.45 and -6.5 <= tr.y_ego <= 8.5
            ) else 0.0
            ob_eff_hw += blind_radius
            half_l_tot, half_w_tot = 1.25 + 0.5 * tr.length, w_sub_lat + ob_eff_hw
            blind_w_extra = 0.0
            if is_moto and tr.hits >= 25 and -3.5 <= tr.y_center <= 8.5 and hw > 3.9 and abs(tr.q - q0) >= 2.2:
                if hw > 4.05 and tr.missed >= 50 and speed_mps >= 1.0:
                    blind_w_extra = min(1.45, (hw - 3.9) * 2.20) * min(1.0, (tr.missed - 50) / 70.0)
                elif tr.missed >= 100 and speed_mps >= 2.8:
                    blind_w_extra = min(0.55, (hw - 3.9) * 0.65) * min(1.0, (tr.missed - 100) / 80.0)
            if sharp_c_m and -11.5 <= tr.y_center < 2.0:
                blind_w_extra = max(blind_w_extra, 0.90)
            half_w_rear = w_sub_rear + ob_eff_hw
            gap_sf, gap_qf = np.abs(s_ob - s_front_ego) - half_l_tot, np.abs(q_ob - q_front_ego) - (half_w_tot + blind_w_extra)
            gap_sr, gap_qr = np.abs(s_ob - s_rear_ego) - half_l_tot, np.abs(q_ob - q_rear_ego) - (half_w_rear + blind_w_extra)

            risk_f = np.exp(-np.maximum(0.0, gap_sf) ** 2 / (2.0 * sig_s * sig_s)) * np.exp(-np.maximum(0.0, gap_qf) ** 2 / (2.0 * sig_q * sig_q))
            risk_r = np.exp(-np.maximum(0.0, gap_sr) ** 2 / (2.0 * sig_s * sig_s)) * np.exp(-np.maximum(0.0, gap_qr) ** 2 / (2.0 * sig_q * sig_q))
            gap_s = np.minimum(gap_sf, gap_sr)
            gap_q = np.where(gap_sf <= gap_sr, gap_qf, gap_qr)
            risk_far = np.exp(-np.maximum(0.0, gap_s) ** 2 / (2.0 * (4.2 + 0.9 * t_vec) ** 2)) * np.exp(-np.maximum(0.0, np.minimum(gap_qf, gap_qr)) ** 2 / (2.0 * sig_q * sig_q))

            pen_sf, pen_qf = np.minimum(1.0, np.maximum(0.0, 0.34 - gap_sf)), np.maximum(0.0, 0.34 - gap_qf)
            pen_sr, pen_qr = np.minimum(1.0, np.maximum(0.0, 0.34 - gap_sr)), np.maximum(0.0, 0.34 - gap_qr)
            hard_ov = np.maximum(pen_sf * (pen_qf + 0.35 * pen_qf * pen_qf), pen_sr * (pen_qr + 0.35 * pen_qr * pen_qr))
            if conf >= 0.45:
                model_overlap = np.maximum(model_overlap, np.max(hard_ov, axis=1))
            squeeze = v_arr * np.maximum(pen_sf * np.maximum(0.0, 0.32 - gap_qf), pen_sr * np.maximum(0.0, 0.32 - gap_qr))
            v_margin = -0.15 if s0_ob < 4.5 else 0.25
            in_path_lat = (abs(b) <= 0.43) | (np.abs(q_ob - q_tgt[:, None]) < (CAR_HALF_WIDTH_M + 0.5 * tr.width + 0.65))
            closing_ahead = (s_ob > s_arr + 0.25) & (v_arr > max(0.0, tr.v_ob_y) + v_margin)
            v_fast_ov = 3.60 if (speed_mps < 2.4 and abs(b) >= 0.62 and eff_curv >= 0.03 and abs(tr.q - q0) >= 2.4) else 2.20
            v_ov_w = np.where(
                closing_ahead,
                np.where(in_path_lat | (v_arr > v_fast_ov), 1.0 + 0.28 * v_arr * v_arr, 1.26),
                np.maximum(1.0, 0.70 + 0.08 * v_arr),
            )
            pass_sq = (np.maximum(0.0, v_arr - 2.95) ** 2) * np.maximum(0.0, 1.20 - gap_s) * np.maximum(0.0, 0.85 - gap_q)
            if is_moto:
                pass_sq += 0.8 * (np.maximum(0.0, v_arr - 8.50) ** 2) * np.maximum(0.0, 1.50 - gap_s) * np.maximum(0.0, 1.15 - gap_q)
            cost_obs += conf * np.sum(
                time_w * (280.0 * np.maximum(risk_f, risk_r) + 4.5 * risk_far + v_ov_w * 5500.0 * hard_ov + 28.0 * squeeze + 18.0 * pass_sq),
                axis=1,
            )

            if is_moto:
                alongside = (s_ob - s_arr >= -2.2) & (s_ob - s_arr <= 2.4) & (gap_q < 0.75)
                cost_blind += conf * np.sum(np.where(alongside, 5.5 * np.maximum(0.0, 2.5 - np.abs(v_arr - tr.v_ob_y)), 0.0), axis=1)

            y_eff_ob = max(tr.y_center, float(getattr(tr, "y_ego", tr.y_center)))
            c_lo = -11.5 if sharp_c_m else (-4.5 if st_rear_m else -3.2)
            if ((tr.y_center + 0.5 * tr.length) > c_lo or (y_eff_ob + 0.5 * tr.length) > -2.6) and tr.y_center <= 8.5:
                base_buf = 0.67 if ((not is_moto) and eff_curv > 0.04) else 0.55
                if tr.missed > 0:
                    t_blind = min(4.0, tr.missed * 0.02)
                    prox_y = min(_clip_f((y_eff_ob + (6.5 if st_rear_m else 5.5)) / 2.0, 0.0, 1.0), _clip_f((11.5 - tr.y_center) / 6.5, 0.45, 1.0))
                    raw_blind = (min(1.55, (0.45 if tr.missed >= 6 else 0.0) + 0.50 * t_blind) if is_moto else (min(0.30, 0.08 * t_blind) if eff_curv > 0.035 else 0.0)) * prox_y
                    max_safe_extra = max(0.0, (q_safe_lim - (0.10 if (is_moto and tr.missed >= 50 and hw > 4.05 and abs(tr.q - q0) >= 2.0) else 0.45) + abs(tr.q)) - (CAR_HALF_WIDTH_M + ob_eff_hw + base_buf))
                    extra_buf = base_buf + min(raw_blind, max_safe_extra)
                else:
                    extra_buf = base_buf
                if tr.hits >= 12 and tr.missed >= 15 and -5.0 <= y_eff_ob <= 6.5 and kappa_signed * tr.q < 0.0:
                    apex_vis_scale = min(apex_vis_scale, _clip_f((abs(tr.q - q0) - 2.6) / 1.4, 0.0, 1.0))
                corridor_ov = np.maximum(0.0, (CAR_HALF_WIDTH_M + ob_eff_hw + extra_buf) - np.abs(q_tgt - tr.q))
                cost_obs += conf * 230.0 * (corridor_ov * corridor_ov)
                if conf >= 0.45 and -2.5 <= tr.y_center <= 8.5 and abs(q0 - tr.q) >= 0.65:
                    cross_opp = ((q0 - tr.q) * (q_tgt - tr.q) < 0.0) & (np.abs(q_tgt - tr.q) >= 0.25)
                    if np.any(cross_opp):
                        cross_w = _clip_f((9.0 - max(0.0, tr.y_center)) / 4.5, 0.25, 1.0)
                        cost_obs += conf * 320.0 * cross_w * cross_opp

        # 4. Progress, curve visibility preference & smoothness regularization
        v_pref = 10.5 if eff_curv > 0.075 else 12.5
        cost_prog = -7.5 * (s_arr[:, -1] / float(self.t_grid[-1])) + 3.2 * np.maximum(0.0, v_pref - v_tgt_mps * 3.6) + np.where(v_tgt_mps < 0.1, 350.0, 0.0)
        vis_blend = apex_vis_scale * (min(1.0, max(0.0, (eff_curv - 0.035) / 0.05)) if abs(kappa_signed) > 0.015 else 0.0)
        cost_vis = (0.75 * vis_blend) * np.abs(q_tgt + math.copysign(min(q_safe_lim, 0.44 * hw), kappa_signed)) if vis_blend > 0.0 else 0.0
        center_w = max(0.15, (0.70 if (min_ahead_clear > 8.0 and not has_close_lat_obs) else 0.42) * (1.0 - 0.70 * vis_blend))
        hyst_w = 0.25 if min_ahead_clear < 14.0 else 0.45
        cost_smooth = (
            hyst_w * np.abs(q_tgt - self.prev_target_q)
            + center_w * np.abs(q_tgt)
            + 0.85 * (q_tgt / max(q_safe_lim, 0.5)) ** 4
            + 0.05 * np.abs(steer0_deg - self.prev_steer_deg)
            + 0.05 * np.abs(v_cands_kmh[np.arange(K) % nv] - self.prev_speed_cmd)
        )
        if perc.y_samples_cnt < 3 and perc.confidence < 0.15:
            cost_smooth += 8.0 * np.abs(q_tgt) + 0.5 * np.maximum(0.0, v_tgt_mps * 3.6 - 14.0)
        self._model_overlap = model_overlap.copy()
        self._model_feasible = (np.max(edge_viol, axis=1) <= 1e-9) & (model_overlap <= 1e-9)
        return cost_road + cost_grip + cost_obs + cost_blind + cost_prog + cost_vis + cost_smooth

    def _plan_mpc(self, perc, tracks: list[TrackedObstacle], speed_mps: float, steering_deg: float, tl_cap_kmh):
        hw, a, b, c, q_cam, q0, theta0, kappa_signed, eff_curv, off_road = self._estimate_ego_frenet(perc, steering_deg)
        if off_road:
            ref_q = perc.q_ego_nn if (getattr(perc, "road_cov", 0.0) >= 0.04 and abs(perc.q_ego_nn) > 1.0) else self.last_valid_q
            rec_sign = -1.0 if ref_q >= 0.0 else 1.0
            return rec_sign * 29.0, 15.0

        delta0 = _clip_f((steering_deg / MAX_STEER_DEG) * MAX_WHEEL_ANGLE_RAD, -MAX_WHEEL_ANGLE_RAD, MAX_WHEEL_ANGLE_RAD)
        physical_hw = getattr(perc, "physical_half_width_est", None)
        grid_hw = hw if physical_hw is None else float(physical_hw)
        q_cands, v_cands_kmh, q_safe_lim, edge_margin0, min_ahead_clear, has_close_lat_obs = self._build_candidate_grid(
            grid_hw, a, b, c, q_cam, q0, kappa_signed, eff_curv, tracks, tl_cap_kmh
        )
        qq, vv = np.meshgrid(q_cands, v_cands_kmh, indexing="ij")
        q_tgt, v_tgt_mps = qq.ravel(), vv.ravel() / 3.6

        q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg = self._rollout_trajectories(
            q0, theta0, delta0, speed_mps, kappa_signed, eff_curv, q_tgt, v_tgt_mps
        )
        total_cost = self._evaluate_trajectory_cost(
            perc, hw, b, kappa_signed, eff_curv, q_safe_lim, min_ahead_clear, has_close_lat_obs,
            tracks, q_tgt, v_tgt_mps, v_cands_kmh, q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg,
            q0=q0, speed_mps=speed_mps,
        )
        # A blocked rollout grid must also consider braking to rest.
        # Reevaluate only when every moving rollout violates a modeled constraint.
        if not np.any(self._model_feasible) and not np.any(v_cands_kmh <= 0.01):
            v_cands_kmh = np.r_[0.0, v_cands_kmh]
            qq, vv = np.meshgrid(q_cands, v_cands_kmh, indexing="ij")
            q_tgt, v_tgt_mps = qq.ravel(), vv.ravel() / 3.6
            q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg = self._rollout_trajectories(
                q0, theta0, delta0, speed_mps, kappa_signed, eff_curv, q_tgt, v_tgt_mps)
            total_cost = self._evaluate_trajectory_cost(
                perc, hw, b, kappa_signed, eff_curv, q_safe_lim, min_ahead_clear, has_close_lat_obs,
                tracks, q_tgt, v_tgt_mps, v_cands_kmh, q_arr, s_arr, th_arr, v_arr, alat_arr, steer0_deg,
                q0=q0, speed_mps=speed_mps)
        feasible = self._model_feasible
        # Respect existing model constraints when feasible alternatives exist.
        # Preserve the prior least-cost recovery behavior if every rollout violates them.
        selection_cost = np.where(feasible, total_cost, np.inf) if np.any(feasible) else total_cost
        if not np.any(feasible):
            # Among unavoidable constraint violations, minimize modeled contact first.
            contact = self._model_overlap
            least_contact = contact <= float(np.min(contact)) + 1e-9
            selection_cost = np.where(least_contact, total_cost, np.inf)
        best_idx = int(np.argmin(selection_cost))
        best_q, best_v_kmh = float(q_tgt[best_idx]), float(v_tgt_mps[best_idx] * 3.6)
        s0d_best = float(steer0_deg[best_idx])
        shift_ok = (speed_mps >= 1.8) or (speed_mps >= 0.8 and (abs(b) > 0.45 or abs(best_q - q0) > 1.25))
        shift_w = _clip_f((abs(best_q - q0) - 0.25) / 0.60, 0.0, 1.0) if (tl_cap_kmh is None and shift_ok and abs(best_q - self.prev_target_q) <= 0.85) else 0.0

        y_la = float(np.clip(5.2 + 0.22 * speed_mps - 18.0 * min(eff_curv, 0.12), 4.0, 13.5))
        if has_close_lat_obs or (min_ahead_clear < 6.0 and abs(best_q - q0) > 0.45):
            y_la = min(y_la, 4.4)
        elif shift_w > 0.0:
            y_la = min(y_la, 5.2 - 1.2 * shift_w)
        # Execute the planned relative lateral displacement in the polynomial chart.
        # Planning q0 and polynomial q0 can differ after camera pose calibration.
        exec_origin = float(np.clip(q_cam + CAM_FORWARD_OFFSET_M * b / math.hypot(1.0, b), -hw - 0.5, hw + 0.5))
        exec_q = best_q + exec_origin - q0
        sl_la = 2.0 * a * y_la + b
        cos_la = 1.0 / math.hypot(1.0, sl_la)
        x_tgt = (a * y_la * y_la + b * y_la + c) + exec_q * cos_la
        y_eff = max(1.8, y_la - exec_q * sl_la * cos_la) + CAM_FORWARD_OFFSET_M + REAR_AXLE_FROM_CENTER_M
        delta_pp = math.atan2(2.0 * WHEELBASE_M * x_tgt, max(x_tgt * x_tgt + y_eff * y_eff, 1.0))

        sl_3 = 2.0 * a * 3.0 + b
        x_near_err = (a * 9.0 + b * 3.0 + c) + exec_q / math.hypot(1.0, sl_3)
        k_ct = 1.15 if abs(q_cam) > grid_hw - edge_margin0 else (0.65 + 0.50 * shift_w)
        delta_st = 0.25 * math.atan(sl_3) + math.atan2(k_ct * x_near_err, max(speed_mps, 2.2))
        best_steer_deg = float(np.clip((0.72 * delta_pp + 0.28 * delta_st) / MAX_WHEEL_ANGLE_RAD * MAX_STEER_DEG, -MAX_STEER_DEG, MAX_STEER_DEG))
        if shift_w > 0.0:
            s0d_adj = best_steer_deg + _clip_f(s0d_best - best_steer_deg, -8.0, 8.0)
            best_steer_deg = float(np.clip((1.0 - 0.50 * shift_w) * best_steer_deg + (0.50 * shift_w) * s0d_adj, -MAX_STEER_DEG, MAX_STEER_DEG))

        self.prev_target_q = 0.65 * self.prev_target_q + 0.35 * best_q
        return best_steer_deg, best_v_kmh

    def _stall_recovery(self, perc, tracks: list[TrackedObstacle], speed_kmh: float, steer_deg: float, target_speed_kmh: float):
        if self.unstick_frames > 0:
            self.unstick_frames -= 1
            return self.unstick_steer, (0.0 if self.unstick_frames > 25 else 15.0)
        if speed_kmh >= 4.0:
            self.unstick_count = 0
        self.stall_frames = (self.stall_frames + 1) if speed_kmh < 1.8 else 0
        if self.stall_frames >= 25:
            a, b, c = perc.poly_coeffs
            q_ego = -c / min(2.0, math.hypot(1.0, b))
            near_blk = [t for t in tracks if -1.0 <= t.y_center <= 6.5 and abs(t.q - q_ego) < (CAR_HALF_WIDTH_M + 0.5 * t.width + 0.6)]
            steer_sign = (1.0 if min(near_blk, key=lambda t: t.y_center).q <= q_ego else -1.0) if near_blk else (-1.0 if q_ego > 0.0 else 1.0)
            if self.unstick_count % 2 == 1:
                steer_sign = -steer_sign
            self.unstick_steer = steer_sign * MAX_STEER_DEG
            self.prev_target_q = _clip_f(q_ego + steer_sign * 1.8, -perc.half_width_est + 1.6, perc.half_width_est - 1.6)
            self.unstick_frames, self.unstick_count, self.stall_frames = 65, self.unstick_count + 1, 0
            self.curve_crawl_frames = 0
            self.tracker.clear_coasted()
            return steer_deg, target_speed_kmh
        return steer_deg, target_speed_kmh

    def step(self, rgb: np.ndarray, speed_kmh: float, steering_deg: float):
        perc = self.perception.process(rgb)
        self._last_perc = perc
        speed_mps = max(0.0, float(speed_kmh)) / 3.6
        delta_obs = _clip_f((float(steering_deg) / MAX_STEER_DEG) * MAX_WHEEL_ANGLE_RAD, -MAX_WHEEL_ANGLE_RAD, MAX_WHEEL_ANGLE_RAD)
        tracks = self.tracker.step(perc.obstacles, speed_mps, float(steering_deg), perc)
        tl_cap_kmh = self._update_traffic_light(perc, speed_mps)
        if self.yield_cooldown > 0:
            self.yield_cooldown -= 1
        steer_deg, target_speed_kmh = self._plan_mpc(perc, tracks, speed_mps, float(steering_deg), tl_cap_kmh)

        if tl_cap_kmh is not None:
            self.stall_frames = self.unstick_frames = self.yield_hold_frames = self.curve_crawl_frames = 0
            target_speed_kmh = min(target_speed_kmh, tl_cap_kmh)
        elif target_speed_kmh < 0.5 and self.unstick_frames == 0:
            self.yield_hold_frames += 1
            self.stall_frames = 0
            if self.yield_hold_frames >= 90:
                self.yield_hold_frames = 0
                self.yield_cooldown = 80
        else:
            if self.yield_hold_frames > 0:
                self.yield_hold_frames = max(0, self.yield_hold_frames - 2)
            steer_deg, target_speed_kmh = self._stall_recovery(perc, tracks, float(speed_kmh), steer_deg, target_speed_kmh)

        steer_deg = float(np.clip(0.82 * steer_deg + 0.18 * self.prev_steer_deg, -MAX_STEER_DEG, MAX_STEER_DEG))
        if tl_cap_kmh is None and self.unstick_frames == 0:
            target_speed_kmh = min(target_speed_kmh, self.prev_speed_cmd + 1.4)
        target_speed_kmh = float(np.clip(target_speed_kmh, 0.0, MAX_SPEED_KMH))

        self.prev_steer_deg, self.prev_speed_cmd = steer_deg, target_speed_kmh
        return [steer_deg, target_speed_kmh]

class AutonomousDriver(RolloutMPCDriver):
    """Submission alias loading PerspectivePerception from local directory."""

    def __init__(self, onnx_path: Path | None = None, num_threads: int = 1):
        model_path = Path(onnx_path) if onnx_path is not None else (Path(__file__).resolve().parent / "perspective_net.onnx")
        super().__init__(PerspectivePerception(model_path, num_threads=num_threads))


_driver = None


# =====================
# ======= TODO ========
# =====================
def control(rgb, speed_kmh, steering_deg, debug_metrics=None):
    """전방 카메라와 현재 차량 상태 -> [목표 조향각, 목표 속도]."""
    global _driver
    if _driver is None:
        _driver = AutonomousDriver()
    return _driver.step(rgb, speed_kmh, steering_deg)


# ==============================
# ===== 카메라 수신·제어 출력 =====
# ==============================
condition = threading.Condition()
latest = None
finished = False


def receive():
    global latest, finished
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet["rgb"]), dtype=np.uint8).reshape(180, 320, 3)
            metric_names = ("progress", "lane_reward", "collision_count", "traffic_violations")
            debug_metrics = ({name: packet[name] for name in metric_names}
                             if all(name in packet for name in metric_names) else None)
            with condition:
                latest = (rgb, float(packet["speed_kmh"]), float(packet["steering_deg"]), debug_metrics)
                condition.notify()
    finally:
        with condition:
            finished = True
            condition.notify()


def main():
    global latest, _driver
    if _driver is None:
        _driver = AutonomousDriver()
        _warm_feed = {_driver.perception.inp_name: np.zeros((1, 3, 160, 320), dtype=np.float32)}
        if getattr(_driver.perception, "_has_prev_f8", False):
            _warm_feed["prev_f8"] = np.zeros((1, 96, 20, 40), dtype=np.float32)
        _driver.perception.sess.run(None, _warm_feed)
    threading.Thread(target=receive, daemon=True).start()
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                return
            observation = latest
            latest = None
        command = control(*observation)
        print(json.dumps([float(command[0]), float(command[1])], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
