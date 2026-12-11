"""2D Odometry Local Road Spine + Persistent Out-of-FOV Obstacle Predictor."""
from collections import deque
import math
import numpy as np

CAM_FWD_M = 1.20
EFF_WHEELBASE_M = 3.77
MAX_WHEEL_ANGLE_RAD = 0.40
MAX_STEER_DEG = 30.0
DT = 0.02
ROAD_Y_K = np.array([2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 25.0], dtype=np.float64)


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class LocalRoadSpine:
    """Maintains a continuous 2D road centerline polyline in current ego (right, fwd) coords
    from ~-22m behind ego to +25m ahead of ego via 50Hz bicycle odometry + live road_x_k."""

    def __init__(self):
        # Behind/under-ego remembered nodes in current ego frame: list of [x, y] ordered oldest->newest (behind->y=2m)
        self.hist_pts = np.array([[0.0, float(y)] for y in np.arange(-20.0, 2.1, 1.0)], dtype=np.float64)
        self.spine = np.array([[0.0, float(y)] for y in np.arange(-20.0, 26.0, 1.0)], dtype=np.float64)
        self.tangents = np.tile(np.array([0.0, 1.0]), (len(self.spine), 1))
        self.s_arc = np.arange(-20.0, 26.0, 1.0, dtype=np.float64)
        self.ego_s_idx = 20

    def step(self, speed_mps: float, steering_deg: float, perc, dt: float = DT) -> float:
        delta = _clip((steering_deg / MAX_STEER_DEG) * MAX_WHEEL_ANGLE_RAD, -MAX_WHEEL_ANGLE_RAD, MAX_WHEEL_ANGLE_RAD)
        dpsi = (speed_mps / EFF_WHEELBASE_M) * math.tan(delta) * dt  # + = right turn
        ds = speed_mps * dt

        # Transform remembered behind-ego points from t-1 ego frame to t ego frame
        c, s_ang = math.cos(dpsi), math.sin(dpsi)
        rx = self.hist_pts[:, 0] - ds * math.sin(0.5 * dpsi)
        ry = self.hist_pts[:, 1] - ds * math.cos(0.5 * dpsi)
        nx = rx * c - ry * s_ang
        ny = rx * s_ang + ry * c
        self.hist_pts = np.column_stack((nx, ny))

        # Live road points ahead from perc (y = 0, 2, 4, 6, ... 25)
        a, b, c0 = float(perc.poly_coeffs[0]), float(perc.poly_coeffs[1]), float(perc.poly_coeffs[2])
        rx_k = getattr(perc, "road_x_k", None)
        rv_k = getattr(perc, "road_valid_k", None)
        road_cov = getattr(perc, "road_cov", 1.0)

        # Anchor at y_hull=CAM_FWD_M (y_cam=0 -> direct c0 without noisy backward extrapolation); drop old hist >= 1.2m
        keep = (self.hist_pts[:, 1] < CAM_FWD_M) & (np.hypot(self.hist_pts[:, 0], self.hist_pts[:, 1]) < 26.0)
        behind = self.hist_pts[keep]
        if len(behind) > 25:
            behind = behind[-25:]

        ahead_pts = []
        if road_cov >= 0.04:
            # Camera-frame centerline (y_cam = 0.0, ROAD_Y_K) -> ego hull frame (y_hull = y_cam + CAM_FWD_M)
            ahead_pts.append([c0, CAM_FWD_M])
            for idx_k, yk in enumerate(ROAD_Y_K):
                if rx_k is not None and rv_k is not None and float(rv_k[idx_k]) > 0.50:
                    xk = float(rx_k[idx_k])
                    if yk <= 6.5:
                        x_poly = a * yk * yk + b * yk + c0
                        xk = 0.5 * xk + 0.5 * x_poly
                    ahead_pts.append([xk, float(yk) + CAM_FWD_M])
                elif yk <= 12.0:
                    ahead_pts.append([a * yk * yk + b * yk + c0, float(yk) + CAM_FWD_M])
        else:
            ahead_pts.append([c0, CAM_FWD_M])
            ahead_pts.append([c0 + b * 4.0, 4.0 + CAM_FWD_M])

        ahead_arr = np.asarray(ahead_pts, dtype=np.float64)
        # Update persistent hist_pts behind y=1.2 + newly anchored point near y=1.2 (spaced >= 1.2m)
        if len(ahead_arr) > 0 and road_cov >= 0.04:
            anchor = ahead_arr[0]
            if len(behind) == 0 or math.hypot(anchor[0] - behind[-1, 0], anchor[1] - behind[-1, 1]) >= 1.2:
                behind = np.vstack((behind, anchor[None, :])) if len(behind) else anchor[None, :]
        self.hist_pts = behind

        # Build continuous spine from behind + ahead
        if len(behind) > 0 and len(ahead_arr) > 0:
            # Ensure monotonic connection (remove any ahead point closer than last behind y if overlapping)
            last_b_y = behind[-1, 1]
            ahead_clean = ahead_arr[ahead_arr[:, 1] > last_b_y + 0.25]
            pts = np.vstack((behind, ahead_clean)) if len(ahead_clean) else behind
        elif len(ahead_arr) > 0:
            pts = ahead_arr
        else:
            pts = behind

        if len(pts) < 2:
            pts = np.array([[0.0, -5.0], [0.0, 15.0]], dtype=np.float64)

        self.spine = pts
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1]).clip(min=1e-4)
        s_cum = np.r_[0.0, np.cumsum(seg_lens)]
        # Find s=0 closest to ego (0, 0)
        d2_ego = pts[:, 0] ** 2 + pts[:, 1] ** 2
        i_ego = int(np.argmin(d2_ego))
        # Refine projection on adjacent segments
        s_ego = s_cum[i_ego]
        for j in (i_ego - 1, i_ego):
            if 0 <= j < len(pts) - 1:
                vx, vy = diffs[j, 0], diffs[j, 1]
                l2 = vx * vx + vy * vy
                if l2 > 1e-6:
                    t_proj = _clip((-pts[j, 0] * vx - pts[j, 1] * vy) / l2, 0.0, 1.0)
                    px, py = pts[j, 0] + t_proj * vx, pts[j, 1] + t_proj * vy
                    if px * px + py * py <= d2_ego[i_ego] + 1e-4:
                        s_ego = s_cum[j] + t_proj * seg_lens[j]
        self.s_arc = s_cum - s_ego

        # Unit forward tangents at nodes & precomputed segment geometry for fast projection
        tangs = diffs / seg_lens[:, None]
        self.tangents = np.vstack((tangs, tangs[-1:]))
        self._p0x = pts[:-1, 0]
        self._p0y = pts[:-1, 1]
        self._vx = diffs[:, 0]
        self._vy = diffs[:, 1]
        self._segl = seg_lens
        self._inv_l2 = 1.0 / np.maximum(1e-6, self._vx * self._vx + self._vy * self._vy)
        return ds

    def ego_to_sq(self, x_ego: float, y_ego: float) -> tuple[float, float]:
        """Project ego-frame (right, fwd) point onto 2D road spine -> (s_rel_ego, q_right)."""
        dx0 = x_ego - self._p0x
        dy0 = y_ego - self._p0y
        t = np.clip((dx0 * self._vx + dy0 * self._vy) * self._inv_l2, 0.0, 1.0)
        dx = dx0 - t * self._vx
        dy = dy0 - t * self._vy
        j = int(np.argmin(dx * dx + dy * dy))
        segl = float(self._segl[j])
        tx, ty = float(self._vx[j]) / segl, float(self._vy[j]) / segl
        return float(self.s_arc[j] + t[j] * segl), float(dx[j]) * ty - float(dy[j]) * tx

    def sq_to_ego_pose(self, s_val: float, q_val: float) -> tuple[float, float, float, float]:
        """Map (s_rel_ego, q_right) back to ego-frame (x_right, y_fwd, tx, ty)."""
        s_arr = self.s_arc
        if s_val <= s_arr[0]:
            j = 0
            ext = s_val - s_arr[0]
            tx, ty = float(self.tangents[0, 0]), float(self.tangents[0, 1])
            cx, cy = float(self.spine[0, 0]) + ext * tx, float(self.spine[0, 1]) + ext * ty
        elif s_val >= s_arr[-1]:
            j = len(s_arr) - 1
            ext = s_val - s_arr[-1]
            tx, ty = float(self.tangents[j, 0]), float(self.tangents[j, 1])
            cx, cy = float(self.spine[j, 0]) + ext * tx, float(self.spine[j, 1]) + ext * ty
        else:
            j = int(np.searchsorted(s_arr, s_val, side="right")) - 1
            j = max(0, min(j, len(s_arr) - 2))
            ds_seg = max(1e-5, float(s_arr[j + 1] - s_arr[j]))
            u = (s_val - float(s_arr[j])) / ds_seg
            cx = float(self.spine[j, 0]) * (1.0 - u) + float(self.spine[j + 1, 0]) * u
            cy = float(self.spine[j, 1]) * (1.0 - u) + float(self.spine[j + 1, 1]) * u
            dx = float(self.spine[j + 1, 0] - self.spine[j, 0])
            dy = float(self.spine[j + 1, 1] - self.spine[j, 1])
            l = max(1e-5, math.hypot(dx, dy))
            tx, ty = dx / l, dy / l
        # right normal is (ty, -tx)
        return cx + q_val * ty, cy - q_val * tx, tx, ty


class SpineTrack:
    def __init__(self, det, s_ob: float, q_ob: float, s_ego_cum: float, step_idx: int):
        self.s = s_ob
        self.q = q_ob
        is_moto = (int(det.cls_id) == 0) or (float(det.width) < 1.25)
        self.v_s = 2.5 if is_moto else 1.65
        self.v_q = 0.0
        self.max_abs_vq = 0.0
        self.s_world_first = s_ego_cum + s_ob
        self.step_first = step_idx
        self.s_world_last = self.s_world_first
        self.step_last = step_idx
        self._s_hist = deque([(step_idx, self.s_world_first)], maxlen=75)
        self._was_moving = False
        self.Ps = np.array([[0.35, 0.0], [0.0, 0.80]], dtype=np.float64)
        self.Pq = np.array([[0.15, 0.0], [0.0, 0.45]], dtype=np.float64)
        self.cls_probs = np.zeros(3, dtype=np.float64)
        self.cls_probs[int(det.cls_id)] = 1.0
        self.width = float(det.width)
        self.length = float(det.length)
        self.max_length = float(det.length)
        self.hits = 1
        self.missed = 0
        self.p_exist = 0.55
        self.x_ego, self.y_ego, self.tx, self.ty = float(det.x_near), float(det.y_center) + CAM_FWD_M, 0.0, 1.0

    @property
    def cls_id(self) -> int:
        return int(np.argmax(self.cls_probs))

    @property
    def y_center(self) -> float:
        return self.s

    @property
    def v_ob_y(self) -> float:
        return self.v_s

    @property
    def Py(self) -> np.ndarray:
        return self.Ps

    def predict(self, ds_ego: float, spine: LocalRoadSpine, dt: float = DT):
        is_moto = (self.cls_id == 0) or (self.width < 1.25)
        if is_moto and self.missed > 35:
            self.v_s = _clip(0.980 * self.v_s + 0.020 * 1.35, 0.95, 4.5)
        elif (not is_moto) and self.missed > 165 and self.v_s > 1.28 and -2.0 <= self.s <= 6.5:
            # Clamp long-blind (>3.3s) cars/trucks only when close alongside/ahead (-2 <= s <= 6.5) down toward ~1.22 m/s.
            self.v_s = _clip(0.980 * self.v_s + 0.020 * 1.22, 1.22, 2.2)
        elif (not is_moto) and self.length >= 6.5 and 80 <= self.missed <= 180 and -5.0 <= self.s <= -1.0 and self.v_s < 1.50:
            # Prevent under-estimated curve-entry v_s (<1.5) from leaving a long truck's front overhang lagging behind reality.
            self.v_s = min(1.50, self.v_s + 0.008)
        self.s += (self.v_s - ds_ego) * dt
        self.q += self.v_q * dt
        if self.missed > 0:
            self.v_q *= 0.82
        self.x_ego, self.y_ego, self.tx, self.ty = spine.sq_to_ego_pose(self.s, self.q)

        # Check camera frustum observability from 2D projected near face (80 deg FOV)
        y_cam_near = (self.y_ego - 0.35 * self.length) - CAM_FWD_M
        fov_hw = (max(0.5, self.y_ego - CAM_FWD_M) + 0.5) * 0.839
        vis_y = _clip((y_cam_near - 2.6) / 1.2, 0.0, 1.0)
        vis_x = _clip((0.86 * fov_hw - abs(self.x_ego)) / max(0.3, 0.14 * fov_hw), 0.0, 1.0)
        vis_x_mid = _clip((0.55 * fov_hw - abs(self.x_ego)) / max(0.3, 0.15 * fov_hw), 0.0, 1.0)
        y_cam_far = (self.y_ego + 0.35 * self.length) - CAM_FWD_M
        in_fov = vis_y * vis_x
        in_fov_conf = vis_y * vis_x_mid
        dt_span = (self.step_last - self.step_first) * DT
        if self.missed > 0:
            if (self.hits <= 2 and self.missed >= 2) or (self.hits <= 6 and self.missed >= 4 and y_cam_far > 1.8 and abs(self.x_ego) <= 0.85 * fov_hw):
                self.p_exist *= 0.65
            elif (in_fov_conf if self.hits >= 40 else in_fov) > 0.70:
                decay = 0.94 if self.hits >= 10 else 0.78
                self.p_exist *= decay
            elif (not is_moto) and self.hits >= 12 and dt_span >= 0.40:
                if self.hits >= 65 and -3.0 <= self.s < 12.5:
                    max_m = 650
                elif self.hits >= 28 and dt_span >= 0.50 and self.s < 13.5 and in_fov <= 0.15:
                    max_m = 460
                else:
                    max_m = 180 if self.s < 4.5 else 45
                in_plain_ahead = (self.s >= 8.5 and y_cam_near >= 3.8 and abs(self.x_ego) <= 0.65 * fov_hw)
                if (not in_plain_ahead) and self.s < 13.5 and (self.y_ego + 0.5 * self.length) > -2.6 and self.missed <= max_m:
                    # Confirmed vehicle in side/hairpin blind spot: physically persistent while passing
                    self.p_exist = max(0.84, self.p_exist * 0.999)
                else:
                    self.p_exist *= 0.96
            elif is_moto and (
                (self.hits >= 40 and dt_span >= 0.40 and -6.2 <= self.s < 9.5 and (self.y_ego + 0.5 * self.length) > -3.8 and in_fov_conf <= 0.55 and self.missed <= (480 if (-1.5 <= self.s <= 4.5) else 360))
                or (
                    self.hits >= 65 and dt_span >= 0.80
                    and (-11.5 if (self.hits >= 80 and abs(getattr(spine, "_last_kappa_s", 0.0)) >= 0.085 and self.missed >= 80) else (-9.0 if (self.hits >= 80 and self.missed >= 355) else -6.2)) <= self.s < 16.5
                    and in_fov <= 0.15
                    and self.missed <= (
                        750 if (self.hits >= 80 and 0.0 <= self.s < 5.0 and abs(self.q) < 1.75)
                        else (550 if (self.hits >= 80 and (-11.5 if (abs(getattr(spine, "_last_kappa_s", 0.0)) >= 0.085 and self.missed >= 80) else (-9.0 if self.missed >= 355 else 0.0)) <= self.s < 12.0) else 360)
                    )
                )
            ):
                # Confirmed motorcycle entering curve/side blind spot: hold while out of FOV
                self.p_exist = max(0.83, self.p_exist * 0.998)
            elif is_moto and self.hits >= 12 and dt_span >= 0.35 and -1.5 <= self.s < 6.5 and self.missed <= 35:
                # Short 0.7s hold for crossing motorcycles entering the side blind spot
                self.p_exist = max(0.82, self.p_exist * 0.996)
            else:
                self.p_exist *= 0.94 if is_moto else 0.975

        p00, p01, p11 = self.Ps[0, 0], self.Ps[0, 1], self.Ps[1, 1]
        self.Ps[0, 0] = p00 + 2.0 * dt * p01 + dt * dt * p11 + 0.0005
        self.Ps[0, 1] = p01 + dt * p11
        self.Ps[1, 0] = self.Ps[0, 1]
        self.Ps[1, 1] = p11 + (0.65 * dt) ** 2

    def update(self, det, s_meas: float, q_meas: float, spine: LocalRoadSpine, s_ego_cum: float, step_idx: int):
        det_c = int(det.cls_id)
        fov_hw_d = (max(0.5, float(det.y_center)) + 0.5) * 0.839
        partial = (
            (self.hits >= 4 and det_c < self.cls_id and (det.y_center < 5.5 or abs(det.x_near) > 0.55 * fov_hw_d))
            or (self.hits >= 6 and self.cls_id == 0 and det_c > 0 and (det.y_center < 5.0 or abs(det.x_near) > 0.55 * fov_hw_d or float(det.score) < 0.72))
        )
        if not partial:
            oh = np.zeros(3, dtype=np.float64); oh[det_c] = 1.0
            self.cls_probs = 0.75 * self.cls_probs + 0.25 * oh
            aw = 0.35 if float(det.width) >= self.width else 0.06
            al = 0.35 if float(det.length) >= self.length else 0.06
            self.width = (1.0 - aw) * self.width + aw * float(det.width)
            self.length = (1.0 - al) * self.length + al * float(det.length)
            self.max_length = max(self.max_length, self.length)

        edge_moto = (self.cls_id == 0 or self.width < 1.25) and self.hits >= 10 and (float(det.y_center) < 1.6 or abs(float(det.x_near)) > 0.86 * fov_hw_d)
        r_scale = 4.0 if (edge_moto or (self.hits >= 10 and (partial or float(det.score) < 0.36))) else 1.0
        r_scale_s = 1.0 if ((not partial) and float(det.score) >= 0.45 and s_meas < self.s) else r_scale
        sy = self.Ps[0, 0] + r_scale * (0.20 + 0.02 * max(0.0, s_meas)) ** 2
        sy_s = self.Ps[0, 0] + r_scale_s * (0.20 + 0.02 * max(0.0, s_meas)) ** 2
        k0, k1 = self.Ps[0, 0] / sy_s, self.Ps[1, 0] / sy
        inn_s = s_meas - self.s
        is_moto_pre = (self.cls_id == 0) or (self.width < 1.25)
        car_cropped = (not is_moto_pre) and self.hits >= 15 and (float(det.y_center) < 5.2 or abs(float(det.x_near)) > 0.65 * fov_hw_d)
        if is_moto_pre and float(det.score) >= 0.50 and inn_s < -0.5:
            k0 = max(k0, 0.35)
        elif car_cropped and inn_s > 0.0:
            k0 = min(k0, 0.05)
        self.s += k0 * inn_s
        is_moto = (self.cls_id == 0) or (self.width < 1.25)
        self.s_world_last = s_ego_cum + self.s
        self.step_last = step_idx
        self._s_hist.append((step_idx, self.s_world_last))
        dt_span = (self.step_last - self.step_first) * DT
        dt_win = (self._s_hist[-1][0] - self._s_hist[0][0]) * DT
        if (not is_moto) and self.hits >= 40 and self.v_s >= 1.0:
            self._was_moving = True
        if (not is_moto) and dt_win >= 0.70 and self.hits >= 15:
            v_avg = (self._s_hist[-1][1] - self._s_hist[0][1]) / dt_win
            if (not self._was_moving) and v_avg < 0.42 and s_meas < 15.0:
                self.v_s = 0.95
            elif self._was_moving and dt_win >= 1.35 and v_avg < 0.30 and 7.8 <= s_meas < 15.5 and float(det.score) >= 0.60:
                # Only decelerate an established moving vehicle when well clear of perspective/FOV cropping
                self.v_s = max(0.95, 0.88 * self.v_s)
            elif v_avg >= 0.45:
                self.v_s = _clip(0.35 * (self.v_s + k1 * inn_s) + 0.65 * v_avg, 1.25, 1.78)
            else:
                self.v_s = _clip(self.v_s + k1 * inn_s, 1.25, 1.80)
        elif not is_moto:
            self.v_s = _clip(self.v_s + k1 * inn_s, 1.35, 1.80)
        else:
            v_cand = self.v_s + k1 * inn_s
            if dt_win >= 0.80 and self.hits >= 25 and (not edge_moto) and float(det.score) >= 0.55:
                v_avg = (self._s_hist[-1][1] - self._s_hist[0][1]) / dt_win
                v_cand = 0.55 * v_cand + 0.45 * _clip(v_avg, 0.95, 4.8)
            self.v_s = _clip(v_cand, 0.90, 5.2)
        p00, p01, p10, p11 = self.Ps[0, 0], self.Ps[0, 1], self.Ps[1, 0], self.Ps[1, 1]
        self.Ps[0, 0], self.Ps[0, 1] = (1.0 - k0) * p00, (1.0 - k0) * p01
        self.Ps[1, 0], self.Ps[1, 1] = p10 - k1 * p00, max(0.03, p11 - k1 * p01)

        kq = 0.25 if abs(q_meas - self.q) < 1.2 else 0.08
        if float(det.score) < 0.36 and self.hits >= 10:
            kq *= 0.25
        if not is_moto:
            if self.hits >= 15 and (float(det.y_center) < 5.2 or abs(float(det.x_near)) > 0.65 * fov_hw_d):
                kq = min(kq, 0.02)
            self.q = (1.0 - kq) * self.q + kq * q_meas
            self.v_q = 0.0
        else:
            dq = q_meas - self.q
            kq_m = 0.0 if (self.hits >= 10 and abs(float(det.x_near)) > 1.05 * fov_hw_d) else (0.08 if (edge_moto or float(det.score) < 0.40) else (0.45 if abs(dq) >= 1.0 else 0.38))
            self.q += kq_m * dq
            if not edge_moto:
                self.v_q = _clip(0.82 * self.v_q + 0.18 * _clip(dq / 0.10, -1.60, 1.60), -1.60, 1.60)
                self.max_abs_vq = max(0.992 * getattr(self, "max_abs_vq", 0.0), abs(self.v_q))
            else:
                self.v_q *= 0.82

        self.x_ego, self.y_ego, self.tx, self.ty = spine.sq_to_ego_pose(self.s, self.q)
        self.p_exist = min(1.0, self.p_exist + 0.32 * (1.0 - self.p_exist) + 0.08)
        self.hits += 1
        self.missed = 0


class OdomSpineTracker:
    GHOST_MIN_MISSED = 60      # 이만큼(프레임) 못 본 트랙만 유령 후보
    GHOST_Q_TOL = 1.2          # 새 트랙과 횡위치 차이 (m)
    GHOST_S_AHEAD = 8.0        # 새 트랙이 이 거리(m) 안쪽 앞에 있으면 같은 차량으로 판단

    def __init__(self):
        self.spine = LocalRoadSpine()
        self.tracks: list[SpineTrack] = []
        self.s_ego_cum = 0.0
        self.step_idx = 0

    def step(self, dets, speed_mps: float, steering_deg: float, perc) -> list[SpineTrack]:
        ds_step = self.spine.step(speed_mps, steering_deg, perc, DT)
        a0, b0 = float(perc.poly_coeffs[0]), float(perc.poly_coeffs[1])
        denom = math.hypot(1.0, b0)
        kappa_s = _clip(2.0 * a0 / (denom * denom * denom), -0.14, 0.14)
        q_ego = float(getattr(perc, "q_ego_nn", 0.0))
        v_ego_s = speed_mps / (_clip(1.0 - kappa_s * q_ego, 0.65, 1.45) * denom)
        self.s_ego_cum += v_ego_s * DT
        self.step_idx += 1
        self.spine._last_kappa_s = kappa_s
        for tr in self.tracks:
            tr.predict(v_ego_s, self.spine, DT)
            tr.missed += 1

        used = set()
        for d in dets:
            x_hull = float(d.x_near)
            y_hull = float(d.y_center) + CAM_FWD_M
            s_m, q_m = self.spine.ego_to_sq(x_hull, y_hull)

            best_idx, best_cost = -1, 1e9
            for idx, tr in enumerate(self.tracks):
                if idx in used:
                    continue
                if ((int(d.cls_id) == 0) != (tr.cls_id == 0)) and (tr.missed > 8 or float(d.score) < 0.45):
                    continue
                dq, ds = abs(q_m - tr.q), abs(s_m - tr.s)
                dx_e, dy_e = abs(x_hull - tr.x_ego), abs(y_hull - tr.y_ego)
                if (dq < 1.5 and ds < 3.5) or (dx_e < 1.8 and dy_e < 3.5):
                    cost = dq * 2.0 + ds
                    if cost < best_cost:
                        best_cost, best_idx = cost, idx
            if best_idx >= 0:
                self.tracks[best_idx].update(d, s_m, q_m, self.spine, self.s_ego_cum, self.step_idx)
                used.add(best_idx)
            elif d.y_center <= 23.0:
                # Reject weak off-FOV border hallucinations or badly spine-mismatched low-conf flashes
                if float(d.score) < 0.42 and abs(x_hull) > (max(0.5, float(d.y_center)) + 0.8) * 0.839 + 0.50:
                    continue
                if float(d.score) < 0.45 and abs(q_m - float(d.q_center)) > 1.50:
                    continue
                is_dup = any(
                    tr.hits >= 15 and tr.cls_id >= 1
                    and abs(s_m - tr.s) <= (0.5 * tr.length + 0.9)
                    and abs(q_m - tr.q) <= (0.5 * tr.width + 0.45)
                    for tr in self.tracks
                )
                if not is_dup:
                    self.tracks.append(SpineTrack(d, s_m, q_m, self.s_ego_cum, self.step_idx))

        kept = []
        for tr in self.tracks:
            is_m_tr = (tr.cls_id == 0) or (tr.width < 1.25)
            rear_cut = -11.5 if (is_m_tr and tr.hits >= 80 and abs(kappa_s) >= 0.085 and tr.missed >= 80) else -5.2
            if tr.p_exist >= 0.25 and ((tr.s + 0.5 * tr.length) > rear_cut or (tr.y_ego + 0.5 * tr.length) > -3.8) and tr.s < 24.0:
                kept.append(tr)
        # 유령 트랙 제거 (12/7 조장 추가): 오래 못 본(coasting) 트랙이 있는데 같은 종류의 차량이
        # 비슷한 횡위치·바로 앞에서 새 트랙으로 다시 잡히면, 같은 차량을 두 번 들고 있는 것이다.
        # 오래된 트랙은 추정 속도가 틀려 뒤처진 위치에 남고, 안전 여유가 커져 차를 도로 끝으로 밀어낸다(seed 43).
        fresh = [t for t in kept if t.missed == 0 and t.hits >= 3]
        def _is_moto(t):
            return (t.cls_id == 0) or (t.width < 1.25)
        def _is_ghost_dup(tr):
            if tr.missed >= self.GHOST_MIN_MISSED:
                if any(
                    f is not tr and _is_moto(f) == _is_moto(tr)
                    and abs(f.q - tr.q) <= self.GHOST_Q_TOL
                    and -1.0 <= (f.s - tr.s) <= self.GHOST_S_AHEAD
                    for f in fresh
                ):
                    return True
            if (not _is_moto(tr)) and tr.missed >= 15 and tr.hits <= 35 and tr.s >= 6.0:
                fov_hw_t = (max(0.5, tr.y_ego - CAM_FWD_M) + 0.5) * 0.839
                if abs(tr.x_ego) <= 0.72 * fov_hw_t and any(
                    f is not tr and (not _is_moto(f))
                    and abs(f.s - tr.s) <= 3.5 and abs(f.q - tr.q) <= 3.6
                    for f in fresh
                ):
                    return True
            return False
        kept = [tr for tr in kept if not _is_ghost_dup(tr)]
        kept.sort(key=lambda t: (t.missed, -t.p_exist))
        self.tracks = kept[:14]
        return self.tracks

    def clear_coasted(self):
        self.tracks = [t for t in self.tracks if t.missed == 0]
