"""Neural Perspective Perception (ONNX) + Geometric BEV-Seg Hybrid Estimator."""
from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

IMG_W = 320
IMG_H = 180
CROP_TOP = 20
HFOV_DEG = 80.0
CAM_HEIGHT_M = 1.5
CAM_FORWARD_OFFSET_M = 1.2
CAR_FRONT_FROM_HULL_M = 2.6
FX = (IMG_W * 0.5) / math.tan(math.radians(HFOV_DEG * 0.5))
FY = FX
CAM_PITCH_DOWN_RAD = math.radians(8.0)
HORIZON_V = IMG_H * 0.5 - FY * math.tan(CAM_PITCH_DOWN_RAD)

ROAD_Y_K = np.array([2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 25.0], dtype=np.float64)


def _clip_f(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


@dataclass
class ObstacleBox:
    """Detected obstacle footprint in road-relative (y_fwd, q_lateral) coordinates."""
    y_near: float
    y_far: float
    q_min: float
    q_max: float
    q_center: float
    width: float
    area_px: int
    x_near: float = 0.0
    cls_id: int = 1        # 0=moto, 1=car, 2=truck
    score: float = 1.0
    length: float = 4.4
    y_center: float = 0.0
    sin_beta: float = 0.0
    cos_beta: float = 1.0
    v_ob_s: float = 0.0
    v_ob_q: float = 0.0
    has_vel: bool = False


@dataclass
class TrafficLightState:
    state: str
    pole_dist_est: float | None
    stop_line_y: float | None
    red_area: int
    green_area: int


@dataclass
class RoadPerception:
    half_width_est: float
    poly_coeffs: np.ndarray     # [a, b, c] for x = a*y^2 + b*y + c
    curvature: float
    confidence: float
    obstacles: list[ObstacleBox]
    traffic_light: TrafficLightState
    q_ego_nn: float = 0.0
    b0_nn: float = 0.0
    y_samples_cnt: int = 0
    y_max_sample: float = 25.0
    road_x_k: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float64))
    road_valid_k: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float64))
    road_cov: float = 1.0
    near_road_cov: float = 1.0


class PerspectivePerception:
    """Lightweight ONNX PerspectiveNet + Geometric BEV-Seg Hybrid Estimator."""

    def __init__(self, onnx_path: str | Path, num_threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        inp_names = [i.name for i in self.sess.get_inputs()]
        self.inp_name = inp_names[0]
        self._has_prev_f8 = ("prev_f8" in inp_names)
        self._f8_ring: deque[np.ndarray] = deque(maxlen=4)

        # Build fast lookup maps from 80x160 seg grid -> metric BEV (200x200)
        self.bev_w, self.bev_h = 200, 200
        self.x_min, self.x_max = -10.0, 10.0
        self.y_min, self.y_max = 2.0, 32.0
        self.dx = (self.x_max - self.x_min) / self.bev_w
        self.dy = (self.y_max - self.y_min) / self.bev_h
        self._row_y = np.array([self.y_max - (r + 0.5) * self.dy for r in range(self.bev_h)], dtype=np.float32)
        self._col_x = np.array([self.x_min + (c + 0.5) * self.dx for c in range(self.bev_w)], dtype=np.float32)

        self._map_u_seg, self._map_v_seg, self._valid_mask = self._build_ipm_seg_maps()
        self._sample_rows = [
            r for r in range(self.bev_h - 2, 14, -3)
            if 2.0 <= float(self._row_y[r]) <= 20.0 and np.count_nonzero(self._valid_mask[r]) >= 12
        ]
        self._sample_rows_arr = np.array(self._sample_rows, dtype=np.intp)
        self._sample_y = np.array([float(self._row_y[r]) for r in self._sample_rows], dtype=np.float64)
        self._sr_map_u = self._map_u_seg[self._sample_rows_arr]
        self._sr_map_v = self._map_v_seg[self._sample_rows_arr]
        self._sr_valid = self._valid_mask[self._sample_rows_arr]
        self._sr_vcols = [(int(np.flatnonzero(row)[0]), int(np.flatnonzero(row)[-1])) for row in self._sr_valid]

        self._stop_rows = np.array(
            [r for r in range(self.bev_h - 1, -1, -2) if 2.0 <= float(self._row_y[r]) <= 26.0],
            dtype=np.intp,
        )
        self._stop_map_u = self._map_u_seg[self._stop_rows]
        self._stop_map_v = self._map_v_seg[self._stop_rows]
        self._stop_y = self._row_y[self._stop_rows]

        self._half_width_ema = 4.3
        self._hw_samples = []
        self._hw_locked = False
        self._prev_poly = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._frame_idx = 0

    def _build_ipm_seg_maps(self):
        cols = np.arange(self.bev_w, dtype=np.float32)
        rows = np.arange(self.bev_h, dtype=np.float32)
        gc, gr = np.meshgrid(cols, rows)
        x_right = self.x_min + (gc + 0.5) * self.dx
        y_fwd = self.y_max - (gr + 0.5) * self.dy
        cp, sp = math.cos(CAM_PITCH_DOWN_RAD), math.sin(CAM_PITCH_DOWN_RAD)
        y_cam = y_fwd * cp + CAM_HEIGHT_M * sp
        z_cam = y_fwd * sp - CAM_HEIGHT_M * cp
        u = IMG_W * 0.5 + FX * (x_right / y_cam)
        v = IMG_H * 0.5 - FY * (z_cam / y_cam)
        valid = (u >= 1.0) & (u <= IMG_W - 2.0) & (v >= 64.5) & (v <= IMG_H - 1.5)
        return (u * 0.5).astype(np.float32), ((v - CROP_TOP) * 0.5).astype(np.float32), valid

    @staticmethod
    def _decode_centernet(hm_prob: np.ndarray, reg: np.ndarray, score_thr: float = 0.30, top_k: int = 12, is_v2: bool = False):
        p = np.pad(hm_prob, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-1e9)
        max3 = np.maximum.reduce([
            p[:, 0:-2, 0:-2], p[:, 0:-2, 1:-1], p[:, 0:-2, 2:],
            p[:, 1:-1, 0:-2], p[:, 1:-1, 1:-1], p[:, 1:-1, 2:],
            p[:, 2:,   0:-2], p[:, 2:,   1:-1], p[:, 2:,   2:],
        ])
        c_idx, y_idx, x_idx = np.nonzero((hm_prob == max3) & (hm_prob >= score_thr))
        if len(c_idx) == 0:
            return []
        scores = hm_prob[c_idx, y_idx, x_idx]
        dets = []
        l_min_tbl = (1.85, 4.3, 6.6)
        has_vel = is_v2 and (reg.shape[0] >= 9)
        for k in np.argsort(-scores)[:top_k]:
            c, iy, ix = int(c_idx[k]), int(y_idx[k]), int(x_idx[k])
            r = reg[:, iy, ix]
            x_cam = float(r[0])
            w = _clip_f(float(r[2]), 0.55, 2.95)
            l = max(l_min_tbl[c], _clip_f(float(r[3]), 1.5, 13.0))
            if is_v2:
                y_fwd = float(3.0 * math.sinh(_clip_f(float(r[1]), -1.3, 3.05)))
                if y_fwd < -4.0 or y_fwd > 30.0 or (y_fwd + 0.5 * l) < 0.8:
                    continue
            else:
                y_fwd = float(math.exp(_clip_f(float(r[1]), -0.4, 3.6)))
                if y_fwd < 0.7 or y_fwd > 30.0:
                    continue
            if any(
                abs(x_cam - d["x_cam"]) < 0.70 * max(w, d["width"]) + 0.35
                and abs(y_fwd - d["y_fwd"]) < 0.65 * max(l, d["length"]) + 0.80
                for d in dets
            ):
                continue
            sb, cb = _clip_f(float(r[4]), -1.0, 1.0), _clip_f(float(r[5]), -1.0, 1.0)
            norm_b = max(1e-4, math.hypot(sb, cb))
            dets.append(dict(
                cls_id=c, score=float(scores[k]), x_cam=x_cam, y_fwd=y_fwd,
                width=w, length=l, sin_beta=sb / norm_b, cos_beta=cb / norm_b,
                y_near=y_fwd - max(0.3, float(r[6])),
                v_ob_s=float(r[7]) if has_vel else 0.0,
                v_ob_q=float(r[8]) if has_vel else 0.0,
                has_vel=has_vel,
            ))
        return dets

    @staticmethod
    def _detect_traffic_light(rgb: np.ndarray, stop_prob_bev: np.ndarray | None = None,
                              q_grid: np.ndarray | None = None, hw: float = 4.3,
                              row_y: np.ndarray | None = None) -> TrafficLightState:
        """Emissive traffic light detector + neural stop-line localization."""
        roi = rgb[20:63, 70:318]
        r, g, b = roi[:, :, 0].astype(np.int16), roi[:, :, 1].astype(np.int16), roi[:, :, 2].astype(np.int16)
        red_mask = ((r > 155) & (g < 50) & (b < 50) & ((r - g) > 110) & ((r - b) > 110)).astype(np.uint8)
        grn_mask = ((g > 155) & (r < 50) & (b < 75) & ((g - r) > 105) & ((g - b) > 85)).astype(np.uint8)

        def best_blob(mask):
            if not np.any(mask):
                return 0, None
            n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
            best_area, best_v = 0, None
            for i in range(1, n_lbl):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if 5 <= area <= 220 and stats[i, cv2.CC_STAT_WIDTH] <= 24 and stats[i, cv2.CC_STAT_HEIGHT] <= 18 and area > best_area:
                    best_area, best_v = area, 20.0 + float(centroids[i, 1])
            return best_area, best_v

        red_area, red_v = best_blob(red_mask)
        grn_area, grn_v = best_blob(grn_mask)
        state = "RED" if (red_area >= 5 and red_area >= grn_area) else ("GREEN" if grn_area >= 4 else "NONE")
        v_hit = red_v if state == "RED" else (grn_v if state == "GREEN" else None)
        pole_dist = _clip_f(1.47 * FY / (HORIZON_V - v_hit), 8.0, 75.0) if (v_hit is not None and v_hit < HORIZON_V - 1.5) else None

        stop_line_y = None
        if stop_prob_bev is not None and q_grid is not None and row_y is not None:
            row_hit = (stop_prob_bev * (np.abs(q_grid) <= (hw - 0.35))).sum(axis=1)
            idx = np.flatnonzero(row_hit >= 8.0)
            if len(idx) > 0:
                stop_line_y = float(row_y[idx[0]])

        return TrafficLightState(state=state, pole_dist_est=pole_dist, stop_line_y=stop_line_y, red_area=red_area, green_area=grn_area)

    def _extract_ipm_centerline_samples(self, seg_p: np.ndarray):
        """Extract vehicle-masked IPM road centerline observations and width estimates."""
        veh_p = np.maximum.reduce([seg_p[3], seg_p[4], seg_p[5]])
        sr_3ch = cv2.remap(
            np.stack([seg_p[0], seg_p[1], veh_p], axis=-1),
            self._sr_map_u, self._sr_map_v,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0),
        )
        road_raw = (sr_3ch[:, :, 0] > 0.45) | (sr_3ch[:, :, 1] > 0.40)
        veh_s = sr_3ch[:, :, 2] > 0.35
        row_road_m = self._sr_valid & road_raw
        all_m = self._sr_valid & (road_raw | veh_s)
        lane_m = (sr_3ch[:, :, 1] > 0.40) & (~veh_s)
        has_road = np.any(row_road_m, axis=1)
        all_cnt = np.count_nonzero(all_m, axis=1)
        rr_b = np.ascontiguousarray(row_road_m, dtype=np.uint8).tobytes()
        all_b = np.ascontiguousarray(all_m, dtype=np.uint8).tobytes()
        mk_b = np.ascontiguousarray(lane_m, dtype=np.uint8).tobytes()
        veh_b = np.ascontiguousarray(veh_s, dtype=np.uint8).tobytes()
        w_row = self.bev_w

        pa, pb, pc = float(self._prev_poly[0]), float(self._prev_poly[1]), float(self._prev_poly[2])
        inv_dx = 1.0 / self.dx
        hw_px = self._half_width_ema * inv_dx
        exp_cols = (pa * (self._sample_y * self._sample_y) + pb * self._sample_y + pc - self.x_min) * inv_dx

        ys_obs, xs_obs, ws_obs, widths_obs = [], [], [], []
        for i in range(len(self._sample_rows_arr)):
            if not has_road[i] or int(all_cnt[i]) < 15:
                continue
            off = i * w_row
            ra = all_b[off:off + w_row]
            rrr = rr_b[off:off + w_row]
            exp_col = float(exp_cols[i])
            best_c0 = best_c1 = -1
            best_sc = -1e9
            pos = ra.find(b"\x01")
            while pos != -1:
                c0 = pos
                c1 = c0
                while True:
                    gap = ra.find(b"\x01", c1 + 1, min(w_row, c1 + 5))
                    if gap == -1:
                        break
                    c1 = gap
                span = c1 - c0 + 1
                if span >= 12:
                    r_cnt = rrr[c0:c1 + 1].count(b"\x01")
                    if r_cnt >= max(5, int(0.30 * span)):
                        sc = r_cnt - 0.35 * abs(0.5 * (c0 + c1) - exp_col)
                        if sc > best_sc:
                            best_sc = sc
                            best_c0, best_c1 = c0, c1
                pos = ra.find(b"\x01", c1 + 5)
            if best_c0 < 0:
                continue

            c0, c1 = best_c0, best_c1
            y_m = float(self._sample_y[i])
            c_min, c_max = self._sr_vcols[i]
            left_clip, right_clip = (c0 <= c_min + 2), (c1 >= c_max - 2)
            span_px = c1 - c0
            slope = _clip_f(2.0 * pa * y_m + pb, -2.4, 2.4)
            tilt = min(2.60, math.hypot(1.0, slope))

            m_lo, m_hi = max(c0, int(exp_col - 1.6 * inv_dx)), min(c1, int(exp_col + 1.6 * inv_dx))
            mark_mid = None
            if m_hi >= m_lo:
                mk_sl = mk_b[off + m_lo:off + m_hi + 1]
                mk_cnt = mk_sl.count(b"\x01")
                if 1 <= mk_cnt <= 7:
                    target_k = mk_cnt >> 1
                    p_k = -1
                    for _ in range(target_k + 1):
                        p_k = mk_sl.find(b"\x01", p_k + 1)
                    mark_mid = float(m_lo + p_k)

            vr = veh_b[off:off + w_row]
            l_ok = (b"\x01" not in vr[c0:min(c1, c0 + 6)])
            r_ok = (b"\x01" not in vr[max(c0, c1 - 5):c1 + 1])
            unclipped_ok = (not left_clip) and (not right_clip) and (6.4 * inv_dx <= span_px <= (12.5 * tilt + 2.0) * inv_dx)

            if unclipped_ok and l_ok and r_ok:
                ys_obs.append(y_m)
                xs_obs.append(self.x_min + (0.5 * (c0 + c1) + 0.5) * self.dx)
                ws_obs.append(1.0)
                if not self._hw_locked and 6.0 <= y_m <= 16.0 and abs(slope) < 0.25:
                    w_obs = 0.5 * span_px * self.dx / tilt
                    if 3.5 <= w_obs <= 5.1:
                        widths_obs.append(w_obs)
            elif mark_mid is not None:
                ys_obs.append(y_m)
                xs_obs.append(self.x_min + (mark_mid + 0.5) * self.dx)
                ws_obs.append(0.8 if unclipped_ok else 0.75)
            elif right_clip and (not left_clip) and l_ok:
                ys_obs.append(y_m)
                xs_obs.append(self.x_min + (c0 + hw_px * tilt + 0.5) * self.dx)
                ws_obs.append(0.45)
            elif left_clip and (not right_clip) and r_ok:
                ys_obs.append(y_m)
                xs_obs.append(self.x_min + (c1 - hw_px * tilt + 0.5) * self.dx)
                ws_obs.append(0.45)
        return ys_obs, xs_obs, ws_obs, widths_obs

    def _update_half_width(self, widths_obs: list[float], hw_nn: float) -> float:
        if not self._hw_locked:
            if len(widths_obs) >= 6:
                self._hw_samples.append(_clip_f(float(np.median(widths_obs)), 3.6, 5.0))
            elif self._frame_idx <= 40:
                self._hw_samples.append(hw_nn)
            if self._hw_samples:
                self._half_width_ema = float(np.median(self._hw_samples[-45:]))
            if self._frame_idx >= 100 and len(self._hw_samples) >= 35:
                self._hw_locked = True
        return self._half_width_ema

    def _fuse_centerline_samples(self, ys_obs, xs_obs, ws_obs, rx_nn, rv_nn, road_cov: float):
        all_y, all_x, all_w = [], [], []
        valid_nn_k = [k for k in range(len(ROAD_Y_K)) if rv_nn[k] > 0.45]
        if (road_cov >= 0.035 or len(ys_obs) >= 2) and len(valid_nn_k) >= 2:
            nn_yk, nn_xk = ROAD_Y_K[valid_nn_k], rx_nn[valid_nn_k]
            for k in valid_nn_k:
                all_y.append(float(ROAD_Y_K[k]))
                all_x.append(float(rx_nn[k]))
                all_w.append(1.2 * float(rv_nn[k]))
            max_nn_y = float(nn_yk[-1]) + 0.5
            for yv, xv, wv in zip(ys_obs, xs_obs, ws_obs):
                if yv <= min(14.0, max_nn_y) and abs(xv - float(np.interp(yv, nn_yk, nn_xk))) <= 1.25:
                    all_y.append(yv)
                    all_x.append(xv)
                    all_w.append(0.95 * wv)
        else:
            all_y.extend(ys_obs)
            all_x.extend(xs_obs)
            all_w.extend(ws_obs)
        return np.asarray(all_y, dtype=np.float64), np.asarray(all_x, dtype=np.float64), np.asarray(all_w, dtype=np.float64), valid_nn_k

    def _decode_obstacles(self, hm_p, reg, coeffs, hw: float, curvature: float, road_cov: float,
                          ys_cnt: int, rx_nn, valid_nn_k) -> list[ObstacleBox]:
        a, b, c = coeffs
        is_v2 = self._has_prev_f8 or (reg.shape[0] >= 9)
        det_thr = 0.70 if (road_cov < 0.035 and ys_cnt < 2) else (0.35 if is_v2 else 0.30)
        dets = self._decode_centernet(hm_p, reg, score_thr=det_thr, top_k=12, is_v2=is_v2)
        use_nn_ref = (len(valid_nn_k) >= 3) and road_cov >= 0.045 and curvature >= 0.035
        nn_yk = ROAD_Y_K[valid_nn_k] if use_nn_ref else None
        nn_xk = rx_nn[valid_nn_k] if use_nn_ref else None
        w_nn_r = 0.55 * min(1.0, max(0.0, (curvature - 0.035) / 0.045)) if use_nn_ref else 0.0

        obstacles = []
        for d in dets:
            yf = d["y_fwd"]
            fov_x_lim = (yf + 1.0) * 0.839 + 0.55 * d["length"]
            xc = _clip_f(d["x_cam"], -fov_x_lim, fov_x_lim)
            x_road_c = a * yf * yf + b * yf + c
            if nn_yk is not None and yf <= min(9.5, float(nn_yk[-1])):
                x_road_c = (1.0 - w_nn_r) * x_road_c + w_nn_r * float(np.interp(yf, nn_yk, nn_xk))
            slope_f = 2.0 * a * yf + b
            q_raw = (xc - x_road_c) / math.hypot(1.0, slope_f)
            if abs(q_raw) > hw + 1.80:
                continue
            q_max_road = max(0.5, hw - 0.5 * d["width"] - 0.10)
            q_c = _clip_f(q_raw, -q_max_road, q_max_road)
            theta_rel = math.atan2(d["sin_beta"], d["cos_beta"]) - math.atan(slope_f)
            eff_half_w = _clip_f(0.5 * (abs(math.cos(theta_rel)) * d["width"] + abs(math.sin(theta_rel)) * min(d["length"], 5.0)), 0.32, 1.85)
            obstacles.append(
                ObstacleBox(
                    y_near=max(-5.0, d["y_near"]) if is_v2 else max(0.5, d["y_near"]), y_far=yf + 0.5 * d["length"],
                    q_min=q_c - eff_half_w, q_max=q_c + eff_half_w, q_center=q_c,
                    width=d["width"], area_px=int(d["score"] * 100), x_near=xc,
                    cls_id=d["cls_id"], score=d["score"], length=d["length"],
                    y_center=yf, sin_beta=d["sin_beta"], cos_beta=d["cos_beta"],
                    v_ob_s=d["v_ob_s"], v_ob_q=d["v_ob_q"], has_vel=d["has_vel"],
                )
            )
        obstacles.sort(key=lambda o: o.y_near)
        return obstacles

    def process(self, rgb: np.ndarray) -> RoadPerception:
        self._frame_idx += 1
        inp = np.ascontiguousarray(rgb[CROP_TOP:].transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
        if self._has_prev_f8:
            prev_f8 = self._f8_ring[0] if self._f8_ring else np.zeros((1, 96, 20, 40), dtype=np.float32)
            seg_l, hm_l, reg_o, road_o, f8_out = self.sess.run(None, {self.inp_name: inp, "prev_f8": prev_f8})
            self._f8_ring.append(f8_out)
        else:
            seg_l, hm_l, reg_o, road_o = self.sess.run(None, {self.inp_name: inp})

        seg_p = _sigmoid(seg_l[0])  # (6, 80, 160): road, lane, stop, moto, car, truck
        hm_p = _sigmoid(hm_l[0])    # (3, 40, 80)
        reg, road_vec = reg_o[0], road_o[0]

        rx_nn, rv_nn = road_vec[:8].astype(np.float64), _sigmoid(road_vec[8:16]).astype(np.float64)
        hw_nn = _clip_f(float(road_vec[16]), 3.6, 5.0)
        q_ego_nn, b0_nn = float(road_vec[17]), float(road_vec[18])

        ys_obs, xs_obs, ws_obs, widths_obs = self._extract_ipm_centerline_samples(seg_p)
        hw = self._update_half_width(widths_obs, hw_nn)
        road_cov = float(np.mean(seg_p[0, 35:] > 0.40))
        near_road_cov = float(np.mean(seg_p[0, 62:] > 0.40))

        y_arr, x_arr, w_arr, valid_nn_k = self._fuse_centerline_samples(ys_obs, xs_obs, ws_obs, rx_nn, rv_nn, road_cov)
        coeffs = self._fit_centerline(y_arr, x_arr, w_arr, hw)
        a, b, c = coeffs

        curvature = float(max(
            max(abs(2.0 * a) / ((1.0 + (2.0 * a * ye + b) ** 2) ** 1.5) for ye in (0.0, 3.0, 6.0, 12.0)),
            abs(2.0 * a) / max(1.16, (1.0 + b * b) ** 1.25),
        ))

        stop_bev, q_stop_grid = None, None
        if np.any(seg_p[2] > 0.45):
            center_by_row = (a * self._stop_y * self._stop_y + b * self._stop_y + c)[:, None]
            slopes_row = 2.0 * a * self._stop_y + b
            q_stop_grid = (self._col_x[None, :] - center_by_row) / np.sqrt(1.0 + slopes_row * slopes_row)[:, None]
            stop_bev = cv2.remap(seg_p[2], self._stop_map_u, self._stop_map_v, interpolation=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.45
        tl = self._detect_traffic_light(rgb, stop_bev, q_stop_grid, hw, self._stop_y)

        obstacles = self._decode_obstacles(hm_p, reg, coeffs, hw, curvature, road_cov, len(ys_obs), rx_nn, valid_nn_k)
        return RoadPerception(
            half_width_est=hw, poly_coeffs=coeffs, curvature=curvature,
            confidence=min(1.0, len(ys_obs) / 25.0), obstacles=obstacles, traffic_light=tl,
            q_ego_nn=q_ego_nn, b0_nn=b0_nn, y_samples_cnt=len(ys_obs),
            y_max_sample=max(ys_obs) if ys_obs else (float(ROAD_Y_K[rv_nn > 0.5].max()) if np.any(rv_nn > 0.5) else 25.0),
            road_x_k=rx_nn, road_valid_k=rv_nn, road_cov=road_cov, near_road_cov=near_road_cov,
        )

    def _fit_centerline(self, y_samples: np.ndarray, x_center: np.ndarray, w_in: np.ndarray, hw: float) -> np.ndarray:
        prev_a, prev_b, prev_c = self._prev_poly
        c_bound = (hw + 0.55) * min(2.4, math.hypot(1.0, float(prev_b)))
        n = len(y_samples)
        if n < 3:
            relaxed = np.array([prev_a * 0.98, prev_b * 0.98, _clip_f(prev_c * 0.98, -c_bound, c_bound)], dtype=np.float64)
            self._prev_poly = relaxed
            return relaxed

        if n >= 6:
            x0 = float(x_center[int(np.argmin(y_samples))])
            span_x = np.abs(x_center - x0)
            steep = (abs(float(prev_b)) > 0.80) or bool(np.any((y_samples <= 6.5) & (span_x >= 1.8)))
            in_arc = (span_x <= (3.4 if steep else 5.5)) & ((y_samples <= 12.0) if steep else np.ones(n, dtype=bool))
            if int(in_arc.sum()) >= 5:
                y_samples, x_center, w_in = y_samples[in_arc], x_center[in_arc], w_in[in_arc]
                n = len(y_samples)

        base_w = w_in / (0.18 + 0.05 * y_samples + 0.025 * y_samples * y_samples)
        X = np.column_stack((y_samples * y_samples, y_samples, np.ones_like(y_samples)))
        reg_a = 18.0 if n >= 10 else 50.0
        reg_b = 1.6 if n >= 10 else 5.5
        reg_c = 1.2 if np.any(y_samples <= 5.5) else 7.0

        weights = base_w.copy()
        coeffs = self._prev_poly.copy()
        for it in range(2 if n >= 8 else 1):
            WX = X * weights[:, None]
            H = X.T @ WX
            g = WX.T @ x_center
            H[0, 0] += reg_a
            H[1, 1] += reg_b
            H[2, 2] += reg_c
            g[0] += reg_a * prev_a * 0.98
            g[1] += reg_b * prev_b
            g[2] += reg_c * _clip_f(prev_c, -c_bound, c_bound)
            try:
                coeffs = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                coeffs = self._prev_poly.copy()
                break
            if it == 0:
                res = np.abs(X @ coeffs - x_center)
                weights = base_w * np.minimum(1.0, 0.60 / np.maximum(res, 1e-3))

        coeffs[1] = _clip_f(float(coeffs[1]), -2.60, 2.60)
        a_cap = min(0.110, 0.056 * (1.0 + 0.55 * float(coeffs[1]) ** 2))
        coeffs[0] = _clip_f(float(coeffs[0]), -a_cap, a_cap)
        c_b_new = (hw + 0.55) * min(2.4, math.hypot(1.0, float(coeffs[1])))
        coeffs[2] = _clip_f(float(coeffs[2]), -c_b_new, c_b_new)
        coeffs = 0.75 * coeffs + 0.25 * self._prev_poly
        self._prev_poly = coeffs
        return coeffs
