"""도로 좌표 하나로 물리·두 시점의 영상·채점 장면을 만든다."""
import math
import time
import numpy as np
from assignment3_scene import (RoadGeometry, road_markings, start_line_markings, uniform_obstacles, place_signal,
                               streetlight_layout, normalize_track, OBSTACLE_COUNT, OBSTACLE_GAP,
                               OBSTACLE_SIZE_RANGE, APPROACH_DISTANCE, WAIT_STEPS, SPAWN_CLEARANCE,
                               OBSTACLE_LATERAL_BANDS, HALF_WIDTH_RANGE, TRACK_LENGTH, WEATHERS, vehicle_top_polygons,
                               OBSTACLE_SPEED_KMH,TRAFFIC_CLEARANCE,TRAFFIC_FOLLOWING_GAP,TRAFFIC_HEADWAY_SECONDS,traffic_pose,traffic_vehicle_pose,traffic_lateral,
                               MOTORCYCLE_SPEED_KMH,AGGRESSIVE_MOTORCYCLE_SPEED_KMH,
                               TrafficTimeline,TRAFFIC_PHYSICS_DISTANCE,TRAFFIC_BEHIND_CULL_DISTANCE)

DT = 0.02
MAX_STEPS = 15000  # 50Hz 기준 주행 시간 300초(5분)
TARGET_LAPS = 1
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 180
MAX_SPEED = 70.0  # 환경 단위/초(1 단위 = 1m)
# 명령과 측정값은 같은 기준을 쓴다. 조향 ±30도 = 앞바퀴 joint 한계(0.4rad), 속도는 km/h.
MAX_STEERING_COMMAND = 30.
STEERING_LIMIT = .4
MAX_SPEED_KMH = 100.
# 목표 속도와 현재 속도 차이에 비례해 CarRacing 페달을 밟는다(별도 제어기 없음).
SPEED_BAND = 15.   # km/h 차이가 이만큼이면 최대 가속
BRAKE_SCALE = .3   # 같은 차이일 때 제동 페달 배율

def new_seed():
    """현재 시각에서 맵 seed를 만든다. 같은 seed는 같은 맵·날씨·신호·장애물을 만든다."""
    return time.time_ns() % 2**31


def scenario_streams(seed):
    names = ('track', 'width', 'weather', 'signal', 'obstacles', 'lights')
    return dict(zip(names, np.random.SeedSequence(int(seed)).spawn(len(names))))


def map_layout(seed):
    streams = scenario_streams(seed)
    return dict(track_seed=int(streams['track'].generate_state(1)[0]),
                half_width=float(np.random.default_rng(streams['width']).uniform(*HALF_WIDTH_RANGE)),
                weather=WEATHERS[int(np.random.default_rng(streams['weather']).integers(len(WEATHERS)))])


def signal_is_red(signal, step):
    green=signal.get('green_step')
    return green is None or int(step)<green


def build_scenario(track, half_width, seed, horizon_steps=MAX_STEPS):
    road=RoadGeometry(track,half_width)
    streams=scenario_streams(seed)
    weather=map_layout(seed)['weather']
    signals=[place_signal(road,np.random.default_rng(streams['signal']))]
    rng=np.random.default_rng(streams['obstacles'])
    # 차종·주행 파라미터는 안전 식(assignment3_scene.TrafficEnvelope)을 만족하는 값만 고른다.
    obstacles,guarantees=uniform_obstacles(road,rng,np.random.default_rng([int(seed),0xB1CE]),
                                           max(MAX_STEPS,int(horizon_steps))*DT)
    lights=streetlight_layout(road,np.random.default_rng(streams['lights']),signals) if weather=='night' else []
    return dict(version='assignment3-analytic-traffic-v25',traffic_mode='scripted',traffic_guarantees=guarantees,seed=int(seed),half_width=float(half_width),
                track_length=float(road.length),weather=weather,dt=DT,max_speed=MAX_SPEED,
                max_steps=MAX_STEPS,target_laps=TARGET_LAPS,
                camera=dict(width=CAMERA_WIDTH,height=CAMERA_HEIGHT,
                horizontal_fov_degrees=80.,mount_height=1.5,pitch_degrees=-8.),
                rules=dict(approach_distance=APPROACH_DISTANCE,wait_seconds=WAIT_STEPS*DT,
                           obstacle_count=OBSTACLE_COUNT,obstacle_min_gap=OBSTACLE_GAP,spawn_clearance=SPAWN_CLEARANCE,
                           obstacle_size_range=list(OBSTACLE_SIZE_RANGE),track_length=TRACK_LENGTH,
                           obstacle_speed_kmh=OBSTACLE_SPEED_KMH,traffic_clearance=TRAFFIC_CLEARANCE,
                           traffic_following_gap=TRAFFIC_FOLLOWING_GAP,traffic_headway_seconds=TRAFFIC_HEADWAY_SECONDS,
                           motorcycle_speed_kmh=MOTORCYCLE_SPEED_KMH,aggressive_motorcycle_speed_kmh=AGGRESSIVE_MOTORCYCLE_SPEED_KMH),
                obstacle_revision=0,obstacles=obstacles,signals=signals,streetlights=lights)


def rectangle(x, y, angle, width, length):
    right = np.array([math.cos(angle), math.sin(angle)])*width/2
    forward = np.array([-math.sin(angle), math.cos(angle)])*length/2
    center = np.array([x, y])
    return [tuple(center-right-forward), tuple(center+right-forward),
            tuple(center+right+forward), tuple(center-right+forward)]


"""카메라 제어와 분리된 서버/로컬 공통 채점. 모든 시간은 step * .02."""
import numpy as np


class FinalMetrics:
    def __init__(self, track, position, half_width):
        self.points = np.asarray(track, dtype=float)[:, 2:4]
        self.vectors = np.roll(self.points, -1, axis=0)-self.points
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.starts = np.r_[0., np.cumsum(self.lengths)[:-1]]
        self.length = float(self.lengths.sum())
        self.target_laps=TARGET_LAPS
        self.goal_length=self.length*self.target_laps
        self.completed_laps=0
        self.lap_times=[]
        self.last_lap_elapsed=0.
        self.half_width = float(half_width)
        self.previous, self.previous_error, _ = self.project(position)
        self.distance = self.furthest = self.scored_distance = self.center_integral = 0.
        self.elapsed = self.progress = self.center = self.lane_reward = 0.
        self.frames = self.off_road_frames = self.collision_count = self.traffic_violations = 0
        self.off_road_seconds = 0.
        self.stopped_frames = 0
        self.previous_position = np.asarray(position, dtype=float).copy()
        self.off_road = self.finished = self.aborted = False
        self.lap_time = self.termination_reason = None
        self.events = []
        self.collided_obstacles = set()

    def project(self, position):
        relative = np.asarray(position)-self.points
        fractions = np.clip(np.sum(relative*self.vectors, axis=1)/self.lengths**2, 0., 1.)
        errors = np.linalg.norm(relative-fractions[:, None]*self.vectors, axis=1)
        index = int(np.argmin(errors))
        return float(self.starts[index]+fractions[index]*self.lengths[index]), float(errors[index]), index

    def update(self, position, on_road, new_collisions=(), red_crossings=()):
        position = np.asarray(position, dtype=float)
        moved = float(np.linalg.norm(position-self.previous_position))
        speed = moved/DT
        self.previous_position = position.copy()
        # 물리 엔진의 미세 흔들림을 제외해 0.1m/s 미만을 정지로 판정합니다.
        self.stopped_frames = self.stopped_frames+1 if speed < .1 else 0
        self.frames += 1
        self.elapsed = self.frames*DT
        was_on_road = not self.off_road
        self.off_road = not on_road
        self.off_road_frames = 0 if on_road else self.off_road_frames+1
        self.off_road_seconds = self.off_road_frames*DT
        along, error, _ = self.project(position)
        previous_along=self.previous;previous_error=self.previous_error
        delta = (along-previous_along+self.length/2) % self.length-self.length/2
        self.previous = along;self.previous_error = error
        # 이탈·복귀 때 최근접 트랙이 다른 구간으로 바뀌어도 순간이동으로 오인하지 않는다.
        # 실제 위치 이동이 비정상적으로 클 때만 invalid_progress로 종료한다.
        invalid = moved > MAX_SPEED*DT+2*self.half_width
        # 곡선 안쪽의 짧은 실제 이동은 중심선에서 더 긴 호로 투영될 수 있다.
        # 4배 여유를 두되, 작은 위치 이동으로 수십 m 앞 구간에 매칭되면 적립하지 않는다.
        # 도로 위 커브에서는 최근접 선분이 바뀌며 투영 호 길이가 늘어날 수 있다.
        # 연속해서 도로 위인 경우에는 도로 폭만큼의 기하학적 여유를 인정한다.
        road_transition = on_road and was_on_road and abs(delta)<=MAX_SPEED*DT+2*self.half_width
        # 중심선은 꺾은선이라 커브 안쪽 점의 최근접 선분이 꼭짓점에서 바뀌면 투영 위치가
        # 최대 2·(중심선까지 거리)·tan(τ/2)만큼 건너뛴다(꼭짓점 회전각 τ≤0.31rad → 0.35배).
        # 도로 밖(차선 이탈)에서도 이 만큼은 실제 전진으로 적립해야 결승선을 지날 때 바로 완주한다.
        corner_jump = min(.35*max(error, previous_error), 2*self.half_width)
        continuous = not invalid and (abs(delta)<=4*moved+corner_jump+1e-6 or road_transition)
        if continuous:
            self.distance += delta
        reached = min(self.goal_length, max(self.furthest, self.distance))
        gained = max(0., reached-self.furthest)
        self.furthest = reached
        alignment = max(0., 1-error/self.half_width)
        previous_reward = self.lane_reward
        if on_road and not invalid:
            self.scored_distance += gained
            self.center_integral += gained*(.2+.8*alignment**4)
        for identifier in new_collisions:
            if identifier in self.collided_obstacles:
                continue
            self.collided_obstacles.add(identifier)
            self.collision_count += 1
            self.events.append(dict(step=self.frames, time=self.elapsed, kind="collision", object_id=identifier))
        for identifier in red_crossings:
            self.traffic_violations += 1
            self.events.append(dict(step=self.frames, time=self.elapsed, kind="red_light", object_id=identifier))
        # 한 바퀴 중 도로 위에서 새로 전진한 거리의 비율. 왕복·정지로는 늘지 않습니다.
        self.lane_reward = float(np.clip(100*self.scored_distance/self.goal_length, 0., 100.))
        # 검증된 부호 있는 이동의 최대 도달 거리. 후진 후 재주행은 중복 적립하지 않는다.
        self.progress = float(np.clip(100*self.furthest/self.goal_length, 0., 100.))
        self.center = min(100., 100*self.center_integral/self.goal_length)
        self.aborted = invalid or self.off_road_frames >= 250 or self.stopped_frames >= 250
        while not self.aborted and on_road and self.completed_laps<self.target_laps and self.distance>=(self.completed_laps+1)*self.length-1e-7:
            self.lap_times.append(self.elapsed-self.last_lap_elapsed)
            self.last_lap_elapsed=self.elapsed;self.completed_laps+=1
        self.finished = not self.aborted and on_road and self.completed_laps>=self.target_laps
        if self.finished:
            self.lap_time = self.elapsed
            self.termination_reason = "finished"
        elif self.aborted:
            self.termination_reason = "invalid_progress" if invalid else "grass_timeout" if self.off_road_frames >= 250 else "stop_timeout"
        return float(self.lane_reward-previous_reward)

    def result(self):
        return dict(progress=float(self.progress), center=float(self.center), elapsed=self.elapsed,
                    lap_time=self.lap_time, lap_finished=self.finished,
                    completed_laps=self.completed_laps,target_laps=self.target_laps,lap_times=list(self.lap_times), lane_reward=float(self.lane_reward),
                    collision_count=self.collision_count, traffic_violations=self.traffic_violations,
                    lane_departure=self.off_road, off_road_seconds=self.off_road_seconds,
                    stopped_seconds=self.stopped_frames*DT,
                    lane_departure_timeout=self.aborted and self.termination_reason=="grass_timeout",
                    termination_reason=self.termination_reason)


"""순차 50 Hz 시뮬레이터. wall-clock 시간과 물리 시간을 섞지 않는다."""
import math
from types import SimpleNamespace
import numpy as np
import pygame
from gymnasium.envs.box2d.car_racing import CarRacing, VIDEO_W, VIDEO_H, WINDOW_H, SCALE, ZOOM


def command_to_target(command):
    """[목표 조향각 -30~30도(음수=좌), 목표 속도 0~100km/h]를 검사한다."""
    values = np.asarray(command, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("command must contain two finite numbers: steering, speed")
    steering, speed = (float(value) for value in values)
    if abs(steering) > MAX_STEERING_COMMAND:
        raise ValueError("steering must be between -30 and 30 degrees")
    if not 0. <= speed <= MAX_SPEED_KMH:
        raise ValueError("speed must be between 0 and 100 km/h")
    return steering, speed


class _SceneCarRacing(CarRacing):
    def __init__(self):
        super().__init__(render_mode="rgb_array")
        self.scenario = None
        self.scene_step = 0
        self.half_width = sum(HALF_WIDTH_RANGE)/2
        self._empty_state = np.zeros((96, 96, 3), dtype=np.uint8)
        self._top_scene = None
        self._top_surface = None

    def _create_track(self):
        """gym 생성기의 중심선을 한 바퀴 TRACK_LENGTH로 맞추고 맵 폭으로 도로 타일을 다시 만든다."""
        if not super()._create_track():
            return False
        for tile in self.road:
            self.world.DestroyBody(tile)
        self.road = []
        self.road_poly = []
        track = normalize_track(self.track, self.half_width)
        if track is None:
            return False  # 같은 seed의 다음 난수로 다시 생성한다.
        self.track = track
        width = self.half_width
        for index in range(len(track)):
            _, beta1, x1, y1 = track[index]
            _, beta2, x2, y2 = track[index-1]
            vertices = [(x1-width*math.cos(beta1), y1-width*math.sin(beta1)),
                        (x1+width*math.cos(beta1), y1+width*math.sin(beta1)),
                        (x2+width*math.cos(beta2), y2+width*math.sin(beta2)),
                        (x2-width*math.cos(beta2), y2-width*math.sin(beta2))]
            self.fd_tile.shape.vertices = vertices
            tile = self.world.CreateStaticBody(fixtures=self.fd_tile)
            tile.userData = tile
            tile.color = self.road_color.copy()
            tile.road_visited = False
            tile.road_friction = 1.
            tile.idx = index
            tile.fixtures[0].sensor = True
            self.road_poly.append((vertices, tile.color))
            self.road.append(tile)
        return True

    def _render(self, mode):
        # A3의 관측은 별도 실제 3D 카메라이다. 기존 96x96 HUD 관측은 만들지 않는다.
        if mode == "state_pixels":
            return self._empty_state
        if mode != "rgb_array" or self.scenario is None:
            return super()._render(mode)
        import pygame
        # 보조 화면은 최종 600x400에 직접 그린다. 1000x800 렌더링, AA, 축소, 기본 HUD를 생략한다.
        if self._top_surface is None:
            self._top_surface = pygame.Surface((VIDEO_W, VIDEO_H))
        revision = self.scenario['obstacle_revision']
        if self._top_scene is not self.scenario or self._top_revision != revision:
            self._cache_top_view()
        self.surf = self._top_surface
        self.surf.fill((102, 204, 102))
        angle = -float(self.car.hull.angle)
        zoom = (.1*SCALE*max(1-self.t, 0)+ZOOM*SCALE*min(self.t, 1))*VIDEO_H/WINDOW_H
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, s), (-s, c)))
        center = np.asarray(self.car.hull.position)
        translation = np.array((VIDEO_W/2, VIDEO_H/4))
        # 정적 도형의 좌표를 한 번에 변환한 뒤 화면과 겹치는 것만 그린다.
        pixels = (self._top_polygons-center)@rotation*zoom+translation
        low, high = pixels.min(axis=1), pixels.max(axis=1)
        visible = (high[:, 0]>=0)&(low[:, 0]<VIDEO_W)&(high[:, 1]>=0)&(low[:, 1]<VIDEO_H)
        for index in np.flatnonzero(visible):
            color = self._top_colors[index]
            signal = self._top_signals.get(index)
            if signal is not None:
                color = (245, 40, 40) if signal_is_red(signal, self.scene_step) else (35, 235, 75)
            pygame.draw.polygon(self.surf, color, pixels[index])
        view_radius=math.hypot(VIDEO_W/2,VIDEO_H*3/4)/zoom
        forward_x,forward_y=-math.sin(self.car.hull.angle),math.cos(self.car.hull.angle)
        for obstacle,(polygons,colors) in zip(self.scenario['obstacles'],self._top_vehicles):
            if (obstacle['x']-center[0])*forward_x+(obstacle['y']-center[1])*forward_y<-TRAFFIC_BEHIND_CULL_DISTANCE:continue
            if math.hypot(obstacle['x']-center[0],obstacle['y']-center[1])>view_radius+math.hypot(obstacle['width'],obstacle['length'])/2:continue
            c,s=math.cos(obstacle['angle']),math.sin(obstacle['angle'])
            vehicle_rotation=np.array(((c,-s),(s,c)))
            world=polygons@vehicle_rotation.T+[obstacle['x'],obstacle['y']]
            vehicle_pixels=(world-center)@rotation*zoom+translation
            low,high=vehicle_pixels.min(axis=1),vehicle_pixels.max(axis=1)
            visible=(high[:,0]>=0)&(low[:,0]<VIDEO_W)&(high[:,1]>=0)&(low[:,1]<VIDEO_H)
            for index in np.flatnonzero(visible):
                pygame.draw.polygon(self.surf,colors[index],vehicle_pixels[index])
        car_translation = translation-center@rotation*zoom
        self.car.draw(self.surf, zoom, car_translation, angle, True)
        pygame.draw.rect(self.surf, (0, 0, 0), (0, 0, VIDEO_W, VIDEO_H*5//40))
        # C 경로에서 RGB 변환과 상하 반전을 함께 처리한다(큰 strided 배열 복사를 피한다).
        return np.frombuffer(pygame.image.tobytes(self.surf, 'RGB', True), np.uint8).reshape(VIDEO_H, VIDEO_W, 3).copy()

    def _cache_top_view(self):
        """도로는 월드 좌표, 이동 차량의 부품은 차체 좌표로 캐시한다."""
        polygons = [polygon for polygon, _ in self.road_poly]
        colors = [tuple(int(c) for c in color) for _, color in self.road_poly]
        polygons.extend(self.markings)
        colors.extend([(250, 250, 250)]*len(self.markings))
        for polygon, color in self.start_markings:
            polygons.append(polygon);colors.append(color)
        self._top_vehicles=[]
        for obstacle in self.scenario['obstacles']:
            parts=list(vehicle_top_polygons(dict(obstacle,x=0.,y=0.,angle=0.)))
            self._top_vehicles.append((np.asarray([p for p,c in parts]),[c for p,c in parts]))
        self._top_signals = {}
        for signal in self.scenario['signals']:
            polygons.append(signal['stop_polygon']);colors.append((250, 250, 240))
            self._top_signals[len(polygons)] = signal
            polygons.append(rectangle(signal['x'], signal['y'], signal['angle'], 1.8, 1.8))
            colors.append((245, 40, 40))
        self._top_polygons = np.asarray(polygons, dtype=np.float64)
        self._top_colors = colors
        self._top_scene = self.scenario
        self._top_revision = self.scenario['obstacle_revision']

    def _render_road(self, zoom, translation, angle):
        super()._render_road(zoom, translation, angle)
        if self.scenario is None:
            return
        for polygon in self.markings:
            self._draw_colored_polygon(self.surf,polygon,(250,250,250),zoom,translation,angle)
        for polygon, color in self.start_markings:
            self._draw_colored_polygon(self.surf,polygon,color,zoom,translation,angle)
        for obstacle in self.scenario["obstacles"]:
            for polygon,color in vehicle_top_polygons(obstacle):
                self._draw_colored_polygon(self.surf,polygon,color,zoom,translation,angle)
        for signal in self.scenario["signals"]:
            self._draw_colored_polygon(self.surf,
                signal["stop_polygon"],
                (250, 250, 240), zoom, translation, angle)
            color = (245, 40, 40) if signal_is_red(signal, self.scene_step) else (35, 235, 75)
            self._draw_colored_polygon(self.surf,
                rectangle(signal["x"], signal["y"], signal["angle"], 1.8, 1.8),
                color, zoom, translation, angle)


class FinalDrivingEnv:
    """학생에게 반환되는 관측은 RGB 하나. info는 GUI/채점용이며 policy에 넘기지 않는다.

    물리: Gymnasium 1.3.0 CarRacing의 차량/타이어/Box2D step을 그대로 사용한다.
    명령은 [목표 조향각, 목표 속도]이다. 조향 ±30도는 앞바퀴 joint 한계(0.4rad)이고 기존 수업
    제어기처럼 초당 1.5rad까지만 바뀐다. 목표 속도는 현재 속도와의 차이에 비례해 gas/brake로
    바꾸며, 같으면 페달을 떼 속도를 유지한다. 속도를 직접 대입하거나 3D 물리를 중복 실행하지 않는다.
    """
    dt = DT
    metadata = {"render_fps": 50, "render_modes": ["rgb_array"]}

    def __init__(self, render_camera=True, max_steps=MAX_STEPS, precompute_traffic=True):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self._base = _SceneCarRacing()
        self._render_camera = bool(render_camera)
        self._precompute_traffic=bool(precompute_traffic)
        self._traffic_timeline=None
        self.max_steps = max_steps
        self._camera = None
        self._obstacles = []
        self._road_cells = {}
        self.step_count = 0
        self.scenario = None
        self.metrics = None
        self._observation = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), np.uint8)
        self._closed = False

    @property
    def unwrapped(self): return self
    @property
    def car(self): return self._base.car
    @car.setter
    def car(self, car): self._base.car = car
    @property
    def world(self): return self._base.world
    @property
    def track(self): return self._base.track
    @property
    def road(self): return self._base.road
    @property
    def road_poly(self): return self._base.road_poly
    @property
    def t(self): return self._base.t
    @t.setter
    def t(self, value): self._base.t = value
    @property
    def half_width(self): return self._base.half_width
    @property
    def renderer(self): return None if self._camera is None else self._camera.renderer

    def reset(self, *, seed=None, options=None):
        """seed가 없으면 현재 시각으로 새 맵을 만든다. 같은 seed는 같은 장면을 재현한다."""
        if self._closed:
            raise RuntimeError("environment is closed")
        # DestroyBody 중 EndContact가 해제 중인 userData를 참조하지 않도록 먼저 해제한다.
        # reset()은 도로/차량 재생성 시 원본 FrictionDetector를 다시 설치한다.
        self.world.contactListener = None
        for body in self._obstacles:
            self.world.DestroyBody(body)
        self._obstacles = []
        self._base.scenario = None
        seed = new_seed() if seed is None else int(seed)
        if seed < 0:
            raise ValueError("seed must be a non-negative integer")
        layout = map_layout(seed)
        self._base.half_width = layout["half_width"]
        self._base.reset(seed=layout["track_seed"])
        # A3는 경주용 적백 연석 없이 흰색 도로 경계선을 사용합니다(_create_track이 연석을 만들지 않음).
        self._base.markings=road_markings(self.track,self.half_width)
        self._base.start_markings=start_line_markings(self.track,self.half_width)
        self.step_count = 0
        self._steering = 0.
        self._active_collisions = set()
        self._crossed_signals = set()
        self._finished = False
        self.scenario = build_scenario(self.track, self.half_width, seed, self.max_steps)
        self._base.scenario = self.scenario
        self._base.scene_step = 0
        self._geometry=RoadGeometry(self.track,self.half_width)
        self._traffic_timeline=(TrafficTimeline(self._geometry,self.scenario,max(MAX_STEPS,self.max_steps),DT)
                                if self._precompute_traffic else None)
        self.metrics = FinalMetrics(self.track, self.car.hull.position, self.half_width)
        for obstacle in self.scenario["obstacles"]:
            body = self.world.CreateKinematicBody(position=(obstacle["x"], obstacle["y"]),
                                               angle=obstacle["angle"])
            body.CreatePolygonFixture(box=(obstacle["width"]/2, obstacle["length"]/2), friction=.7)
            body.userData = SimpleNamespace(kind="obstacle", identifier=f"{obstacle['id']}:{obstacle['generation']}")
            self._obstacles.append(body)
        self._build_road_index()
        self._previous_front = self._front_position()
        if self._render_camera:
            from assignment3_camera import CameraRenderer
            if self._camera is None:
                self._camera = CameraRenderer()
            self._camera.build(self.track, self.road_poly, self.scenario)
            self._observation = self._camera.render(self.car, self.step_count)
        else:
            self._observation = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), np.uint8)
        return self._observation.copy(), self.metrics.result()

    def _build_road_index(self):
        self._road_cells = {}
        for road in self.road:
            for fixture in road.fixtures:
                bounds = fixture.GetAABB(0)
                low = [math.floor((value-.001)/16) for value in bounds.lowerBound]
                high = [math.floor((value+.001)/16) for value in bounds.upperBound]
                for x in range(low[0], high[0]+1):
                    for y in range(low[1], high[1]+1):
                        self._road_cells.setdefault((x, y), []).append(fixture)

    def _on_road(self):
        # 중심과 네 바퀴가 모두 도로 위에 있을 때만 새 구간 점수를 준다.
        for body in [self.car.hull, *self.car.wheels]:
            point = tuple(float(value) for value in body.position)
            cell = tuple(math.floor(value/16) for value in point)
            if not any(fixture.TestPoint(point) for fixture in self._road_cells.get(cell, ())):
                return False
        return True

    def _front_position(self):
        # 원본 CarRacing HULL_POLY1의 가장 앞부분: 130 * SIZE(.02) = 2.6.
        return np.array(self.car.hull.GetWorldPoint((0., 2.6)), dtype=float)

    def _forward_speed(self):
        forward = self.car.hull.GetWorldVector((0., 1.))
        velocity = self.car.hull.linearVelocity
        return float(forward[0]*velocity[0]+forward[1]*velocity[1])

    def vehicle_state(self):
        """제어 프로그램에 보내는 측정값: 진행 방향 속도(km/h), 앞바퀴 조향각(도, 양수=우)."""
        if self.metrics is None:
            raise RuntimeError("reset() must be called first")
        angle = sum(wheel.joint.angle for wheel in self.car.wheels[:2])/2
        # 명령과 같은 기준의 조향각(도): ±30도 = joint 한계. CarRacing은 steer(-s)를 쓰므로 부호를 바꾼다.
        return dict(speed_kmh=self._forward_speed()*3.6, steering_deg=-angle/STEERING_LIMIT*MAX_STEERING_COMMAND)

    def _collision_entries(self):
        active = set()
        car_bodies = {self.car.hull, *self.car.wheels}
        for contact in self.world.contacts:
            if not contact.touching:
                continue
            a, b = contact.fixtureA.body, contact.fixtureB.body
            for obstacle, other in ((a, b), (b, a)):
                data = obstacle.userData
                if getattr(data, "kind", None) == "obstacle" and other in car_bodies:
                    active.add(data.identifier)
        entered = sorted(active-self._active_collisions)
        self._active_collisions = active
        return entered

    def _red_crossings(self, previous_step):
        current = self._front_position()
        violations = []
        for signal in self.scenario["signals"]:
            if signal["id"] in self._crossed_signals:
                continue
            forward = np.array([-math.sin(signal["angle"]), math.cos(signal["angle"])])
            right = np.array([math.cos(signal["angle"]), math.sin(signal["angle"])])
            center = np.array([signal["stop_x"], signal["stop_y"]])
            before = float(np.dot(self._previous_front-center, forward))
            after = float(np.dot(current-center, forward))
            if before < 0 <= after:
                crossing = self._previous_front+(current-self._previous_front)*(-before)/(after-before)
                if abs(np.dot(crossing-center, right)) <= signal["half_width"]+1.:
                    # 통과한 신호는 다시 활성화하지 않고 상태를 그대로 둔다. 신호등이 정지선 너머에
                    # 있으므로 녹색에 통과한 차량 앞에서 다시 적색으로 바뀌지 않게 한다.
                    self._crossed_signals.add(signal["id"])
                    if signal_is_red(signal, previous_step):
                        violations.append(signal["id"])
        self._previous_front = current
        return violations

    def _update_scene(self):
        front_s,_,_=self.metrics.project(self._front_position())
        for signal in self.scenario['signals']:
            upstream=(signal['stop_s']-front_s+self._geometry.length/2)%self._geometry.length-self._geometry.length/2
            if signal['id'] not in self._crossed_signals and signal['trigger_step'] is None and 0<=upstream<=APPROACH_DISTANCE:
                signal['trigger_step']=self.step_count
                signal['green_step']=self.step_count+WAIT_STEPS

    def _prepare_traffic(self):
        """미리 만든 시퀀스의 다음 자세만 읽는다. 차량 간 판단/양보 연산은 없다."""
        if self._traffic_timeline is None:raise RuntimeError('표시 전용 환경에서는 물리를 실행할 수 없습니다.')
        frame=min(self.step_count+1,self._traffic_timeline.steps)
        current=self._traffic_timeline.poses[self.step_count]
        target=self._traffic_timeline.poses[frame]
        player=np.asarray(self.car.hull.position)
        near=np.sum((target[:,:2]-player)**2,axis=1)<=TRAFFIC_PHYSICS_DISTANCE**2
        for index,body in enumerate(self._obstacles):
            if not near[index]:
                if body.active:body.active=False
                continue
            if not body.active:
                body.transform=(tuple(float(v) for v in current[index,:2]),float(current[index,2]));body.active=True
            body.linearVelocity=tuple((target[index,:2]-np.asarray(body.position))/DT)
            body.angularVelocity=float((target[index,2]-body.angle+math.pi)%(2*math.pi)-math.pi)/DT

    def _finish_traffic(self):
        frame=min(self.step_count+1,self._traffic_timeline.steps)
        self._apply_traffic_frame(frame)

    def _apply_traffic_frame(self,frame):
        timeline=self._traffic_timeline
        for index,(obstacle,pose) in enumerate(zip(self.scenario['obstacles'],timeline.poses[frame])):
            obstacle.update(x=float(pose[0]),y=float(pose[1]),angle=float(pose[2]),
                            travel_s=float(timeline.travel[frame,index]),s=float(timeline.travel[frame,index]%self._geometry.length),
                            speed_kmh=float(timeline.speed[frame,index]))


    def step(self, command):
        if self.metrics is None:
            raise RuntimeError("reset() must be called first")
        steering, target_speed = command_to_target(command)
        if self._finished:
            return self._observation.copy(), 0., bool(self.metrics.finished or self.metrics.aborted), \
                bool(self.step_count >= self.max_steps), self.metrics.result()
        target = steering/MAX_STEERING_COMMAND*STEERING_LIMIT
        self._steering += float(np.clip(target-self._steering, -1.5*DT, 1.5*DT))
        speed = float(np.linalg.norm(self.car.hull.linearVelocity))
        pedal = float(np.clip((target_speed-self._forward_speed()*3.6)/SPEED_BAND, -1., 1.))
        gas = max(0., pedal)*.5*float(np.clip((MAX_SPEED-speed)/3., 0., 1.))
        brake = max(max(0., -pedal)*BRAKE_SCALE, min(1., max(0., speed-MAX_SPEED)*.3))
        if brake > 0:
            gas = 0.
        self._prepare_traffic()
        self._base.step(np.array([self._steering, gas, brake]))
        self._finish_traffic()
        previous_step = self.step_count
        self.step_count += 1
        self._base.scene_step = self.step_count
        reward = self.metrics.update(self.car.hull.position, self._on_road(),
                                     self._collision_entries(), self._red_crossings(previous_step))
        self._update_scene()
        terminated = bool(self.metrics.finished or self.metrics.aborted)
        truncated = self.step_count >= self.max_steps and not terminated
        if truncated:
            self.metrics.termination_reason = "time_limit"
        self._finished = terminated or truncated
        if self._camera is not None:
            self._observation = self._camera.render(self.car, self.step_count)
        return self._observation.copy(), reward, terminated, truncated, self.metrics.result()

    def render(self):
        if self.metrics is None:
            raise RuntimeError("reset() must be called first")
        return self._base.render()



    def camera_image(self):
        return self._observation.copy()



    def close(self):
        if self._closed:
            return
        if self._camera is not None:
            self._camera.close()
            self._camera = None
        self.world.contactListener = None
        for body in self._obstacles:
            self.world.DestroyBody(body)
        self._obstacles = []
        self._base._destroy()
        self._base.close()
        self._closed = True

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
