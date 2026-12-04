"""Panda3D의 실제 원근 투영/깊이 버퍼로 생성하는 전방 RGB 카메라.

Box2D가 유일한 물리 엔진이다. 이 모듈은 현재 좌표를 읽어 렌더링만 한다.
외부 3D 에셋, ROS, Gazebo, 네트워크 연결 없이 실행한다.

날씨는 Panda3D 조명·안개를 쓰지 않고 정점 색으로 미리 계산한다. GPU(OpenGL/EGL)와
소프트웨어 렌더러가 같은 영상을 만들도록 하기 위해서이다.
"""
import math
import os
import sys
import numpy as np
import cv2

cv2.setNumThreads(1)
from assignment3_scene import road_markings, start_line_markings, vehicle_parts,TRAFFIC_RENDER_DISTANCE,TRAFFIC_BEHIND_CULL_DISTANCE
from assignment3_sim import CAMERA_WIDTH, CAMERA_HEIGHT, rectangle, signal_is_red

SKY_RADIUS = 150.
FAR_CLIP_DISTANCE = 1000.
PITCH_DOWN_RADIANS = math.radians(8.)
# ambient: 지면·물체 색 배율, saturation: 채도(1=원색). 신호등·가로등 등은 발광체라 그대로 둔다.
WEATHER_STYLES = {
    'clear': dict(zenith=(92, 146, 210), horizon=(150, 192, 230), ambient=(1., 1., 1.), saturation=1.,
                  clouds=3, cloud=(250, 251, 253), cloud_edge=.55),
    'cloudy': dict(zenith=(118, 126, 138), horizon=(184, 188, 195), ambient=(.80, .82, .86), saturation=.55,
                   clouds=6, cloud=(220, 223, 228), cloud_edge=.45),
    'sunset': dict(zenith=(58, 60, 118), horizon=(250, 158, 92), ambient=(1.05, .78, .58), saturation=.9,
                   clouds=3, cloud=(246, 178, 150), cloud_edge=.5, sun=(255, 224, 150)),
    'night': dict(zenith=(4, 7, 18), horizon=(18, 24, 44), ambient=(.11, .13, .20), saturation=.6,
                  clouds=0, cloud=(0, 0, 0), cloud_edge=0., stars=12, lamp=(1.30, 1.12, .82)),
}
STREETLIGHT_COLOR = (255, 240, 205)
NIGHT_GRID = 4.0  # 320x180 관측에 맞춘 도로 조명 격자(m). 런타임 조명/그림자는 사용하지 않는다.


class _Faces:
    """다각형을 numpy 배열로 모아 한 번에 Geom으로 만든다."""
    def __init__(self):
        self.positions, self.colors, self.triangles, self.count = [], [], [], 0

    def polygon(self, points, color):
        points = np.asarray(points, float)
        n = len(points)
        colors = np.asarray(color, float)
        self._add(points, np.broadcast_to(colors[:3] if colors.ndim == 1 else colors[:, :3], (n, 3)),
                  np.column_stack((np.zeros(n-2, int), np.arange(1, n-1), np.arange(2, n))))

    def grid(self, quad, color, spacing):
        """볼록 사각형을 spacing 이하 격자로 나눈다. quad 순서는 a,b,c,d(둘레)."""
        a, b, c, d = (np.asarray(point, float) for point in quad)
        columns = max(1, int(math.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-d))/spacing)))
        rows = max(1, int(math.ceil(max(np.linalg.norm(d-a), np.linalg.norm(c-b))/spacing)))
        u = np.linspace(0., 1., columns+1)[None, :, None]
        v = np.linspace(0., 1., rows+1)[:, None, None]
        points = ((1-u)*(1-v)*a+u*(1-v)*b+u*v*c+(1-u)*v*d).reshape(-1, 3)
        index = np.arange((rows+1)*(columns+1)).reshape(rows+1, columns+1)
        p, q, r, s = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
        triangles = np.concatenate((np.column_stack((p, q, r)), np.column_stack((p, r, s))))
        self._add(points, np.broadcast_to(np.asarray(color, float)[:3], points.shape), triangles)

    def _add(self, points, colors, triangles):
        self.positions.append(points)
        self.colors.append(np.array(colors, float))
        self.triangles.append(triangles+self.count)
        self.count += len(points)

    def arrays(self):
        if not self.count:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int)
        return np.concatenate(self.positions), np.concatenate(self.colors), np.concatenate(self.triangles)


class CameraRenderer:
    def __init__(self):
        from panda3d.core import (loadPrcFileData, GraphicsPipeSelection, NodePath, Camera, PerspectiveLens,
                                 GeomVertexArrayFormat, GeomVertexFormat, InternalName, Geom)
        settings = "\n".join(("audio-library-name null", "sync-video false", "show-frame-rate-meter false",
                              "framebuffer-multisample false", "multisamples 0", "notify-level warning"))
        # EGL headless backend is bundled with Linux Panda3D. Desktop/macOS use native GL.
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            settings += "\nload-display p3headlessgl\naux-display pandagl"
        loadPrcFileData("assignment3-camera", settings)
        self.scene = NodePath("assignment3-world")
        self.scene.setLightOff(1)
        self.camera = self.scene.attachNewNode(Camera("forward-camera"))
        self.lens = PerspectiveLens()
        self.lens.setFov(80., math.degrees(2*math.atan(math.tan(math.radians(40.))*CAMERA_HEIGHT/CAMERA_WIDTH)))
        # TinyDisplay는 180m 경계에서 작은 박스 면을 자를 때 삼각형이 길게 튈 수 있다.
        # 959m 트랙과 도로 이탈 종료까지의 이동 범위 바깥에 원거리 잘림 경계를 둔다.
        self.lens.setNearFar(.1, FAR_CLIP_DISTANCE)
        self.camera.node().setLens(self.lens)
        self.camera.node().setScene(self.scene)
        self._clear_color = (.57, .74, .89, 1.)
        # 고정 2x 공간 샘플링 후 320x180으로 축소한다. 시간 평균/프레임 지연은 없다.
        self._render_width = CAMERA_WIDTH*2
        self._render_height = CAMERA_HEIGHT*2
        self.engine = self.output = self.texture = self.region = self.pipe = None
        # 작은 비텍스처 장면은 CPU로 충분하다. 기본값은 GPU/디스플레이 드라이버를 요구하지 않는다.
        # auto는 기존 GPU 우선/소프트웨어 복구 동작을, gpu는 명시적 GPU 실행을 유지한다.
        self.mode = os.environ.get("ASSIGNMENT3_RENDERER", "software")
        if self.mode not in ("auto", "gpu", "software"):
            raise ValueError("ASSIGNMENT3_RENDERER must be auto, gpu or software")
        self.renderer = None
        selection = GraphicsPipeSelection.getGlobalPtr()
        if self.mode != "software" and self._open(selection.makeDefaultPipe()):
            self.renderer = "gpu"
        elif self.mode == "gpu":
            raise RuntimeError("Panda3D GPU renderer unavailable; install a working OpenGL/EGL driver")
        if self.renderer is None:
            if not self._open(selection.makePipe("TinyOffscreenGraphicsPipe", "p3tinydisplay")):
                raise RuntimeError("Panda3D could not create a GPU or software renderer")
            self.renderer = "software"
        columns = GeomVertexArrayFormat()
        columns.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        columns.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        self._format = GeomVertexFormat.registerFormat(GeomVertexFormat(columns))
        self.geometry = self.scene.attachNewNode("geometry")
        self.sky = self.scene.attachNewNode("sky")
        self._grass_background = None
        self.signal_nodes = []
        self._signal_colors = {}
        self.scenario = None
        self.style = WEATHER_STYLES['clear']
        self._closed = False

    def _open(self, pipe):
        """오프스크린 버퍼를 만들고 카메라를 연결한다. 같은 장면 그래프를 다른 렌더러로 다시 열 수 있다."""
        from panda3d.core import (GraphicsEngine, FrameBufferProperties, WindowProperties, GraphicsPipe,
                                  Texture, GraphicsOutput)
        if pipe is None:
            return False
        engine = GraphicsEngine()
        framebuffer = FrameBufferProperties()
        framebuffer.setRgbColor(True)
        framebuffer.setRgbaBits(8, 8, 8, 0)
        framebuffer.setDepthBits(24)
        # 백 버퍼를 요청해야 EGL 헤드리스에서 GL_INVALID_OPERATION이 쌓여 렌더러가 꺼지지 않는다.
        framebuffer.setBackBuffers(1)
        props = WindowProperties.size(self._render_width, self._render_height)
        try:
            output = engine.makeOutput(pipe, "assignment3-camera", 0, framebuffer, props, GraphicsPipe.BFRefuseWindow)
        except Exception:
            # 일부 드라이버는 버퍼 생성 실패 때 None 대신 예외를 발생시킨다.
            engine.removeAllWindows()
            return False
        if output is None:
            engine.removeAllWindows()
            return False
        output.setClearColor(self._clear_color)
        output.setClearColorActive(True)
        output.setClearDepthActive(True)
        texture = Texture("camera-rgb")
        output.addRenderTexture(texture, GraphicsOutput.RTMCopyRam, GraphicsOutput.RTPColor)
        region = output.makeDisplayRegion()
        region.setCamera(self.camera)
        self.engine, self.pipe, self.output, self.texture, self.region = engine, pipe, output, texture, region
        return True

    def _close_output(self):
        if self.output is not None:
            self.output.clearRenderTextures()
            self.engine.removeWindow(self.output)
            self.engine.removeAllWindows()
        self.engine = self.output = self.texture = self.region = self.pipe = None

    def _active(self):
        gsg = self.output.getGsg()
        return gsg is not None and gsg.isActive() and self.output.isValid()

    def switch_to_software(self):
        """GPU 렌더러가 꺼지면 같은 장면을 소프트웨어 렌더러로 다시 연다."""
        from panda3d.core import GraphicsPipeSelection
        self._close_output()
        if not self._open(GraphicsPipeSelection.getGlobalPtr().makePipe("TinyOffscreenGraphicsPipe", "p3tinydisplay")):
            raise RuntimeError("Panda3D software renderer unavailable after the GPU renderer stopped")
        self.renderer = "software"
        print("assignment3 camera: switched to the software renderer", file=sys.stderr, flush=True)

    def _arrays_mesh(self, name, positions, colors, triangles, parent=None):
        from panda3d.core import GeomVertexData, GeomTriangles, Geom, GeomNode
        data = GeomVertexData(name, self._format, Geom.UHStatic)
        data.uncleanSetNumRows(len(positions))
        buffer = np.empty((len(positions), 7), np.float32)
        buffer[:, :3] = positions
        buffer[:, 3:6] = np.clip(np.asarray(colors, float)/255., 0., 1.)
        buffer[:, 6] = 1.
        memoryview(data.modifyArray(0)).cast('B')[:] = buffer.tobytes()
        primitive = GeomTriangles(Geom.UHStatic)
        primitive.setIndexType(Geom.NTUint32)
        indices = primitive.modifyVertices()
        indices.uncleanSetNumRows(int(np.asarray(triangles).size))
        memoryview(indices).cast('B')[:] = np.asarray(triangles, np.uint32).tobytes()
        geometry = Geom(data)
        geometry.addPrimitive(primitive)
        node = GeomNode(name)
        node.addGeom(geometry)
        result = (parent or self.geometry).attachNewNode(node)
        result.setTwoSided(True)
        return result

    def _mesh(self, name, faces, parent=None, lit=True):
        """faces: [(points, color)]. lit이면 날씨/가로등 조명을 정점 색에 곱한다."""
        buffer = _Faces()
        for points, color in faces:
            buffer.polygon(points, color)
        return self._buffer_mesh(name, buffer, parent, lit)

    def _buffer_mesh(self, name, buffer, parent=None, lit=True):
        positions, colors, triangles = buffer.arrays()
        if lit:
            gray = colors@np.array([.299, .587, .114])
            colors = (gray[:, None]+(colors-gray[:, None])*self.style['saturation'])*self._light(positions)
        return self._arrays_mesh(name, positions, colors, triangles, parent)

    def _flat_mesh(self, name, buffer, order):
        # 도로는 높이 변화가 없는 평면이다. 잔디→도로→차선 순서로 먼저 그리면
        # 얇은 표시와 도로 사이의 깊이 정밀도 경쟁 없이 물체의 가림도 유지된다.
        node = self._buffer_mesh(name, buffer)
        node.setBin('background', order)
        node.setDepthTest(False)
        node.setDepthWrite(False)
        return node

    def _light(self, positions):
        """정점별 조명 배율: 날씨 주변광 + 밤 가로등(높이 7m 점광원, 바닥 밝기 ∝ (h/d)^3)."""
        light = np.broadcast_to(np.asarray(self.style['ambient'], float), (len(positions), 3)).copy()
        lamps = self.scenario.get('streetlights', []) if self.scenario else []
        if lamps and len(positions):
            centers = np.array([(lamp['lamp_x'], lamp['lamp_y'], lamp['height']) for lamp in lamps], float)
            gain = np.asarray(self.style['lamp'], float)
            for start in range(0, len(positions), 20000):
                chunk = positions[start:start+20000]
                height = np.maximum(centers[None, :, 2]-chunk[:, None, 2], .5)
                distance = np.linalg.norm(chunk[:, None, :]-centers[None, :, :], axis=2)
                light[start:start+20000] += np.sum((height/np.maximum(distance, .5))**3, axis=1)[:, None]*gain
        return np.minimum(light, 1.35)

    @staticmethod
    def _box_faces(x, y, angle, width, length, bottom, height, color):
        xy = rectangle(x, y, angle, width, length)
        lower = [(a, b, bottom) for a, b in xy]
        upper = [(a, b, bottom+height) for a, b in xy]
        faces = [(upper, color)]
        for index in range(4):
            shade = (.82, .70, .90, .76)[index]
            faces.append(([lower[index], lower[(index+1)%4], upper[(index+1)%4], upper[index]],
                          tuple(channel*shade for channel in color)))
        return faces, lower+upper

    def build(self, track, road_poly, scenario):
        self.geometry.removeNode()
        self.geometry = self.scene.attachNewNode("geometry")
        self.scenario = scenario
        self.style = WEATHER_STYLES[scenario.get('weather', 'clear')]
        self.signal_nodes = []
        self._signal_colors = {}
        half_width = scenario['half_width']
        night = bool(scenario.get('streetlights'))
        spacing = NIGHT_GRID if night else math.inf
        rng = np.random.default_rng([int(scenario['seed']), 3])
        self._clear_color = tuple(v/255. for v in self.style['horizon'])+(1.,)
        self.output.setClearColor(self._clear_color)
        self._build_sky(rng)
        if self._grass_background is not None:
            self._grass_background.removeNode()
        # 평평한 잔디는 고정된 수평선 아래를 채우는 카메라 배경이다.
        # 거대한 월드 사각형의 near/far 클리핑과 삼각형 경계가 움직이는 문제를 피한다.
        horizontal = math.tan(math.radians(float(self.lens.getHfov())/2))
        vertical = horizontal*CAMERA_HEIGHT/CAMERA_WIDTH
        horizon = math.tan(PITCH_DOWN_RADIANS)
        color = np.array((102., 204., 102.))
        gray = color@np.array((.299, .587, .114))
        color = (gray+(color-gray)*self.style['saturation'])*np.asarray(self.style['ambient'])
        points = [(-horizontal, 1., -vertical), (horizontal, 1., -vertical),
                  (horizontal, 1., horizon), (-horizontal, 1., horizon)]
        grass = self._mesh('grass-background', [(points, color)], parent=self.camera, lit=False)
        self._grass_background = grass
        grass.setBin('background', 1)
        grass.setDepthTest(False)
        grass.setDepthWrite(False)
        road = _Faces()
        for polygon, color in road_poly:
            road.grid([(float(x), float(y), 0.) for x, y in polygon], tuple(color), spacing)
        self._flat_mesh('road-surface', road, 2)
        markings = _Faces()
        for polygon in road_markings(track, half_width):
            markings.grid([(a, b, .015) for a, b in polygon], (250, 250, 250), spacing)
        self._flat_mesh('lane-markings', markings, 3)
        crossings = _Faces()
        for polygon, color in start_line_markings(track, half_width):
            crossings.polygon([(a, b, .025) for a, b in polygon], color)
        for signal in scenario["signals"]:
            crossings.grid([(a, b, .02) for a, b in signal["stop_polygon"]], (250, 250, 240), spacing)
        self._flat_mesh('start-stop-markings', crossings, 4)
        self.obstacle_nodes=[]
        self.obstacle_revision=-1
        self.update_obstacles()
        for signal in scenario["signals"]:
            x, y, angle = signal["x"], signal["y"], signal["angle"]
            top = signal.get("height", 3.6)
            pole, _ = self._box_faces(x, y, angle, .2, .2, 0., top, (75,80,85))
            head, _ = self._box_faces(x, y, angle, 1.7, .45, top-1.25, 1.25, (23,25,29))
            self._mesh(signal["id"]+"-pole", pole+head)
            # 유입 방향을 향한 발광 패널: 정지선에 멈춘 차량의 카메라에도 보이는 높이(약 2.5~3.5m).
            fx, fy = -math.sin(angle), math.cos(angle)
            lamp, corners = self._box_faces(x-fx*.25, y-fy*.25, angle, 1.4, .08, top-1.13, 1., (255,255,255))
            node = self._mesh(signal["id"]+"-lamp", lamp, lit=False)
            self.signal_nodes.append((signal, node))
        # 신호 패널은 매 스텝 색이 바뀌므로 정적 geometry로 합치지 않는다.
        self._build_streetlights(scenario.get("streetlights", []))

    def _sky_color(self, elevation):
        t = np.clip(np.asarray(elevation, float)/35., 0., 1.)[..., None]
        return (1-t)*np.asarray(self.style['horizon'], float)+t*np.asarray(self.style['zenith'], float)

    @staticmethod
    def _direction(azimuth, elevation):
        a, e = np.radians(azimuth), np.radians(elevation)
        return np.stack((np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)), axis=-1)

    def _sky_patch(self, buffer, azimuth, elevation, width, height, center, edge, radius):
        """하늘 구면 위 타원 조각. 가운데 center 색에서 가장자리 edge 색으로 흐려진다."""
        segments = 8
        angles = np.linspace(0., 2*math.pi, segments, endpoint=False)
        rim = self._direction(azimuth+np.cos(angles)*width/2, elevation+np.sin(angles)*height/2)
        points = np.vstack((self._direction(azimuth, elevation)[None], rim))*radius
        colors = np.vstack((np.asarray(center, float)[None], np.broadcast_to(np.asarray(edge, float), (segments, 3))))
        index = np.arange(1, segments+1)
        buffer._add(points, colors, np.column_stack((np.zeros(segments, int), index, np.roll(index, -1))))

    def _build_sky(self, rng):
        """카메라를 따라다니는 하늘 구면. 깊이 검사 없이 가장 먼저 그려 항상 배경이 된다."""
        self.sky.removeNode()
        self.sky = self.scene.attachNewNode("sky")
        self.sky.setBin("background", 0)
        self.sky.setDepthWrite(False)
        self.sky.setDepthTest(False)
        dome = _Faces()
        azimuths = np.linspace(0., 360., 25)
        elevations = np.array([-15., 0., 10., 35., 89.])
        a, e = np.meshgrid(azimuths, elevations)
        points = self._direction(a, e).reshape(-1, 3)*SKY_RADIUS
        colors = np.repeat(self._sky_color(np.maximum(elevations, 0.)), len(azimuths), axis=0)
        index = np.arange(len(points)).reshape(len(elevations), len(azimuths))
        p, q, r, s = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
        dome._add(points, colors, np.concatenate((np.column_stack((p, q, r)), np.column_stack((p, r, s)))))
        style = self.style
        if style.get('sun'):
            azimuth = float(rng.uniform(0., 360.))
            sky = self._sky_color(3.5)
            self._sky_patch(dome, azimuth, 3.5, 16., 12., np.asarray(style['sun'])*.85+sky*.15, sky, SKY_RADIUS*.99)
            self._sky_patch(dome, azimuth, 3.5, 4.4, 4.4, style['sun'], style['sun'], SKY_RADIUS*.98)
        for _ in range(style.get('stars', 0)):
            azimuth, elevation = float(rng.uniform(0., 360.)), float(rng.uniform(4., 45.))
            brightness = float(rng.uniform(120., 230.))
            self._sky_patch(dome, azimuth, elevation, .35, .35, (brightness,)*3, (brightness*.6,)*3, SKY_RADIUS*.99)
        for _ in range(style['clouds']):
            azimuth, elevation = float(rng.uniform(0., 360.)), float(rng.uniform(2.5, 15.))
            width, height = float(rng.uniform(10., 28.)), float(rng.uniform(1.5, 4.))
            shade = float(rng.uniform(.88, 1.))
            sky = self._sky_color(elevation)
            for _ in range(2):
                dx, dy = rng.uniform(-.3, .3)*width, rng.uniform(-.15, .25)*height
                scale = float(rng.uniform(.55, .85))
                center = np.asarray(style['cloud'], float)*shade
                edge = center*(1-style['cloud_edge'])+sky*style['cloud_edge']
                self._sky_patch(dome, azimuth+dx, max(1., elevation+dy), width*scale, height*scale*1.4, center, edge,
                                SKY_RADIUS*.97)
        # 하늘 조각은 추가한 순서대로 그린다(구름이 해 앞을 지난다).
        self._buffer_mesh("sky-dome", dome, parent=self.sky, lit=False)

    def _build_streetlights(self, lights):
        if not lights:
            return
        poles, heads = [], []
        for light in lights:
            x, y, top = light['x'], light['y'], light['height']
            angle = math.atan2(light['lamp_y']-y, light['lamp_x']-x)
            arm_x, arm_y = (x+light['lamp_x'])/2, (y+light['lamp_y'])/2
            arm_length = math.hypot(light['lamp_x']-x, light['lamp_y']-y)
            poles += self._box_faces(x, y, angle, .22, .22, 0., top, (70, 74, 80))[0]
            poles += self._box_faces(arm_x, arm_y, angle, arm_length+.2, .14, top-.12, .12, (70, 74, 80))[0]
            heads += self._box_faces(light['lamp_x'], light['lamp_y'], angle, .9, .4, top-.32, .2, STREETLIGHT_COLOR)[0]
        self._mesh("streetlight-poles", poles)
        self._mesh("streetlight-lamps", heads, lit=False)

    def _vehicle_faces(self, obstacle):
        """박스 부품과 원통 타이어를 합쳐 외부 에셋 없이 차량을 만든다."""
        faces=[]
        angle=obstacle['angle'];c,s=math.cos(angle),math.sin(angle)
        for shape,x,y,z,w,l,h,color in vehicle_parts(obstacle):
            if shape=='wheel':
                # 차체 좌표계에서 횡방향 축을 가진 12각 원통.
                rings=[]
                for side in (-1,1):
                    ring=[]
                    for theta in np.linspace(0,2*math.pi,12,endpoint=False):
                        px=x+side*w/2;py=y+math.sin(theta)*l/2
                        ring.append((obstacle['x']+c*px-s*py,obstacle['y']+s*px+c*py,
                                     z+h/2+math.cos(theta)*h/2))
                    rings.append(ring)
                faces.extend([(rings[0],color),(rings[1],color)])
                for i in range(12):
                    j=(i+1)%12
                    faces.append(([rings[0][i],rings[0][j],rings[1][j],rings[1][i]],color))
            else:
                faces.extend(self._box_faces(obstacle['x']+c*x-s*y,obstacle['y']+s*x+c*y,
                                             angle,w,l,z,h,color)[0])
        return faces

    def update_obstacles(self,eye=None,forward=None):
        # 차체 형상은 재사용하고 위치와 방향만 갱신한다. 차량 메시를 매 프레임
        # 다시 생성하지 않으므로 저속 이동 중에도 카메라 갱신 비용이 일정하다.
        if self.obstacle_revision!=self.scenario['obstacle_revision']:
            for node in self.obstacle_nodes:node.removeNode()
            self.obstacle_nodes=[]
            for obstacle in self.scenario['obstacles']:
                local=dict(obstacle,x=0.,y=0.,angle=0.)
                buffer=_Faces()
                for points,color in self._vehicle_faces(local):buffer.polygon(points,color)
                positions,colors,triangles=buffer.arrays()
                gray=colors@np.array([.299,.587,.114])
                colors=gray[:,None]+(colors-gray[:,None])*self.style['saturation']
                self.obstacle_nodes.append(self._arrays_mesh(obstacle['id'],positions,colors,triangles))
            self.obstacle_revision=self.scenario['obstacle_revision']
        obstacles=self.scenario['obstacles']
        visible=[]
        for index,(o,node) in enumerate(zip(obstacles,self.obstacle_nodes)):
            radius=TRAFFIC_RENDER_DISTANCE+math.hypot(o['width'],o['length'])/2
            near=eye is None or (o['x']-eye[0])**2+(o['y']-eye[1])**2<=radius*radius
            if near and forward is not None:
                # 카메라 장착점이 아닌 플레이어 중심 기준으로 10m 넘게 뒤에 있는 차량만 제외한다.
                near=((o['x']-eye[0]+forward[0]*1.2)*forward[0]
                      +(o['y']-eye[1]+forward[1]*1.2)*forward[1])>=-TRAFFIC_BEHIND_CULL_DISTANCE
            if not near:
                if not node.isStashed():node.stash()
                continue
            if node.isStashed():node.unstash()
            visible.append(index)
        positions=np.array([(obstacles[i]['x'],obstacles[i]['y'],obstacles[i]['height']/2) for i in visible]).reshape(-1,3)
        lighting=self._light(positions)
        for index,light in zip(visible,lighting):
            obstacle=obstacles[index];node=self.obstacle_nodes[index]
            node.setPos(obstacle['x'],obstacle['y'],0.)
            node.setH(math.degrees(obstacle['angle']))
            node.setColorScale(float(light[0]),float(light[1]),float(light[2]),1.)

    def render(self, car, step):
        x, y = car.hull.position
        angle = float(car.hull.angle)
        forward = np.array([-math.sin(angle), math.cos(angle)])
        eye = np.array([x, y])+forward*1.2
        self.update_obstacles(eye,forward)
        self.camera.setPos(float(eye[0]), float(eye[1]), 1.5)
        self.camera.lookAt(float(eye[0]+forward[0]*20), float(eye[1]+forward[1]*20),
                           1.5-20*math.tan(PITCH_DOWN_RADIANS))
        self.sky.setPos(float(eye[0]), float(eye[1]), 1.5)
        signals={signal['id']:signal for signal in self.scenario['signals']}
        for signal, node in self.signal_nodes:
            signal=signals[signal['id']]
            red = signal_is_red(signal, step)
            if self._signal_colors.get(signal['id']) != red:
                node.setColorScale((1., .08, .06, 1.) if red else (.06, 1., .16, 1.))
                self._signal_colors[signal['id']] = red
        try:
            return self._read_frame()
        except (RuntimeError, AssertionError):
            # 비활성 GSG, 드라이버 예외, 불완전한 RGB 모두 같은 장면으로 한 번만 복구한다.
            if self.renderer != "gpu" or self.mode != "auto":
                raise
            self.switch_to_software()
            return self._read_frame()

    def _read_frame(self):
        self.engine.renderFrame()
        self.engine.syncFrame()
        if not self._active():
            raise RuntimeError("Panda3D camera renderer stopped; refusing to return a frozen frame")
        # 네이티브 BGRA를 읽으면 큰 RGB 재배열 복사를 피할 수 있다.
        data = self.texture.getRamImageAs("BGRA")
        if not data or len(data) != self._render_width*self._render_height*4:
            raise RuntimeError("Panda3D camera did not return a complete RGB framebuffer")
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(self._render_height,self._render_width,4)
        # 기존 2×2 정수 평균과 같은 결과를 C/SIMD 경로에서 계산한다. 화질·해상도는 같다.
        reduced=cv2.resize(pixels,(CAMERA_WIDTH,CAMERA_HEIGHT),interpolation=cv2.INTER_AREA)
        return cv2.flip(cv2.cvtColor(reduced,cv2.COLOR_BGRA2RGB),0)


    def close(self):
        if self._closed:
            return
        self._close_output()
        self.scene.removeNode()
        self._closed = True
