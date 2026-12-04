"""상공·전방 카메라가 공유하는 도로 표시와 seed별 장면 배치."""
import math
import numpy as np

LINE_WIDTH=.30
STOP_WIDTH=.70
DASH_LENGTH=2.
DASH_GAP=2.
# 맵: 모든 seed의 한 바퀴 길이는 같고, 도로 폭은 맵마다 일정하다.
TRACK_LENGTH=959.
TRACK_SCALE_RANGE=(.85,1.15)
HALF_WIDTH_RANGE=(3.6,5.0)  # 좌우 2개 차로 각각의 폭(m). 전체 도로 폭은 7.2~10.0m.
MIN_INNER_RADIUS=3.
MIN_ROAD_SEPARATION=4.
# 방해 차량: 시드별 고정 시간표로 30대가 움직인다. 플레이어 위치에는 반응하지 않는다.
OBSTACLE_COUNT=30
OBSTACLE_SPEED_KMH=6.
MOTORCYCLE_SPEED_KMH=12.
AGGRESSIVE_MOTORCYCLE_SPEED_KMH=18.
AGGRESSIVE_MOTORCYCLE_FRACTION=.35
MOTORCYCLE_LANE_CHANGE_DISTANCE=18.
AGGRESSIVE_LANE_CHANGE_DISTANCE=12.
MOTORCYCLE_WEAVE_AMPLITUDE=.55
MOTORCYCLE_WEAVE_WAVELENGTH=9.
TRAFFIC_CLEARANCE=.8  # 차량 사이 최소 횡방향 여유(m).
TRAFFIC_FOLLOWING_GAP=3.  # 차체 사이 최소 종방향 여유(m).
TRAFFIC_HEADWAY_SECONDS=1.  # 초기 배치 여유를 계산하는 기준.
TRAFFIC_RENDER_DISTANCE=120.  # 전방 화면의 차량 표시 반경(m).
TRAFFIC_BEHIND_CULL_DISTANCE=10.  # 플레이어 중심보다 이만큼(m) 넘게 뒤에 있는 차량은 두 화면에서 그리지 않는다.
TRAFFIC_PHYSICS_DISTANCE=60.  # 이보다 먼 차량은 Box2D broad phase에서도 제외한다.
OBSTACLE_GAP=15.
OBSTACLE_SIZE_RANGE=(1.2,3.2)
# 크기 표본 범위. 차종별 실제 폭/길이/높이는 VEHICLE_DIMENSIONS에 정의한다.
assert OBSTACLE_SIZE_RANGE[1] < HALF_WIDTH_RANGE[0]
OBSTACLE_HEIGHT_RATIO=(.8,1.2)
OBSTACLE_EDGE_CLEARANCE=.4
OBSTACLE_LANE_JITTER=.15  # 좁은 차로 중앙에서 허용하는 초기 횡방향 편차(m).
# 중앙 점선으로 나뉜 좌우 2개 차로에 같은 수의 장애물을 배치한다.
OBSTACLE_LATERAL_BANDS=2
SPAWN_CLEARANCE=12.  # 균등 배치를 위해 출발 차량 주변만 보호한다.
MAX_STEPS_SECONDS=300.  # 교통 안전 조건을 보장하는 주행 시간(채점 최대 300초).
TRAFFIC_SLOT_EXCURSION=1.5  # 슬롯 중심 대비 종방향 편차 상한 E(m). 모든 슬롯은 같은 기본 속도로 움직인다.
TRAFFIC_MIN_SPEED_KMH=3.0
PLAYER_PASSING_WIDTH=2.5  # 플레이어 최대 차체/바퀴 폭 2.48m를 상회한다.
PLAYER_PASSING_LENGTH=6.0
PLAYER_LENGTH=5.0  # 플레이어 차체 길이(m): 중심 앞 2.6m, 뒤 2.4m.
PLAYER_WHEELBASE=3.24
PLAYER_MAX_WHEEL_ANGLE=.4  # rad, 앞바퀴 joint 한계(조향 30도)
PASSING_SIDE_MARGIN=.3
PASSING_LONGITUDINAL_MARGIN=1.0
SCRIPTED_COLLISION_CLEARANCE=.4
TRAFFIC_SWEEP_PADDING=.1  # 20ms 동안의 이동(최대 18km/h=0.1m)을 감싸는 여유(m).
TRAFFIC_MAX_HEADING=.6  # 오토바이 차체가 도로 방향과 이루는 최대 각(rad).
# 신호: 정지선 15m 전 진입 후 3초 뒤 녹색. 신호등은 정지선 너머 도로 밖에 둔다.
APPROACH_DISTANCE=15.
WAIT_STEPS=150
SIGNAL_RANGE=(.3,.8)
SIGNAL_OFFSET_RANGE=(12.,18.)
SIGNAL_SIDE_CLEARANCE=1.
SIGNAL_POLE_HEIGHT=3.6
SIGNAL_APPROACH_VIEW=40.
SIGNAL_STRAIGHT_SPAN=math.radians(2.)
# 날씨와 밤 가로등.
WEATHERS=('clear','cloudy','sunset','night')
STREETLIGHT_SPACING=26.
STREETLIGHT_HEIGHT=7.
STREETLIGHT_ARM=2.
STREETLIGHT_SIDE_CLEARANCE=1.2


class RoadGeometry:
    def __init__(self,track,half_width):
        values=np.asarray(track,float)
        self.points=values[:,2:4]
        self.normals=np.column_stack((np.cos(values[:,1]),np.sin(values[:,1])))
        self.lengths=np.linalg.norm(np.roll(self.points,-1,axis=0)-self.points,axis=1)
        self.starts=np.r_[0.,np.cumsum(self.lengths)]
        self.length=float(self.starts[-1]);self.half_width=half_width
        left=self.points-self.normals*half_width
        right=self.points+self.normals*half_width
        self.quads=np.stack((left,right,np.roll(right,-1,axis=0),np.roll(left,-1,axis=0)),axis=1)

    def pose(self,s):
        s=float(s)%self.length
        i=min(len(self.points)-1,int(np.searchsorted(self.starts,s,side='right')-1))
        t=(s-self.starts[i])/self.lengths[i];j=(i+1)%len(self.points)
        return (1-t)*self.points[i]+t*self.points[j],(1-t)*self.normals[i]+t*self.normals[j]

    def headings(self,s):
        """여러 경로 위치의 도로 법선 방향(rad)을 한 번에 계산한다."""
        s=np.asarray(s,float)%self.length
        i=np.clip(np.searchsorted(self.starts,s,side='right')-1,0,len(self.points)-1)
        t=((s-self.starts[i])/self.lengths[i])[...,None];j=(i+1)%len(self.points)
        normal=(1-t)*self.normals[i]+t*self.normals[j]
        return np.arctan2(normal[...,1],normal[...,0])

    def strip(self,start,end,left,right):
        p,n=self.pose(start);q,m=self.pose(end)
        return [(p+n*left).tolist(),(p+n*right).tolist(),(q+m*right).tolist(),(q+m*left).tolist()]

    def distance(self,a,b):
        return abs((a-b+self.length/2)%self.length-self.length/2)

    def contains(self,points):
        """각 점이 실제 도로 quad 중 하나 안에 있는지 검사한다."""
        edges=np.roll(self.quads,-1,axis=1)-self.quads
        relative=np.asarray(points)[:,None,None,:]-self.quads[None,:,:,:]
        cross=edges[None,:,:,0]*relative[:,:,:,1]-edges[None,:,:,1]*relative[:,:,:,0]
        inside=np.all(cross>=-1e-7,axis=2)|np.all(cross<=1e-7,axis=2)
        return bool(np.all(np.any(inside,axis=1)))


def signal_heading_span(road,s):
    """정지선 전방 40m부터 가장 먼 신호등 위치 뒤 5m까지의 도로 방향 변화."""
    offsets=np.linspace(-SIGNAL_APPROACH_VIEW,SIGNAL_OFFSET_RANGE[1]+5.,32)
    angles=road.headings(np.asarray(s,float)[...,None]+offsets)
    return np.ptp(np.unwrap(angles,axis=-1),axis=-1)


def signal_candidates(road):
    """출발선에서 먼 직선 구간의 정지선 후보(경로 위치, m)."""
    candidates=np.arange(road.length*SIGNAL_RANGE[0],road.length*SIGNAL_RANGE[1],2.)
    return candidates[signal_heading_span(road,candidates)<=SIGNAL_STRAIGHT_SPAN]


def normalize_track(track,half_width):
    """gym 중심선을 TRACK_LENGTH로 균일하게 확대/축소한다.

    방향(beta)은 그대로이다. 도로 안쪽 경계가 접히거나, 멀리 떨어진 구간끼리 겹치거나,
    신호등을 둘 직선이 없으면 None을 반환하고 호출자가 같은 난수열로 다시 생성한다.
    """
    values=np.asarray(track,float)
    points=values[:,2:4]
    segments=np.roll(points,-1,axis=0)-points
    lengths=np.linalg.norm(segments,axis=1)
    scale=TRACK_LENGTH/float(lengths.sum())
    if not TRACK_SCALE_RANGE[0]<=scale<=TRACK_SCALE_RANGE[1]:
        return None
    points=points*scale;lengths=lengths*scale
    headings=np.arctan2(segments[:,1],segments[:,0])
    turns=np.angle(np.exp(1j*(np.roll(headings,-1)-headings)))
    window=3
    arc=np.convolve(np.r_[lengths,lengths[:window-1]],np.ones(window),'valid')
    bend=np.abs(np.convolve(np.r_[turns,turns[:window-1]],np.ones(window),'valid'))
    if np.min(arc/np.maximum(bend,1e-9))<half_width+MIN_INNER_RADIUS:
        return None
    starts=np.r_[0.,np.cumsum(lengths)[:-1]]
    along=np.abs(starts[:,None]-starts[None,:]);along=np.minimum(along,TRACK_LENGTH-along)
    far=along>4*half_width+8.
    separation=np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2)
    if far.any() and separation[far].min()<2*half_width+MIN_ROAD_SEPARATION:
        return None
    result=[(float(a),float(b),float(x),float(y)) for (a,b),(x,y) in zip(values[:,:2],points)]
    if not len(signal_candidates(RoadGeometry(result,half_width))):
        return None
    return result


def place_signal(road,rng,index=0):
    """seed로 직선 구간의 정지선과, 그 너머 12~18m 도로 밖 신호등 위치를 고른다."""
    stop_s=float(rng.choice(signal_candidates(road)))
    offset=float(rng.uniform(*SIGNAL_OFFSET_RANGE))
    stop,normal=road.pose(stop_s)
    pole_center,pole_normal=road.pose(stop_s+offset)
    pole=pole_center+pole_normal/np.linalg.norm(pole_normal)*(road.half_width+SIGNAL_SIDE_CLEARANCE)
    return dict(id=f'signal_{index}',x=float(pole[0]),y=float(pole[1]),
                angle=math.atan2(normal[1],normal[0]),stop_x=float(stop[0]),stop_y=float(stop[1]),
                stop_s=stop_s,offset=offset,half_width=float(road.half_width),height=SIGNAL_POLE_HEIGHT,
                stop_polygon=road.strip(stop_s-STOP_WIDTH/2,stop_s+STOP_WIDTH/2,-road.half_width,road.half_width),
                trigger_step=None,green_step=None)


def streetlight_layout(road,rng,signals):
    """밤 맵의 가로등. 도로 양쪽에 번갈아 두고 등은 도로 쪽으로 2m 내민다."""
    lights=[]
    phase=float(rng.uniform(0.,STREETLIGHT_SPACING))
    for index,s in enumerate(np.arange(phase,road.length-STREETLIGHT_SPACING/2,STREETLIGHT_SPACING)):
        side=1. if index%2==0 else -1.
        center,normal=road.pose(s)
        normal=normal/np.linalg.norm(normal)*side
        pole=center+normal*(road.half_width+STREETLIGHT_SIDE_CLEARANCE)
        lamp=pole-normal*STREETLIGHT_ARM
        if any(math.hypot(pole[0]-signal['x'],pole[1]-signal['y'])<6. for signal in signals):
            continue
        lights.append(dict(x=float(pole[0]),y=float(pole[1]),lamp_x=float(lamp[0]),lamp_y=float(lamp[1]),
                           height=STREETLIGHT_HEIGHT))
    return lights


def road_markings(track,half_width):
    road=RoadGeometry(track,half_width);polygons=[]
    # 실제 road quad의 양쪽 변을 따라 연속 띠를 만듭니다.
    for i in range(len(road.points)):
        a,b=road.starts[i:i+2]
        polygons.append(road.strip(a,b,-half_width,-half_width+LINE_WIDTH))
        polygons.append(road.strip(a,b,half_width-LINE_WIDTH,half_width))
    # 곡선의 segment 경계에서 나눠 그려 선이 도로 밖으로 잘리지 않게 합니다.
    for start in np.arange(0,road.length,DASH_LENGTH+DASH_GAP):
        end=min(start+DASH_LENGTH,road.length)
        cuts=[start,*road.starts[(road.starts>start)&(road.starts<end)],end]
        for a,b in zip(cuts,cuts[1:]):polygons.append(road.strip(a,b,-LINE_WIDTH/2,LINE_WIDTH/2))
    return polygons


def start_line_markings(track, half_width):
    """출발 좌표(s=0)를 가로지르는 흑백 두 줄. 두 렌더러가 공유합니다."""
    road = RoadGeometry(track, half_width)
    columns = 16
    width = 2*(half_width-LINE_WIDTH)
    cell = width/columns
    tiles = []
    for row in range(2):
        for column in range(columns):
            left = -width/2+column*cell
            polygon = road.strip((row-1)*cell, row*cell, left, left+cell)
            color = (245,245,245) if (row+column)%2 == 0 else (30,30,30)
            tiles.append((polygon, color))
    return tiles


# 기존 크기 표본을 다섯 구간으로 분류한다. 실제 충돌 크기는 차종별 치수(m)를 쓴다.
# (하한 포함, 상한 미포함), 마지막 구간은 상한 포함.
VEHICLE_SIZE_BINS=(1.6,2.0,2.4,2.8)
VEHICLE_DIMENSIONS={
    'delivery_motorcycle':(.75,1.9,1.35),
    'sport_motorcycle':(.8,2.1,1.15),
    'sedan':(1.8,4.4,1.45),
    'suv':(1.95,4.6,1.8),
    'cargo_truck':(2.35,6.8,3.1),
    'tour_bus':(2.5,9.,3.2),
    'container_trailer':(2.5,12.,3.8),
}
VEHICLE_COLORS={
    'delivery_motorcycle':(60,170,110),'sport_motorcycle':(220,60,45),
    'sedan':(65,125,195),'suv':(205,210,220),'cargo_truck':(225,160,55),
    'tour_bus':(60,155,185),'container_trailer':(185,85,55),
}


def vehicle_spec(size,variant=0):
    """난수를 추가 소비하지 않아 같은 seed의 차종 선택이 재현된다."""
    group=int(np.searchsorted(VEHICLE_SIZE_BINS,size,side='right'))
    kinds=(('delivery_motorcycle',),('sport_motorcycle',),('sedan','suv'),
           ('cargo_truck','tour_bus'),('container_trailer',))[group]
    kind=kinds[variant%len(kinds)]
    # 구간 안에서도 크기가 조금씩 달라진다.
    lower=(1.2,1.6,2.,2.4,2.8)[group]
    scale=.95+.1*float(np.clip((size-lower)/.4,0.,1.))
    width,length,height=(value*scale for value in VEHICLE_DIMENSIONS[kind])
    return kind,width,length,height


def vehicle_parts(obstacle):
    """외형 부품: (모양, 횡/종 위치, 바닥높이, 폭, 길이, 높이, RGB).

    차체 좌표계의 +y가 전방. 전방 카메라와 상공 화면이 같은 부품을 사용한다.
    모든 부품은 물리 충돌 직사각형 내부에 둔다. 차종 없는 과거 재생 데이터도 지원한다.
    """
    w,l,h=obstacle['width'],obstacle['length'],obstacle['height']
    kind=obstacle.get('vehicle_type')
    if kind is None:return [('box',0.,0.,0.,w,l,h,(236,139,38))]
    color=VEHICLE_COLORS[kind];dark=(28,31,36);glass=(45,75,95)
    parts=[]
    def box(x,y,z,bw,bl,bh,c):
        parts.append(('box',x*w,y*l,z*h,bw*w,bl*l,bh*h,c))
    def wheels(axles, radius=.14):
        # 축은 횡방향. 오토바이는 중앙 타이어, 나머지는 좌우 타이어.
        bike='motorcycle' in kind
        for y in axles:
            for x in ((0.,) if bike else (-.44,.44)):
                parts.append(('wheel',x*w,y*l,0.,w*(.24 if bike else .12),h*radius*2,h*radius*2,dark))
    if 'motorcycle' in kind:
        wheels((-.33,.33),.23)
        box(0,0,.23,.38,.7,.18,color)  # 프레임과 엔진
        box(0,.12,.43,.65,.26,.2,color)  # 연료 탱크 / 카울
        box(0,-.15,.45,.55,.3,.10,dark)  # 안장
        box(0,.31,.62,.95,.035,.06,(150,155,160))  # 핸들
        box(0,.30,.52,.18,.05,.15,(150,155,160))
        if kind=='delivery_motorcycle':
            box(0,-.30,.55,.9,.32,.45,(65,180,120))  # 배달 상자
            box(0,-.30,.94,.94,.34,.06,(230,235,225))
        else:
            box(0,.30,.63,.6,.16,.37,glass)  # 스포츠 바이크 윈드스크린
        box(0,.39,.46,.3,.04,.12,(245,240,205))
        box(0,-.47,.27,.3,.025,.10,(220,40,35))
    else:
        tall=kind in ('cargo_truck','tour_bus','container_trailer')
        wheels((-.34,.32) if not tall else (-.37,-.23,.35),.12 if tall else .20)
        box(0,0,.18,.88,.96,.12,dark)  # 차대
        if kind in ('sedan','suv'):
            box(0,0,.28,.98,.98,.28,color)
            box(0,-.04,.56,.80,.50,.32,glass)
            box(0,-.04,.88,.84,.52,.12,color)
            # 측면 창문 기둥
            for x in (-.41,.41):box(x,-.04,.56,.025,.025,.32,color)
        elif kind=='tour_bus':
            box(0,0,.27,.98,.98,.69,color)
            box(0,0,.96,.98,.98,.04,(215,220,225))
            for y in (-.35,-.18,-.01,.16,.33):
                box(0,y,.60,1.,.14,.24,glass)
            box(0,.475,.55,.85,.025,.33,glass)
        else:
            trailer=kind=='container_trailer'
            cargo_length=.70 if trailer else .63
            box(0,-.13,.30,.98,cargo_length,.70,color)
            # 컨테이너 주름 / 적재함 패널
            for y in np.linspace(-.13-cargo_length/2+.025,-.13+cargo_length/2-.025,10 if trailer else 6):
                box(0,float(y),.33,1.,.012,.64,tuple(int(c*.8) for c in color))
            box(0,.35,.24,.95,.25,.44,(225,225,215))
            box(0,.35,.68,.95,.25,.08,(225,225,215))
            box(0,.478,.48,.80,.02,.19,glass)
            for x in (-.478,.478):box(x,.35,.47,.012,.19,.20,glass)
        # 전조등·후미등. 신호등과 구분되도록 발광시키지 않는다.
        for x in (-.32,.32):
            box(x,.493,.30,.20,.014,.09,(245,240,205))
            box(x,-.493,.30,.18,.014,.09,(190,35,30))
    return parts


def vehicle_top_polygons(obstacle):
    """낮은 부품부터 그리는 상공 화면 형상."""
    angle=obstacle['angle'];c,s=math.cos(angle),math.sin(angle)
    for shape,x,y,z,w,l,h,color in sorted(vehicle_parts(obstacle),key=lambda part:part[3]+part[6]):
        x,y=obstacle['x']+c*x-s*y,obstacle['y']+s*x+c*y
        corners=np.array([[-w/2,-l/2],[w/2,-l/2],[w/2,l/2],[-w/2,l/2]])
        rotation=np.array([[c,-s],[s,c]])
        yield corners@rotation.T+[x,y],color


def traffic_pose(road,s,lateral):
    """중심선 호 좌표와 차로 내 횡방향 위치로 차량 자세를 복원한다."""
    center,normal=road.pose(s)
    normal=normal/np.linalg.norm(normal)
    return center+normal*lateral,math.atan2(normal[1],normal[0])


def traffic_lateral(road,obstacle,travel_s):
    """이동한 거리에 따라 차선 변경과 흔들림을 계산한다. 정지하면 동작도 멈춘다."""
    lateral=obstacle['lateral'];slope=0.
    change=obstacle.get('lane_change')
    if change:
        t=float(np.clip((travel_s-change['start_s'])/change['distance'],0.,1.))
        lateral+= (change['target_lateral']-lateral)*(t*t*(3-2*t))
        slope=(change['target_lateral']-obstacle['lateral'])*6*t*(1-t)/change['distance']
    amplitude=obstacle.get('weave_amplitude',0.)
    if amplitude:
        distance=max(0.,travel_s-obstacle.get('initial_s',obstacle['s']))
        t=min(1.,distance/8.);envelope=t*t*(3-2*t)
        frequency=2*math.pi/MOTORCYCLE_WEAVE_WAVELENGTH
        phase=distance*frequency+obstacle.get('weave_phase',0.)
        lateral+=amplitude*envelope*math.sin(phase)
        slope+=amplitude*(6*t*(1-t)/8.*math.sin(phase)+envelope*frequency*math.cos(phase))
    limit=road.half_width-obstacle['width']/2-OBSTACLE_EDGE_CLEARANCE
    clipped=float(np.clip(lateral,-limit,limit))
    if clipped!=lateral:slope=0.
    return clipped,slope


def traffic_vehicle_pose(road,obstacle,travel_s):
    lateral,slope=traffic_lateral(road,obstacle,travel_s)
    position,angle=traffic_pose(road,travel_s,lateral)
    if abs(slope)>1e-9:
        headings=road.headings(np.array([travel_s-.25,travel_s+.25]))
        curvature=float((headings[1]-headings[0]+math.pi)%(2*math.pi)-math.pi)/.5
        angle-=math.atan2(slope,max(.25,1+curvature*lateral))
    return position,angle


def sample_obstacle(road,rng,identifier,others,signals,car_s,travel,car_position=None,lateral_band=None):
    size=float(rng.uniform(*OBSTACLE_SIZE_RANGE))
    rng.uniform(*OBSTACLE_HEIGHT_RATIO)  # 기존 seed의 난수 스트림 순서를 유지한다.
    variant=sum(identifier.encode('utf-8'))
    vehicle_type,width,length,height=vehicle_spec(size,variant)
    limit=road.half_width-width/2-OBSTACLE_EDGE_CLEARANCE
    if limit<=0:raise ValueError('장애물을 안전하게 배치하기에 도로가 너무 좁습니다.')
    if lateral_band is None:lateral_band=int(rng.integers(OBSTACLE_LATERAL_BANDS))
    if not 0<=lateral_band<OBSTACLE_LATERAL_BANDS:raise ValueError('잘못된 장애물 차로 번호입니다.')
    # 차량 크기에 따라 차로 중앙이 이동하지 않도록 실제 도로 폭으로 차로를 나눈다.
    band_width=2*road.half_width/OBSTACLE_LATERAL_BANDS
    lane_center=-road.half_width+(lateral_band+.5)*band_width
    spread=min(OBSTACLE_LANE_JITTER,band_width/2-width/2-OBSTACLE_EDGE_CLEARANCE)
    if spread<=0:raise ValueError('차로 안에 장애물을 안전하게 배치할 수 없습니다.')
    lower,upper=lane_center-spread,lane_center+spread
    # 긴 트레일러도 차체 길이에 비례한 간격을 확보한다.
    def minimum_gap(other):
        return max(OBSTACLE_GAP,(math.hypot(width,length)+math.hypot(other['width'],other['length']))/2
                   +max(TRAFFIC_FOLLOWING_GAP,AGGRESSIVE_MOTORCYCLE_SPEED_KMH/3.6*TRAFFIC_HEADWAY_SECONDS))
    for _ in range(5000):
        ahead=float(rng.uniform(35,road.length-35));s=(car_s+ahead)%road.length
        if any(road.distance(s,o['s'])<minimum_gap(o) for o in others):continue
        # 출발선 전후와 신호등 접근 구간은 초기 랜덤 배치에서 비웁니다.
        protected=[0.,*[signal['stop_s'] for signal in signals]]
        if any(road.distance(s,point)<SPAWN_CLEARANCE for point in protected):continue
        center,normal=road.pose(s)
        normal=normal/np.linalg.norm(normal)
        # 중앙이 가장 높은 삼각분포: 허용 범위의 가운데 절반에 들어갈 확률은 75%.
        lateral=float(rng.triangular(lower,lane_center,upper))
        position=center+normal*lateral
        forward=np.array([-normal[1],normal[0]])
        corners=np.array([position+normal*a*width/2+forward*b*length/2 for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
        if not road.contains(np.vstack((corners,(corners+np.roll(corners,-1,axis=0))/2))):continue
        if any(np.linalg.norm(position-road.pose(point)[0])<SPAWN_CLEARANCE for point in protected):continue
        if any(np.linalg.norm(position-[signal['x'],signal['y']])<SPAWN_CLEARANCE for signal in signals):continue
        if any(np.linalg.norm(position-[o['x'],o['y']])<minimum_gap(o) for o in others):continue
        if car_position is not None and np.linalg.norm(position-car_position)<SPAWN_CLEARANCE:continue
        return dict(id=identifier,generation=0,s=s,pass_at=travel+ahead+6.,x=float(position[0]),y=float(position[1]),
                    angle=math.atan2(normal[1],normal[0]),width=width,length=length,height=height,
                    size=size,vehicle_type=vehicle_type,
                    lateral=lateral,lateral_band=lateral_band)
    raise RuntimeError('안전 간격을 만족하는 장애물 위치를 찾지 못했습니다.')




# ---------------------------------------------------------------------------
# 교통 안전 조건(수식). 생성은 아래 식을 만족하는 차종·주행 파라미터만 사용한다.
#
#   기호: L 트랙 길이, N=30, D=L/N 슬롯 간격, Δ 반폭(차로 1개 폭), v_b 기본 속도, T 보장 시간
#   종방향: 차량 i의 경로 위치 s_i(t)=s_i0+v_b·t+u_i(t), |u_i|≤E_i
#        (오토바이 E_i=E, 나머지 0) → 이웃 중심 간격 ≥ D-E_i-E_{i+1}
#   곡률: κ_i = 차량 i가 T초 동안 지나갈 구간 [s_i0-E_i-ρ_i, s_i0+v_b·T+E_i+ρ_i]의 최대 |곡률|
#   횡방향 범위 e_i: 차체 중심 횡위치 |q|≤q_c 일 때 차체의 |q| ≤ q_c+e_i
#        커브에서 직사각형은 곡률 중심 반대쪽(바깥)으로만 sag(R)=√((R+w/2)²+(l/2)²)-R-w/2 만큼 더 나간다.
#        차로 유지(한쪽 차로, 좌/우 커브 곡률 κ_in·κ_out을 따로 구함):
#          가장자리 쪽 e_edge=w/2+sag(1/κ_out+q_c)   (바깥 차로일 때 도로 끝으로 돌출)
#          중앙선 쪽  e_mid =w/2+sag(1/κ_in-q_c)    (안쪽 차로일 때 반대 차로로 돌출)
#        차로 변경: e=(w/2)cosβ+(l/2)sinβ+√(R²+ρ²)-R, R=1/κ-q_c   (β: 도로 대비 차체 각)
#   종방향 범위 A_i(중심선 호 길이, 곡률 중심 쪽 최대 횡위치 q_in):
#        차로 유지 (l/2)/(1-κ_in·q_in), 차로 변경 ρ/(1-κ·q_max)
#
#   (1) 도로 안:          q_c+e_edge ≤ Δ-c_edge   (차로 변경은 q_c+e)
#   (2) 단면 통과 폭:      차로 유지 1.5Δ-J-e_mid ≥ P,  차로 변경 Δ-e ≥ P   (P=플레이어 폭+여유)
#   (3) 이웃 차량 사이:    D-E_i-E_{i+1}-A_i-A_{i+1} ≥ G
#        G = 플레이어 길이 + 최대 조향 S자 차로 변경 거리 2√(R_t·Δ-Δ²/4) + 여유, R_t=축간거리/tan(최대 조향)
#   다각형 도로 보정: 중심선은 꼭짓점 회전각 τ_k인 꺾은선이고 법선은 꼭짓점에서 양쪽 현의 이등분선이다.
#        도로 가장자리(꼭짓점 오프셋을 잇는 직선)는 원호보다 안쪽이므로 유효 반폭 Δ'=Δ·cos(τ_max/2),
#        현 중점의 반경은 R·cos(τ/2)이므로 κ'=κ/cos(τ_max/2)를 쓴다. 법선이 이등분선에서 ε만큼
#        어긋난 꼭짓점(트랙 이음매)을 지나는 차량은 차체가 ε만큼 더 기운 것으로 계산한다:
#        e += (l/2)sinε 형태로 β→β+ε, 차로 유지 A의 반길이는 (l/2)cosε+(w/2)sinε.
#   위 식들의 Δ, κ는 모두 Δ', κ'로 계산한다.
#
#   (3)이 성립하면 두 차량의 호 구간이 G 이상 떨어져 서로 겹칠 수 없고(충돌 불가),
#   어느 단면에도 차량이 최대 1대라서 (2)의 통로가 항상 열려 있으며, 이웃 차량의 통로가
#   반대쪽이어도 그 사이 G 구간에서 플레이어가 반대 차로로 옮겨 갈 수 있다(길막 불가).
#
#   오토바이 차로 변경/흔들림은 (1)(2)를 만족하는 최대 차체 각 β*에서 기울기 상한
#   S=tanβ*·(1-κ·q_c)를 얻고, 차로 변경 거리 d ≥ 1.5·(Δ+J)/S,
#   흔들림(체류 구간에서만) W·(2π/λ+π/체류 길이) ≤ S 로 정한다.
# ---------------------------------------------------------------------------
VEHICLE_DOWNSIZE=('container_trailer','tour_bus','cargo_truck','suv','sedan','sport_motorcycle','delivery_motorcycle')
TRAFFIC_EDGE_CLEARANCE=.2  # 차체와 도로 가장자리 사이 최소 여유(m).
MAX_LANE_CHANGE_DISTANCE=60.  # 이보다 길게 풀리면 차로 변경 대신 차로를 유지한다.
MAX_WEAVE_WAVELENGTH=30.


class TrafficEnvelope:
    """맵 형상(반폭, 곡률)과 보장 시간으로 교통 안전 조건을 닫힌 식으로 계산한다."""
    def __init__(self,road,duration):
        self.road=road;self.half_width=hw=road.half_width;self.duration=float(duration)
        self.spacing=road.length/OBSTACLE_COUNT
        self.excursion=TRAFFIC_SLOT_EXCURSION
        self.base_speed=OBSTACLE_SPEED_KMH/3.6
        self.passing_width=PLAYER_PASSING_WIDTH+PASSING_SIDE_MARGIN
        self.turn_radius=PLAYER_WHEELBASE/math.tan(PLAYER_MAX_WHEEL_ANGLE)
        self.passing_gap=(PLAYER_LENGTH+2*math.sqrt(max(0.,self.turn_radius*hw-hw*hw/4))
                          +PASSING_LONGITUDINAL_MARGIN)
        # 꺾은선 보정: 꼭짓점 회전각 τ, 이등분선 대비 법선 어긋남 ε.
        chords=np.roll(road.points,-1,axis=0)-road.points
        chord_angle=np.arctan2(chords[:,1],chords[:,0])
        wrap=lambda x:(x+math.pi)%(2*math.pi)-math.pi
        vertex_turn=wrap(chord_angle-np.roll(chord_angle,1))
        forward=np.arctan2(road.normals[:,1],road.normals[:,0])+math.pi/2
        self._vertex_tilt=np.abs(wrap(forward-np.roll(chord_angle,1)-vertex_turn/2))
        self.vertex_turn_max=float(np.abs(vertex_turn).max())
        chord_factor=math.cos(self.vertex_turn_max/2)
        self.effective_half_width=hw*chord_factor
        # 중심선 방향각의 0.25m 간격 변화율. 앞뒤 칸의 최댓값으로 보간 오차를 덮는다.
        self._step=.25
        grid=np.arange(0.,road.length,self._step)
        headings=np.unwrap(road.headings(np.r_[grid,road.length]))
        rate=np.diff(headings)/self._step
        spread=lambda r:np.maximum.reduce((r,np.roll(r,1),np.roll(r,-1)))
        # [0]: 법선각 증가(곡률 중심이 q<0 쪽), [1]: 법선각 감소(곡률 중심이 q>0 쪽)
        self._turn=np.stack((spread(np.maximum(rate,0.)),spread(np.maximum(-rate,0.))))/chord_factor
        self._kappa=self._turn.max(axis=0)

    def tilt(self,start,end):
        """경로 구간 [start,end]에 있는 꼭짓점의 최대 법선 어긋남 ε(rad)."""
        if end-start>=self.road.length:return float(self._vertex_tilt.max())
        starts=self.road.starts[:-1];L=self.road.length
        a=start%L;b=a+(end-start)
        inside=((starts>=a)&(starts<=b))|((starts+L>=a)&(starts+L<=b))
        return float(self._vertex_tilt[inside].max()) if inside.any() else 0.

    def turns(self,start,end):
        """경로 구간 [start,end]에서 (q<0 쪽 중심 곡률, q>0 쪽 중심 곡률)의 최댓값."""
        count=self._turn.shape[1]
        if end-start>=self.road.length:return self._turn.max(axis=1)
        a=int(math.floor((start%self.road.length)/self._step));n=int(math.ceil((end-start)/self._step))+2
        return self._turn[:,(a+np.arange(n))%count].max(axis=1)

    def interval(self,s0,radius,excursion):
        return s0-excursion-radius,s0+self.base_speed*self.duration+excursion+radius

    def curvature(self,s0,radius,excursion):
        return float(self.turns(*self.interval(s0,radius,excursion)).max())

    @staticmethod
    def sagitta(radius,reach):
        """반경 radius 원의 접선 방향으로 reach만큼 떨어진 점이 바깥으로 벗어나는 양."""
        if not math.isfinite(radius):return 0.
        if radius<=0.:return math.inf
        return math.hypot(radius,reach)-radius

    def _finish(self,kind,motion,center,edge_extent,arc,excursion,kappa,free,inner=None):
        """식 (1)(2)와 좌표계 유효 조건(κ·q<0.9)을 검사하고 기록을 만든다."""
        hw=self.effective_half_width;q_max=center+edge_extent
        if inner is not None and inner>=.9:return None
        if q_max>hw-TRAFFIC_EDGE_CLEARANCE+1e-12:return None
        if free<self.passing_width:return None
        return dict(vehicle_type=kind,motion=motion,kappa=kappa,center_max=center,extent=edge_extent,
                    q_max=q_max,arc=arc,excursion=excursion,free=free)

    @staticmethod
    def bulge(radius,width,length):
        """반경 radius 차로를 따르는 w×l 직사각형이 곡률 중심 반대쪽으로 더 나가는 양."""
        if not math.isfinite(radius):return 0.
        if radius<=width/2:return math.inf
        return math.hypot(radius+width/2,length/2)-radius-width/2

    def lane_keeping(self,kind,s0,width,length,jitter,side,excursion=0.):
        """side(-1: q<0 차로, +1: q>0 차로) 중앙 ±jitter를 유지하는 차량의 조건. 만족하지 못하면 None."""
        hw=self.half_width;hw_eff=self.effective_half_width;pad=TRAFFIC_SWEEP_PADDING
        center_hi=hw/2+jitter;center_lo=hw/2-jitter
        rho=math.hypot(width,length)/2;span=self.interval(s0,rho,excursion)
        toward_negative,toward_positive=self.turns(*span)
        k_in,k_out=(toward_positive,toward_negative) if side>0 else (toward_negative,toward_positive)
        tilt=self.tilt(*span)
        lateral=width/2*math.cos(tilt)+length/2*math.sin(tilt)+pad
        e_edge=lateral+self.bulge(1/k_out+center_lo if k_out>1e-9 else math.inf,width,length)
        e_mid=lateral+self.bulge(1/k_in-center_hi if k_in>1e-9 else math.inf,width,length)
        # 곡률 중심 쪽 최대 횡위치: 안쪽 차로면 q_c+w/2, 바깥 차로면 중앙선을 넘는 만큼만.
        inner_in=k_in*(center_hi+lateral);inner_out=k_out*max(0.,lateral-center_lo)
        if max(inner_in,inner_out)>=.9:return None
        arc=(length/2*math.cos(tilt)+width/2*math.sin(tilt)+pad)/(1-max(inner_in,inner_out))
        result=self._finish(kind,'lane_keeping',center_hi,e_edge,arc,excursion,max(k_in,k_out),
                            hw_eff+center_lo-e_mid)
        if result:result.update(side=side,kappa_inner=float(k_in),kappa_outer=float(k_out),
                                extent_center=e_mid,tilt=tilt)
        return result

    def roaming(self,kind,s0,width,length,reach,heading,excursion):
        """두 차로를 오가는 차량(|q|≤Δ/2+reach, 차체 각≤heading)의 조건."""
        hw=self.half_width;center=hw/2+reach
        rho=math.hypot(width,length)/2;span=self.interval(s0,rho,excursion)
        k=float(self.turns(*span).max());angle=min(math.pi/2,heading+self.tilt(*span))
        radius=1/k-center if k>1e-9 else math.inf
        if radius<=0:return None
        extent=(width/2*math.cos(angle)+length/2*math.sin(angle)
                +self.sagitta(radius,rho)+TRAFFIC_SWEEP_PADDING)
        inner=k*(center+extent)
        if inner>=.9:return None
        result=self._finish(kind,'roaming',center,extent,(rho+TRAFFIC_SWEEP_PADDING)/(1-inner),
                            excursion,k,self.effective_half_width-extent,inner)
        if result:result.update(heading=heading)
        return result

    def max_heading(self,kind,s0,width,length,reach,excursion):
        """roaming 조건을 만족하는 최대 차체 각(이분법). 없으면 None."""
        if self.roaming(kind,s0,width,length,reach,0.,excursion) is None:return None
        if self.roaming(kind,s0,width,length,reach,TRAFFIC_MAX_HEADING,excursion):return TRAFFIC_MAX_HEADING
        low,high=0.,TRAFFIC_MAX_HEADING
        for _ in range(40):
            middle=(low+high)/2
            if self.roaming(kind,s0,width,length,reach,middle,excursion) is None:high=middle
            else:low=middle
        return low

    def gap(self,a,b):
        """이웃 슬롯 두 차량의 호 구간 사이 최소 빈 길이(식 (3)의 좌변-G가 아닌 빈 길이)."""
        return self.spacing-a['excursion']-b['excursion']-a['arc']-b['arc']

    def pair_ok(self,a,b):
        return self.gap(a,b)>=self.passing_gap


def kind_dimensions(kind,scale):
    return tuple(value*scale for value in VEHICLE_DIMENSIONS[kind])


def motorcycle_options(envelope,kind,s0,width,length,jitter,side,profile):
    """오토바이 주행 방식 후보(차로 변경+흔들림 → 흔들림 감소 → 차로 유지)를 식으로 푼다."""
    hw=envelope.half_width;E=envelope.excursion
    shortest=min(profile['first'],profile['dwell'])
    default=MOTORCYCLE_WEAVE_AMPLITUDE if profile['aggressive'] else 0.
    for amplitude in dict.fromkeys((default,default/2,0.)):
        reach=jitter+amplitude
        heading=envelope.max_heading(kind,s0,width,length,reach,E)
        if not heading:continue
        info=envelope.roaming(kind,s0,width,length,reach,heading,E)
        slope=math.tan(heading)*(1-info['kappa']*(hw/2+reach))
        distance=max(profile['change_distance'],1.5*(hw+jitter)/slope)
        if distance>MAX_LANE_CHANGE_DISTANCE:continue
        wavelength=MOTORCYCLE_WEAVE_WAVELENGTH
        if amplitude>0.:
            room=slope-amplitude*math.pi/shortest
            if room<=0.:continue
            wavelength=max(wavelength,2*math.pi*amplitude/room)
            if wavelength>MAX_WEAVE_WAVELENGTH:continue
        yield dict(info,scripted_lane_changes=True,scripted_change_distance=distance,
                   weave_amplitude=amplitude,weave_wavelength=wavelength,max_slope=slope)
    info=envelope.lane_keeping(kind,s0,width,length,jitter,side,E)
    if info:yield dict(info,scripted_lane_changes=False,weave_amplitude=0.)


def vehicle_options(envelope,kind,s0,width,length,jitter,side,profile):
    if 'motorcycle' in kind:
        yield from motorcycle_options(envelope,kind,s0,width,length,jitter,side,profile)
        return
    info=envelope.lane_keeping(kind,s0,width,length,jitter,side)
    if info:yield dict(info,scripted_lane_changes=False,weave_amplitude=0.)


def uniform_obstacles(road,rng,traffic_rng=None,duration=MAX_STEPS_SECONDS):
    """원 위 N개 점의 최소 간격을 최대화하는 등간격 배치(D=L/N)와 식 기반 차종·주행 계획.

    차종은 seed로 뽑되, 식 (1)(2)와 이웃 조건 (3)을 만족하는 가장 큰 차종/주행 방식으로 줄인다.
    다음 슬롯에 가장 작은 오토바이(차로 유지)가 항상 들어갈 수 있도록 남겨 두므로
    마지막 슬롯까지 반드시 해가 존재한다. 위치는 옮기지 않는다.
    """
    envelope=TrafficEnvelope(road,duration)
    spacing=envelope.spacing
    if spacing/2<SPAWN_CLEARANCE:raise ValueError('균등 배치를 위한 출발 여유가 부족합니다.')
    traffic_rng=np.random.default_rng(0) if traffic_rng is None else traffic_rng
    first_lane=int(rng.integers(2));hw=road.half_width
    # 가장 작은 차량(최대 배율 배달 오토바이, 차로 유지, 최대 편차)의 슬롯별 조건.
    small=kind_dimensions('delivery_motorcycle',1.05)
    sides=[-1 if (index+first_lane)%2==0 else 1 for index in range(OBSTACLE_COUNT)]
    floor=[envelope.lane_keeping('delivery_motorcycle',(index+.5)*spacing,small[0],small[1],
                                 OBSTACLE_LANE_JITTER,sides[index],envelope.excursion) for index in range(OBSTACLE_COUNT)]
    if any(f is None for f in floor) or any(not envelope.pair_ok(floor[i],floor[i-1]) for i in range(OBSTACLE_COUNT)):
        raise ValueError('가장 작은 차량도 안전 조건을 만족하지 못합니다(도로 형상 확인 필요).')
    obstacles=[]
    for index in range(OBSTACLE_COUNT):
        position_s=(index+.5)*spacing
        lane=(index+first_lane)%2
        size=float(rng.uniform(*OBSTACLE_SIZE_RANGE))
        kind,width,length,height=vehicle_spec(size,index)
        scale=width/VEHICLE_DIMENSIONS[kind][0]
        lane_center=(-.5 if lane==0 else .5)*hw
        lateral=float(rng.triangular(lane_center-OBSTACLE_LANE_JITTER,lane_center,lane_center+OBSTACLE_LANE_JITTER))
        jitter=abs(lateral-lane_center)
        profile=dict(aggressive=bool(traffic_rng.random()<AGGRESSIVE_MOTORCYCLE_FRACTION),
                     first=float(traffic_rng.uniform(18.,32.)),phase=float(traffic_rng.uniform(0.,2*math.pi)),
                     speed_phase=float(traffic_rng.uniform(0.,1.)))
        profile.update(dwell=float(traffic_rng.uniform(20.,30.) if profile['aggressive'] else traffic_rng.uniform(32.,46.)),
                       change_distance=AGGRESSIVE_LANE_CHANGE_DISTANCE if profile['aggressive'] else MOTORCYCLE_LANE_CHANGE_DISTANCE)
        # 앞 슬롯(0번은 마지막 슬롯의 최소 차량)과 뒤 슬롯의 최소 차량 모두와 식 (3)을 만족해야 한다.
        neighbours=[obstacles[-1]['envelope']] if obstacles else [floor[-1]]
        following=obstacles[0]['envelope'] if index==OBSTACLE_COUNT-1 else floor[(index+1)%OBSTACLE_COUNT]
        chosen=None
        for candidate in VEHICLE_DOWNSIZE[VEHICLE_DOWNSIZE.index(kind):]:
            width,length,height=kind_dimensions(candidate,scale)
            for option in vehicle_options(envelope,candidate,position_s,width,length,jitter,sides[index],profile):
                if all(envelope.pair_ok(n,option) for n in neighbours) and envelope.pair_ok(option,following):
                    chosen=candidate,width,length,height,option;break
            if chosen:break
        if chosen is None:raise ValueError('안전 조건을 만족하는 차종이 없습니다.')
        candidate,width,length,height,option=chosen
        bike='motorcycle' in candidate
        cruise=(AGGRESSIVE_MOTORCYCLE_SPEED_KMH if profile['aggressive'] else MOTORCYCLE_SPEED_KMH) if bike else OBSTACLE_SPEED_KMH
        envelope_record={key:option[key] for key in ('motion','kappa','center_max','extent','q_max','arc','excursion','free')}
        position,angle=traffic_pose(road,position_s,lateral)
        obstacle=dict(id=f'obstacle_{index}',generation=0,s=position_s,pass_at=position_s+6.,
            x=float(position[0]),y=float(position[1]),angle=angle,
            width=width,length=length,height=height,size=size,vehicle_type=candidate,requested_type=kind,
            lateral=lateral,lateral_band=lane,travel_s=position_s,initial_s=position_s,
            initial_lateral=lateral,initial_lane=lane,cruise_speed_kmh=cruise,speed_kmh=cruise,
            aggressive=bike and profile['aggressive'],scripted_lane_changes=option['scripted_lane_changes'],
            weave_amplitude=option['weave_amplitude'],lane_change=None,envelope=envelope_record)
        if bike:
            obstacle.update(scripted_speed_phase=profile['speed_phase'],weave_phase=profile['phase'],
                            scripted_first_change=profile['first'],scripted_dwell_distance=profile['dwell'])
        if option['scripted_lane_changes']:
            obstacle.update(scripted_change_distance=option['scripted_change_distance'],
                            weave_wavelength=option['weave_wavelength'],max_slope=option['max_slope'],
                            max_heading=option['heading'])
        obstacles.append(obstacle)
    gaps=[envelope.gap(obstacles[i-1]['envelope'],obstacles[i]['envelope']) for i in range(OBSTACLE_COUNT)]
    guarantees=dict(model='analytic_slot_envelope_v1',horizon_s=float(duration),spacing_m=spacing,
        base_speed_kmh=OBSTACLE_SPEED_KMH,max_longitudinal_excursion_m=envelope.excursion,
        required_gap_m=envelope.passing_gap,min_gap_m=float(min(gaps)),
        required_passing_width_m=envelope.passing_width,
        min_passing_width_m=float(min(o['envelope']['free'] for o in obstacles)),
        edge_clearance_m=TRAFFIC_EDGE_CLEARANCE,effective_half_width_m=envelope.effective_half_width,
        min_edge_clearance_m=float(envelope.effective_half_width-max(o['envelope']['q_max'] for o in obstacles)),
        player_turn_radius_m=envelope.turn_radius,max_curvature=float(envelope._kappa.max()),
        downsized=[o['id'] for o in obstacles if o['vehicle_type']!=o['requested_type']])
    return obstacles,guarantees


class TrafficTimeline:
    """seed로 확정한 교통 궤적. 주행 중에는 플레이어/다른 차량을 판단하지 않는다.

    차종과 주행 파라미터는 uniform_obstacles가 안전 식으로 이미 골랐으므로
    여기서는 그 식의 가정(|u|≤E, 기울기≤S, 체류 구간 흔들림)대로 궤적만 만든다.
    """
    def __init__(self,road,scenario,steps=15000,dt=.02):
        self.dt=dt;self.steps=steps;self.seed=scenario['seed']
        obstacles=scenario['obstacles'];count=len(obstacles)
        guarantee=scenario.get('traffic_guarantees')
        if guarantee and steps*dt>guarantee['horizon_s']+1e-9:
            raise ValueError('교통 안전 조건을 보장한 시간보다 긴 시간표를 요청했습니다.')
        times=np.arange(steps+1,dtype=np.float64)*dt
        initial=np.array([o['initial_s'] for o in obstacles])
        cruise=np.array([o.get('cruise_speed_kmh',OBSTACLE_SPEED_KMH)/3.6 for o in obstacles])
        spacing=road.length/count
        ordered=np.sort(initial)
        initial_gaps=np.diff(np.r_[ordered,ordered[0]+road.length])
        if not np.allclose(initial_gaps,spacing,atol=1e-7,rtol=0.):
            raise ValueError('교통 시간표에는 균등 슬롯 배치가 필요합니다.')
        excursion=TRAFFIC_SLOT_EXCURSION
        base=OBSTACLE_SPEED_KMH/3.6
        travel=initial[None,:]+base*times[:,None]+np.zeros((steps+1,count))
        initial_speed=np.full(count,OBSTACLE_SPEED_KMH)
        for index,o in enumerate(obstacles):
            peak=cruise[index]
            if peak<=base:continue
            # S(z)=3z²-2z³, max S'=1.5. x는 [0,E] 안에 머문다.
            # u(t)=x(t)-x(0)이므로 |u|≤E, v_floor≤v_b+u'≤v_peak.
            rise=1.5*excursion/(peak-base)
            fall=1.5*excursion/(base-TRAFFIC_MIN_SPEED_KMH/3.6)
            period=rise+fall
            phase=o.get('scripted_speed_phase',0.)*period
            clock=(times+phase)%period
            up=clock<rise
            z=np.where(up,clock/rise,(clock-rise)/fall)
            blend=z*z*(3-2*z)
            x=excursion*np.where(up,blend,1-blend)
            travel[:,index]+=x-x[0]
            initial_speed[index]=(base+excursion*6*z[0]*(1-z[0])*(1/rise if up[0] else -1/fall))*3.6
        self.travel=travel
        self.speed=np.empty_like(travel,dtype=np.float32)
        self.speed[1:]=np.diff(travel,axis=0)/dt*3.6;self.speed[0]=initial_speed
        self.poses,self.lateral=self._poses(road,obstacles,travel)
        for values in (self.poses,self.travel,self.speed,self.lateral):values.setflags(write=False)

    @staticmethod
    def lateral_profile(road,o,d):
        """이동 거리 d에 대한 횡위치와 경로 기울기 dq/ds.

        차로 변경: smoothstep, 최대 기울기 1.5·|Δq|/거리.
        흔들림: 체류 구간에서만 W·sin²(πv)·sin(2πd/λ+φ), 최대 기울기 W(2π/λ+π/체류 길이).
        """
        d=np.asarray(d,np.float64)
        lateral=np.full(d.shape,o['initial_lateral'],np.float64);slope=np.zeros(d.shape)
        if not o.get('scripted_lane_changes'):return lateral,slope
        hw=road.half_width
        distance=o['scripted_change_distance'];dwell=o['scripted_dwell_distance'];first=o['scripted_first_change']
        period=distance+dwell
        offset=d-first;leg=np.floor(np.maximum(offset,0.)/period).astype(np.int64)
        within=offset-leg*period
        u=np.clip(within/distance,0.,1.)
        side=(-1. if o['initial_lane']==0 else 1.)*np.where(leg%2==0,1.,-1.)
        origin=np.where(leg==0,o['initial_lateral'],side*hw/2)
        target=-side*hw/2
        lateral=origin+(target-origin)*u*u*(3-2*u)
        slope=(target-origin)*6*u*(1-u)/distance
        amplitude=o.get('weave_amplitude',0.)
        if amplitude:
            before=offset<0.
            length=np.where(before,first,dwell)
            v=np.clip(np.where(before,d/first,(within-distance)/dwell),0.,1.)
            active=before|(within>=distance)
            envelope=np.where(active,np.sin(math.pi*v)**2,0.)
            envelope_slope=np.where(active,math.pi*np.sin(2*math.pi*v)/length,0.)
            frequency=2*math.pi/o['weave_wavelength'];phase=d*frequency+o['weave_phase']
            lateral=lateral+amplitude*envelope*np.sin(phase)
            slope=slope+amplitude*(envelope_slope*np.sin(phase)+envelope*frequency*np.cos(phase))
        return lateral,slope

    @staticmethod
    def _poses(road,obstacles,travel):
        rows,count=travel.shape
        poses=np.empty((rows,count,3),np.float32)
        laterals=np.empty((rows,count),np.float32)
        for index,o in enumerate(obstacles):
            lateral,slope=TrafficTimeline.lateral_profile(road,o,travel[:,index]-o['initial_s'])
            # 식 (1)이 횡위치를 도로 안에 묶으므로 아래 제한은 작동하지 않는다(안전망).
            limit=road.half_width-o['width']/2-TRAFFIC_EDGE_CLEARANCE
            clipped=np.clip(lateral,-limit,limit);slope=np.where(clipped!=lateral,0.,slope)
            s=travel[:,index]%road.length
            indices=np.clip(np.searchsorted(road.starts,s,side='right')-1,0,len(road.points)-1)
            u=((s-road.starts[indices])/road.lengths[indices])[:,None];j=(indices+1)%len(road.points)
            center=(1-u)*road.points[indices]+u*road.points[j]
            normal=(1-u)*road.normals[indices]+u*road.normals[j]
            normal/=np.linalg.norm(normal,axis=1)[:,None]
            positions=center+normal*clipped[:,None]
            angle=np.arctan2(normal[:,1],normal[:,0])
            headings=road.headings(np.column_stack((s-.25,s+.25)))
            curvature=((headings[:,1]-headings[:,0]+math.pi)%(2*math.pi)-math.pi)/.5
            angle-=np.arctan2(slope,np.maximum(.25,1+curvature*clipped))
            poses[:,index,:2]=positions;poses[:,index,2]=angle;laterals[:,index]=clipped
        return poses,laterals

    @staticmethod
    def _motion_bounds(obstacles,poses):
        radii=np.array([math.hypot(o['width'],o['length'])/2 for o in obstacles])
        motion=np.zeros(poses.shape[:2],np.float64)
        delta=poses[1:].astype(np.float64)-poses[:-1]
        turn=np.abs((delta[:,:,2]+math.pi)%(2*math.pi)-math.pi)
        motion[:-1]=np.linalg.norm(delta[:,:,:2],axis=2)+turn*radii
        return motion

    @staticmethod
    def _openings(road,obstacles,travel,poses,lateral):
        # 20ms 동안의 이동/회전 전체를 감싼 보수적인 차체 폭을 사용한다.
        padding=TrafficTimeline._motion_bounds(obstacles,poses)+SCRIPTED_COLLISION_CLEARANCE/2
        result=np.empty(poses.shape[:2],np.float64)
        for i,o in enumerate(obstacles):
            beta=poses[:,i,2]-road.headings(travel[:,i])
            extent=np.abs(np.cos(beta))*(o['width']/2+padding[:,i])+np.abs(np.sin(beta))*(o['length']/2+padding[:,i])
            result[:,i]=road.half_width+np.abs(lateral[:,i])-extent
        return result

    @staticmethod
    def _conflicts(obstacles,poses):
        """스텝 사이의 이동까지 감싼 직사각형으로 분리축 검사를 수행한다."""
        widths=np.array([o['width']/2 for o in obstacles])
        lengths=np.array([o['length']/2 for o in obstacles])
        padding=TrafficTimeline._motion_bounds(obstacles,poses)+SCRIPTED_COLLISION_CLEARANCE/2
        upper=np.triu(np.ones((len(obstacles),len(obstacles)),dtype=bool),1)
        conflicts=set()
        for start in range(0,len(poses),256):
            block=poses[start:start+256].astype(np.float64)
            w=widths+padding[start:start+256];l=lengths+padding[start:start+256]
            radii=np.hypot(w,l);near_limit=(radii[:,:,None]+radii[:,None,:])**2
            delta=block[:,None,:,:2]-block[:,:,None,:2]
            frames,a,b=np.nonzero((np.sum(delta*delta,axis=3)<near_limit)&upper)
            if not len(a):continue
            dx=delta[frames,a,b,0];dy=delta[frames,a,b,1]
            ca=np.cos(block[frames,a,2]);sa=np.sin(block[frames,a,2])
            cb=np.cos(block[frames,b,2]);sb=np.sin(block[frames,b,2])
            c=np.abs(ca*cb+sa*sb);sn=np.abs(sa*cb-ca*sb)
            wa,wb=w[frames,a],w[frames,b];la,lb=l[frames,a],l[frames,b]
            gap=np.maximum.reduce((np.abs(dx*ca+dy*sa)-wa-wb*c-lb*sn,
                np.abs(-dx*sa+dy*ca)-la-wb*sn-lb*c,
                np.abs(dx*cb+dy*sb)-wb-wa*c-la*sn,
                np.abs(-dx*sb+dy*cb)-lb-wa*sn-la*c))
            for i,j in zip(a[gap<.0001],b[gap<.0001]):conflicts.add((int(i),int(j)))
        return conflicts
