"""로컬 디버깅 실행기. 서버 연결 없이 시뮬레이터와 제어 프로그램을 실행한다."""
import argparse
from datetime import datetime
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from local_controller import LocalController,background_priority,simulator_priority


PREVIEW_BODIES=5
PREVIEW_OBSTACLES=30
PREVIEW_SIGNALS=8
PREVIEW_PARTICLES=30
PREVIEW_PARTICLE_POINTS=30
PREVIEW_PARTICLE_VALUES=4+PREVIEW_PARTICLE_POINTS*2
PREVIEW_PARTICLE_START=(PREVIEW_BODIES+PREVIEW_OBSTACLES)*4+PREVIEW_SIGNALS
PREVIEW_VALUES=PREVIEW_PARTICLE_START+1+PREVIEW_PARTICLES*PREVIEW_PARTICLE_VALUES+2


def _simulator_module():
    sys.path.insert(0,str(HERE/'simulator' if (HERE/'simulator').is_dir() else HERE))
    from assignment3_sim import FinalDrivingEnv
    return FinalDrivingEnv


def _apply_preview_snapshot(env,poses):
    """표시용 복제 환경은 물리를 돌리지 않고 받은 자세만 그린다."""
    for index,body in enumerate([env.car.hull,*env.car.wheels]):
        x,y,angle,phase=poses[index*4:index*4+4]
        body.transform=((float(x),float(y)),float(angle))
        if index:body.phase=float(phase)
    start=PREVIEW_BODIES*4
    for index,obstacle in enumerate(env.scenario['obstacles']):
        x,y,angle,_=poses[start+index*4:start+index*4+4]
        obstacle.update(x=float(x),y=float(y),angle=float(angle))
    start=(PREVIEW_BODIES+PREVIEW_OBSTACLES)*4
    for index,signal in enumerate(env.scenario['signals']):
        green=poses[start+index];signal['green_step']=None if green<0 else int(green)
    from types import SimpleNamespace
    particles=[]
    for index in range(int(poses[PREVIEW_PARTICLE_START])):
        offset=PREVIEW_PARTICLE_START+1+index*PREVIEW_PARTICLE_VALUES
        count=int(poses[offset])
        particles.append(SimpleNamespace(color=tuple(int(c) for c in poses[offset+1:offset+4]),
            poly=poses[offset+4:offset+4+count*2].reshape(count,2)))
    env.car.particles=particles
    env._base.t=float(poses[-2]);env._base.scene_step=int(poses[-1])


def _preview_loop(pixels,state,poses,guard,available,closed,user_stop,scene):
    """보조 화면의 렌더링·확대·GUI를 모두 별도 프로세스에서 실행한다."""
    background_priority(level=15)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    data=np.frombuffer(pixels,dtype=np.uint8).reshape(180,320,3)
    positions=np.frombuffer(poses,dtype=np.float64)
    title='Assignment 3 local debug (Esc: stop)'
    env=None
    try:
        options={'render_camera':False,'precompute_traffic':False}
        if 'max_steps' in scene:options['max_steps']=scene['max_steps']
        env=_simulator_module()(**options);env.reset(seed=scene['seed'])
        overhead=None;top_step=-2
        while not closed.is_set():
            if not available.wait(.1):continue
            if closed.is_set():break
            available.clear()
            with guard:
                rgb=data.copy();snapshot=positions.copy()
                elapsed,progress,lane,collisions,violations,speed,steering,target_steer,target_speed=state[:]
            if overhead is None or snapshot[-1]-top_step>=2:
                _apply_preview_snapshot(env,snapshot)
                overhead=env.render();top_step=snapshot[-1]
            panel=np.zeros_like(overhead);panel[:338]=cv2.resize(rgb,(600,338))
            text=f'{elapsed:.1f}s | progress {progress:.1f}% | lane {lane:.1f}% | hits {collisions:.0f} | red {violations:.0f}'
            cv2.putText(panel,text,(8,365),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
            text=(f"speed {speed:5.1f} km/h (target {target_speed:.0f}) | "
                  f"steer {steering:+5.1f} (target {target_steer:+.0f}) | {scene['weather']} seed {scene['seed']}")
            cv2.putText(panel,text,(8,388),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
            cv2.imshow(title,cv2.cvtColor(np.hstack((overhead,panel)),cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1)==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                user_stop.set();return
    finally:
        if env is not None:env.close()
        cv2.destroyAllWindows()


class LocalPreview:
    """물리 프로세스는 작은 최신 상태와 카메라만 복사하며 렌더링을 기다리지 않는다."""
    def __init__(self,scene):
        import numpy as np
        context=multiprocessing.get_context('spawn')
        self.pixels=context.RawArray('B',180*320*3)
        self.state=context.RawArray('d',9)
        self.poses=context.RawArray('d',PREVIEW_VALUES)
        self._pixels=np.frombuffer(self.pixels,dtype=np.uint8).reshape(180,320,3)
        self._poses=np.frombuffer(self.poses,dtype=np.float64)
        self.guard=context.Lock();self.available=context.Event()
        self.closed=context.Event();self.user_stop=context.Event()
        self.warned=False;self.dropped_frames=0
        self.process=context.Process(target=_preview_loop,args=(self.pixels,self.state,self.poses,self.guard,
                                      self.available,self.closed,self.user_stop,scene),daemon=True)
        self.process.start()

    def publish(self,env,rgb,info,vehicle,command):
        if not self.process.is_alive():
            if not self.warned and not self.user_stop.is_set():
                print('화면 표시가 종료되었습니다. 시뮬레이터는 화면 없이 계속 실행합니다.',file=sys.stderr,flush=True)
                self.warned=True
            return
        if not self.guard.acquire(False):
            self.dropped_frames+=1;return
        try:
            if self.available.is_set():self.dropped_frames+=1
            self._pixels[:]=rgb
            for index,body in enumerate([env.car.hull,*env.car.wheels]):
                self._poses[index*4:index*4+4]=(*body.position,body.angle,getattr(body,'phase',0.))
            start=PREVIEW_BODIES*4
            for index,obstacle in enumerate(env.scenario['obstacles']):
                self._poses[start+index*4:start+index*4+4]=(obstacle['x'],obstacle['y'],obstacle['angle'],0.)
            start=(PREVIEW_BODIES+PREVIEW_OBSTACLES)*4
            for index,signal in enumerate(env.scenario['signals']):
                self._poses[start+index]=-1 if signal['green_step'] is None else signal['green_step']
            particles=env.car.particles[-PREVIEW_PARTICLES:]
            self._poses[PREVIEW_PARTICLE_START]=len(particles)
            for index,particle in enumerate(particles):
                offset=PREVIEW_PARTICLE_START+1+index*PREVIEW_PARTICLE_VALUES
                points=particle.poly[-PREVIEW_PARTICLE_POINTS:];count=len(points)
                self._poses[offset:offset+4]=(count,*particle.color)
                self._poses[offset+4:offset+4+count*2]=[v for point in points for v in point]
            self._poses[-2:]=(env._base.t,env.step_count)
            self.state[:]=(info['elapsed'],info['progress'],info['lane_reward'],info['collision_count'],info['traffic_violations'],
                           vehicle['speed_kmh'],vehicle['steering_deg'],*command)
        finally:self.guard.release()
        self.available.set()

    def close(self):
        self.closed.set();self.available.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate();self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill();self.process.join(timeout=2)
        self.process.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless',action='store_true',help='화면 없이 실행')
    parser.add_argument('--max-steps',type=int,default=None,help='로컬 디버깅 실행 길이')
    parser.add_argument('--seed',type=int,default=None,help='맵 seed. 생략하면 현재 시각으로 새 맵을 만듭니다.')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    command=args.command
    if command and command[0]=='--':command=command[1:]
    if not command:parser.error('제어 프로그램 실행 명령이 필요합니다.')
    if args.max_steps is not None and args.max_steps<1:parser.error('--max-steps는 양수여야 합니다.')
    if args.seed is not None and args.seed<0:parser.error('--seed는 0 이상의 정수여야 합니다.')
    # 원본과 배포본에서 동일한 실행 파일을 사용한다.
    sys.path.insert(0,str(HERE/'simulator' if (HERE/'simulator').is_dir() else HERE))
    # 자율주행 프로그램은 사용자 환경 그대로 실행한다. 아래 스레드 설정은 시뮬레이터 프로세스에만 쓴다.
    participant_environment=dict(os.environ)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(name,'1')
    from assignment3_sim import FinalDrivingEnv,MAX_STEPS,DT
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    os.environ.setdefault('SDL_AUDIODRIVER','dummy')
    output=Path.cwd()/'output'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    env=None;controller=None;preview=None;info={};error=None;scene={}
    try:
        print('시드별 교통 시퀀스를 준비합니다.',flush=True)
        env=FinalDrivingEnv(max_steps=args.max_steps or MAX_STEPS)
        rgb,info=env.reset(seed=args.seed)
        scene={'seed':env.scenario['seed'],'weather':env.scenario['weather'],'road_width':round(2*env.half_width,2),'max_steps':args.max_steps or MAX_STEPS}
        print(f"맵 seed {scene['seed']} / 날씨 {scene['weather']} / 도로 폭 {scene['road_width']}m "
              f"(같은 맵 다시 실행: python launch.py --seed {scene['seed']})",flush=True)
        controller=LocalController(command,output/'participant.log',participant_environment)
        simulator_priority()  # 자율주행 프로그램을 낮추는 대신 시뮬레이터를 가능한 범위에서 높인다.
        print('설치와 첫 제어값을 기다립니다.',flush=True)
        controller.start(rgb,env.vehicle_state(),debug_metrics=info)
        if not args.headless:
            try:preview=LocalPreview(scene)
            except (OSError,RuntimeError) as exc:
                print(f'화면 표시 준비 실패, 화면 없이 계속 실행합니다: {exc}',file=sys.stderr,flush=True)
        # 실제 시간 50Hz(20ms)마다 한 스텝. 늦어지면 밀린 스텝을 몰아서 처리하지 않고 다시 맞춘다.
        deadline=time.monotonic()
        for frame in range(args.max_steps or MAX_STEPS):
            deadline+=DT
            remaining=deadline-time.monotonic()
            if remaining>0:time.sleep(remaining)
            elif remaining < -DT:deadline=time.monotonic()
            command=controller.action()
            rgb,_,terminated,truncated,info=env.step(command)
            vehicle=env.vehicle_state()
            controller.publish(rgb,frame+1,vehicle,info)
            if preview is not None:
                preview.publish(env,rgb,info,vehicle,command)
                if preview.user_stop.is_set():
                    info['termination_reason']='user_stop';break
            if terminated or truncated:break
    except Exception as exc:
        error=str(exc);raise
    finally:
        try:
            try:
                if preview is not None:preview.close()
            finally:
                if controller is not None:controller.close()
        finally:
            if env is not None:env.close()
            result={'local_debug':True,**scene,'metrics':info}
            if error is not None:result['error']=error
            (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print('로컬 결과:',output/'result.json')


if __name__=='__main__':main()
