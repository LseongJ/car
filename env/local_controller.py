"""로컬 디버깅용 제어 프로그램 연결. 실행 명령과 영상 입출력만 처리한다."""
import base64
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


def background_priority(pid=None,level=10):
    """권한 상승 없이 시뮬레이터가 먼저 CPU를 쓰도록 보조 화면(미리보기) 작업을 낮춘다."""
    pid=os.getpid() if pid is None else pid
    try:
        if hasattr(os,'setpriority'):
            os.setpriority(os.PRIO_PROCESS,pid,max(level,os.getpriority(os.PRIO_PROCESS,pid)))
        elif os.name=='nt' and pid==os.getpid():
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x40)
    except OSError:pass
    try:
        if hasattr(os,'sched_getaffinity'):
            allowed=os.sched_getaffinity(pid)
            # 논리 CPU가 여럿이면 최소 한 개는 시뮬레이터를 위해 비워 둔다.
            if len(allowed)>1:os.sched_setaffinity(pid,allowed-{min(allowed)})
    except OSError:pass


def simulator_priority():
    """시뮬레이터(현재 프로세스)의 우선순위를 OS가 권한 없이 허용하는 범위에서 높인다.

    자율주행 프로그램에는 우선순위·스레드 수·CPU·GPU 제한을 두지 않는다.
    Linux/macOS에서 일반 사용자는 우선순위를 높일 수 없으므로 실패하면 그대로 둔다.
    """
    try:
        if os.name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x8000)  # ABOVE_NORMAL
        elif hasattr(os,'setpriority'):
            os.setpriority(os.PRIO_PROCESS,0,os.getpriority(os.PRIO_PROCESS,0)-5)
    except (OSError,AttributeError):pass


class LocalController:
    def __init__(self,command,log_path,environment=None):
        self.log_path=Path(log_path)
        self.log=self.log_path.open('wb')
        self.condition=threading.Condition()
        self.pending=None;self.closed=False;self.error=None
        self.last=[0.,0.];self.responses=0;self.dropped_frames=0
        self._log_check_at=0.;self._log_size=0
        options={'start_new_session':True} if os.name!='nt' else {'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP}
        # 자율주행 프로그램은 사용자 환경 그대로(우선순위·스레드 수·CPU·GPU 제한 없이) 실행한다.
        environment=dict(os.environ if environment is None else environment)
        try:
            self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,bufsize=0,env=environment,**options)
        except BaseException:
            self.log.close();raise
        self.writer=threading.Thread(target=self._write,daemon=True)
        self.reader=threading.Thread(target=self._read,daemon=True)
        self.writer.start();self.reader.start()

    def publish(self,rgb,step,vehicle,debug_metrics=None):
        # 영상과 같은 시점의 차량 측정값(속도 km/h, 앞바퀴 조향각 도)을 함께 보낸다.
        # 수신이 느려도 물리를 멈추지 않으며, 최신 영상만 송신 스레드에서 변환한다.
        packet={'rgb':rgb.tobytes(),'step':step,'time':step/50,
                'speed_kmh':round(float(vehicle['speed_kmh']),3),'steering_deg':round(float(vehicle['steering_deg']),3)}
        # 로컬 디버깅 전용 지표. 채점 서버의 RealtimeController에는 전달하지 않는다.
        if debug_metrics is not None:
            for name in ('progress','lane_reward','collision_count','traffic_violations'):
                packet[name]=debug_metrics[name]
        with self.condition:
            if self.pending is not None:self.dropped_frames+=1
            self.pending=packet;self.condition.notify_all()

    def _write(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.pending is not None or self.closed)
                    if self.closed:return
                    packet=self.pending;self.pending=None
                rgb=packet.pop('rgb')
                # 큰 base64 문자열을 JSON 인코더가 다시 순회하지 않게 한다.
                metadata=json.dumps(packet,separators=(',',':')).encode()
                data=memoryview(metadata[:-1]+b',"rgb":"'+base64.b64encode(rgb)+b'"}\n')
                while data:
                    written=self.process.stdin.write(data)
                    if not written:raise BrokenPipeError('영상 수신이 종료되었습니다.')
                    data=data[written:]
        except Exception as error:
            if not self.closed:self.error=str(error)

    def _read(self):
        try:
            while not self.closed:
                line=self.process.stdout.readline(4097)
                if not line:raise RuntimeError('제어 프로그램이 종료되었습니다.')
                if len(line)>4096:raise ValueError('stdout에는 제어값 JSON 한 줄만 출력하세요.')
                values=json.loads(line)
                if (not isinstance(values,list) or len(values)!=2 or any(type(value) not in (int,float) or not math.isfinite(value) for value in values)
                        or not -30<=values[0]<=30 or not 0<=values[1]<=100):
                    raise ValueError('출력은 [목표 조향각 -30~30도, 목표 속도 0~100km/h] JSON 배열이어야 합니다.')
                with self.condition:
                    self.last=[float(value) for value in values];self.responses+=1;self.condition.notify_all()
        except Exception as error:
            if not self.closed:self.error=str(error)

    def action(self):
        if self.error:
            with self.log_path.open('rb') as stream:
                stream.seek(max(0,self.log_path.stat().st_size-2000))
                detail=stream.read().decode('utf-8','replace')
            raise RuntimeError(self.error+('\n'+detail if detail else ''))
        now=time.monotonic()
        if now>=self._log_check_at:
            self._log_size=self.log_path.stat().st_size;self._log_check_at=now+1.
        if self._log_size>16*1024*1024:
            raise RuntimeError('설치 및 디버깅 로그가 16MiB를 초과했습니다.')
        with self.condition:return self.last.copy()

    def start(self,rgb,vehicle,timeout=1800,debug_metrics=None):
        started=time.monotonic()
        while not self.responses:
            self.action();self.publish(rgb,0,vehicle,debug_metrics)
            if time.monotonic()-started>timeout:
                raise RuntimeError('설치 및 첫 제어값 대기 시간이 30분을 초과했습니다.')
            with self.condition:self.condition.wait(timeout=.05)
        self.action()

    def close(self):
        with self.condition:self.closed=True;self.condition.notify_all()
        try:
            if os.name=='nt':
                subprocess.run(['taskkill','/PID',str(self.process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            else:
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            self.process.wait(timeout=5)
        finally:
            self.writer.join(timeout=2);self.reader.join(timeout=2)
            self.process.stdin.close();self.process.stdout.close();self.log.close()
