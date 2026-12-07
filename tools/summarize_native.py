"""Summarize completed native runs; capped/failed elapsed is never a lap time."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/local_improvement_01'
rows=[]
for path in sorted(OUT.glob('20*/result.json')):
    result=json.loads(path.read_text(encoding='utf-8'))
    manifest=json.loads((path.parent/'manifest.json').read_text(encoding='utf-8'))
    m=result['metrics']
    protocol=json.loads((path.parent/'protocol.json').read_text(encoding='utf-8'))
    raw=Path(result['native_result_path']).parent/'participant.log'
    probes=[]
    for line in raw.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('{'):
            parsed=json.loads(line)
            if parsed.get('probe'):probes.append(parsed)
    rows.append({'valid_measurement':not bool(result.get('error')),'error':result.get('error'),'run':path.parent.name,'variant':result['comparison_variant'],'seed':result['seed'],'weather':result['weather'],'instrumentation':'pilot_before_object_diagnostics' if path.parent.name=='20261205_192530_baseline_101' else 'full_object_diagnostics','finished':m['lap_finished'],'lap_time':m['lap_time'],'elapsed':m['elapsed'],'progress':m['progress'],'lane_score':m['lane_reward'],'collisions':m['collision_count'],'red_violations':m['traffic_violations'],'termination':m['termination_reason'],'capped_200':result['capped_200'],'responses':protocol['responses'],'sender_drops':protocol['sender_dropped_frames'],'observed_skips_to_last_probe':probes[-1]['skipped'] if probes else None,'source_hash':manifest['hashes']['controller.py'],'result_file':str(path)})
summary={'runs':rows,'notes':['Same repository model and environment; no old Codex artifacts used.','Pilot baseline101 excluded from matched aggregate; plain baseline527 separately preserved.','lane_score is accumulated road-scored distance divided by entire lap.','One seed per weather does not establish general performance.','Only completed runs have a lap time; capped/terminated runs are not averaged as laps.']}
(OUT/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
for r in rows:
    print(r['variant'],r['seed'],r['lap_time'],r['progress'],r['lane_score'],r['collisions'],r['red_violations'],r['termination'],r['instrumentation'])
