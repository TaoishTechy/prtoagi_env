#!/usr/bin/env python3
"""memory_crystal.py v3.0 - persistence/config/telemetry. Truth & Measurement (8/48):
22-col telemetry, 36000-row deque, atomic saves, corrupt backup, autopilot+quantum logs, benchmark baseline."""
from __future__ import annotations
import json, os, time, csv
from collections import deque
from typing import Any, Dict, List
HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "3.0"
DEFAULT_CONFIG = {"WIDTH":1280,"HEIGHT":800,"FPS":60,"GRAVITY":-9.81,"GROUND_Y":0.0,"CAM_FOV":70.0,"CAM_NEAR":0.1,"CAM_FAR":200.0,"SUBSTEPS":4,"SOLVER_ITERATIONS":8,"QUANTUM_DECOHERENCE_RATE":0.02,"QUANTUM_TUNNEL_PROB":0.001,"PLANCK_SCALE":0.001,"WORLD_BOUND":9.0,"SEED":42,"TELEMETRY_CAPACITY":36000,"AUTOPILOT_LOG":"autopilot_log.csv","QUANTUM_LOG":"quantum_log.csv","VERSION":VERSION}
DEFAULT_PALETTE = {"BG_TOP":[8,12,24],"BG_BOT":[18,26,48],"GRID_COLOR":[40,60,100],"HIGHLIGHT":[255,255,200],"QUANTUM_GLOW":[100,200,255],"HUMAN_COLORS":{"torso":[90,140,220],"head":[220,190,150],"upper_arm":[120,170,240],"lower_arm":[140,190,250],"hand":[220,190,150],"upper_leg":[80,120,200],"lower_leg":[100,140,220],"foot":[60,80,140]},"OBJECT_PALETTE":[[255,100,100],[100,255,100],[100,100,255],[255,255,100],[255,100,255],[100,255,255],[255,180,100],[180,255,100]]}
DEFAULT_SKELETON = {"joints":[{"name":"pelvis","parent":None,"offset":[0.0,1.0,0.0],"min":-3.14,"max":3.14},{"name":"spine","parent":"pelvis","offset":[0.0,0.35,0.0],"min":-0.4,"max":0.6},{"name":"chest","parent":"spine","offset":[0.0,0.30,0.0],"min":-0.3,"max":0.4},{"name":"neck","parent":"chest","offset":[0.0,0.22,0.0],"min":-0.6,"max":0.6},{"name":"head","parent":"neck","offset":[0.0,0.18,0.0],"min":-0.5,"max":0.5},{"name":"shoulder_l","parent":"chest","offset":[-0.22,0.10,0.0],"min":-2.5,"max":2.5},{"name":"elbow_l","parent":"shoulder_l","offset":[-0.32,0.0,0.0],"min":-2.5,"max":0.0},{"name":"wrist_l","parent":"elbow_l","offset":[-0.28,0.0,0.0],"min":-1.5,"max":1.5},{"name":"shoulder_r","parent":"chest","offset":[0.22,0.10,0.0],"min":-2.5,"max":2.5},{"name":"elbow_r","parent":"shoulder_r","offset":[0.32,0.0,0.0],"min":0.0,"max":2.5},{"name":"wrist_r","parent":"elbow_r","offset":[0.28,0.0,0.0],"min":-1.5,"max":1.5},{"name":"hip_l","parent":"pelvis","offset":[-0.12,-0.05,0.0],"min":-1.5,"max":1.5},{"name":"knee_l","parent":"hip_l","offset":[0.0,-0.45,0.0],"min":0.0,"max":2.5},{"name":"ankle_l","parent":"knee_l","offset":[0.0,-0.45,0.0],"min":-0.8,"max":0.8},{"name":"hip_r","parent":"pelvis","offset":[0.12,-0.05,0.0],"min":-1.5,"max":1.5},{"name":"knee_r","parent":"hip_r","offset":[0.0,-0.45,0.0],"min":0.0,"max":2.5},{"name":"ankle_r","parent":"knee_r","offset":[0.0,-0.45,0.0],"min":-0.8,"max":0.8}],"limbs":[["torso_upper","pelvis","spine",0.35,0.14,"torso"],["torso_mid","spine","chest",0.30,0.15,"torso"],["neck","chest","neck",0.22,0.06,"head"],["head","neck","head",0.18,0.11,"head"],["upper_arm_l","shoulder_l","elbow_l",0.32,0.055,"upper_arm"],["lower_arm_l","elbow_l","wrist_l",0.28,0.045,"lower_arm"],["upper_arm_r","shoulder_r","elbow_r",0.32,0.055,"upper_arm"],["lower_arm_r","elbow_r","wrist_r",0.28,0.045,"lower_arm"],["upper_leg_l","hip_l","knee_l",0.45,0.075,"upper_leg"],["lower_leg_l","knee_l","ankle_l",0.45,0.06,"lower_leg"],["upper_leg_r","hip_r","knee_r",0.45,0.075,"upper_leg"],["lower_leg_r","knee_r","ankle_r",0.45,0.06,"lower_leg"]]}
DEFAULT_POSES = {"idle":{},"wave":{"shoulder_r":-2.2,"elbow_r":0.4,"wrist_r":0.5},"point":{"shoulder_r":-1.2,"elbow_r":0.1,"shoulder_l":0.3},"crouch":{"hip_l":0.8,"hip_r":0.8,"knee_l":1.2,"knee_r":1.2}}
DEFAULT_CONTROLS = ["[LMB drag] orbit  [Wheel] zoom  [RMB] pick / drop (hold is stable, no spin)","[Space] throw (hold = charge)  [E] spring  [B] Bell pair  [M] measure (100 shots)","[1-6] spawn  [7] random  [F] push human  [J] jump","[C] crouch  [V] wave  [A/D] strafe side-step  [W/S] walk","[U] AUTOPILOT - learns, no stand-up, must learn to get up","[T] teleport human  [N] day/night  [Shift+M] follow cam","[F3] debug  [F9] export CSV  [F12] screenshot","[Ctrl+S] save  [L] load  [G] gravity  [Q] quantum","[H] HUD  [P] pause  [R] reset  [ESC] quit"]
DEFAULTS = {"config.json":DEFAULT_CONFIG,"palette.json":DEFAULT_PALETTE,"skeleton.json":DEFAULT_SKELETON,"poses.json":DEFAULT_POSES,"controls.json":DEFAULT_CONTROLS}
TELEMETRY_FIELDS = ["wall_time","sim_time","cycles","fps","energy","fatigue","pred_err","entropy","kappa","coherence","collisions","constraints","autopilot_on","prone","balance_offset","balance_vel","com_height","action","reward","epsilon","goal","stage"]
DYAD_LOG_FIELDS = ["wall_time","sim_time","episode_id","dyad_id","tick","entity_id","other_id","d","bearing","gaze_on_other","joint_attention","turn_holder","signal_type","signal_ack","joint_progress","fairness","trust_to_other","tom_err","conflict","stop_active","boundary_violation","repair_state"]
AUTOPILOT_LOG_FIELDS = ["wall_time","sim_time","cycles","state","action","action_name","reward","epsilon","goal","stage","prone","balance_offset","recovery_progress","time_in_prone"]
QUANTUM_LOG_FIELDS = ["wall_time","sim_time","cycles","body_id","shape","p1","decoherence","purity","entropy","bloch_x","bloch_y","bloch_z","entangled_with","effective_mass_factor"]
BENCHMARK_BASELINE = {"version":VERSION,"frames":600,"min_fps":50.0,"max_collisions_per_60f":500,"knockdown_success_rate_centred":0.5,"knockdown_success_rate_offbalance":0.2}
def _backup_corrupt(path):
    try:
        ts=time.strftime("%Y%m%d_%H%M%S"); dst=f"{path}.corrupt.{ts}"; os.replace(path,dst); return dst
    except Exception: return None
def load_json(name, default=None):
    path=os.path.join(HERE,name)
    try:
        with open(path) as f: return json.load(f)
    except FileNotFoundError:
        data=default if default is not None else DEFAULTS.get(name,{})
        try: save_json(name,data)
        except Exception: pass
        return data
    except Exception:
        _backup_corrupt(path); data=default if default is not None else DEFAULTS.get(name,{})
        try: save_json(name,data)
        except Exception: pass
        return data
def save_json(name, data):
    path=os.path.join(HERE,name)
    if isinstance(data,dict) and "version" not in data: data=dict(data); data["version"]=VERSION
    tmp=path+".tmp"
    with open(tmp,"w") as f: json.dump(data,f,indent=1)
    os.replace(tmp,path); return path
def load_config():
    cfg=dict(DEFAULT_CONFIG); cfg.update(load_json("config.json",DEFAULT_CONFIG)); return cfg
def load_palette():
    pal=json.loads(json.dumps(DEFAULT_PALETTE)); pal.update(load_json("palette.json",DEFAULT_PALETTE)); return pal
def load_benchmark_baseline():
    try:
        with open(os.path.join(HERE,"benchmark_baseline.json")) as f: return json.load(f)
    except Exception: return dict(BENCHMARK_BASELINE)
def save_benchmark_baseline(data): return save_json("benchmark_baseline.json",dict(BENCHMARK_BASELINE,**data))
def check_benchmark(result):
    base=load_benchmark_baseline(); fails=[]
    if result.get("fps_min",999)<base["min_fps"]: fails.append(f"fps {result.get('fps_min')} < {base['min_fps']}")
    if result.get("collisions_60f",0)>base["max_collisions_per_60f"]: fails.append("collisions over baseline")
    return (len(fails)==0,fails)
class MemoryCrystal:
    def __init__(self,capacity=36000):
        self.telemetry=deque(maxlen=capacity); self.poses=[]; self.input_log=[]; self.quantum_telemetry=deque(maxlen=capacity); self.autopilot_log=[]; self.dyad_log=[]
    def record_telemetry(self,row):
        r=dict(row); r.setdefault("wall_time",time.time()); r.setdefault("sim_time",r.get("cycles",0)/60.0)
        for k in TELEMETRY_FIELDS: r.setdefault(k,0)
        self.telemetry.append(r)
    def record_quantum(self,row):
        r=dict(row); r.setdefault("wall_time",time.time()); r.setdefault("sim_time",r.get("cycles",0)/60.0); self.quantum_telemetry.append(r)
    def record_autopilot(self,row):
        r=dict(row); r.setdefault("wall_time",time.time()); r.setdefault("sim_time",r.get("cycles",0)/60.0); self.autopilot_log.append(r)
    def record_dyad(self,row):
        r=dict(row or {}); r.setdefault("episode_id","ep0"); r.setdefault("entity_id","E1"); r.setdefault("dyad_id","dyad0")
        self.dyad_log.append(r)
        if len(self.dyad_log)>20000: self.dyad_log=self.dyad_log[-20000:]
    def export_dyad(self,path="dyad_log.csv"):
        keys=list(DYAD_LOG_FIELDS)
        for r in self.dyad_log:
            for k in r.keys():
                if k not in keys: keys.append(k)
        with open(path,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
            for r in self.dyad_log: w.writerow({k:r.get(k,"") for k in keys})
        return path
    def record_pose(self,pose): self.poses.append(dict(pose))
    def record_input(self,cycles,key): self.input_log.append({"cycles":cycles,"key":key})
    def export_telemetry_csv(self,path="telemetry.csv"):
        with open(path,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=TELEMETRY_FIELDS); w.writeheader()
            for r in self.telemetry: w.writerow({k:r.get(k,0) for k in TELEMETRY_FIELDS})
        return path
    export_telemetry=export_telemetry_csv
    def export_autopilot_log(self,path="autopilot_log.csv"):
        with open(path,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=AUTOPILOT_LOG_FIELDS); w.writeheader()
            for r in self.autopilot_log: w.writerow({k:r.get(k,0) for k in AUTOPILOT_LOG_FIELDS})
        return path
    def export_quantum_csv(self,path="quantum_log.csv"):
        with open(path,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=QUANTUM_LOG_FIELDS); w.writeheader()
            for r in self.quantum_telemetry: w.writerow({k:r.get(k,0) for k in QUANTUM_LOG_FIELDS})
        return path
    def flush(self):
        for fn in (lambda: self.export_telemetry_csv(os.path.join(HERE,"telemetry.csv")),lambda: self.export_autopilot_log(os.path.join(HERE,"autopilot_log.csv")),lambda: self.export_quantum_csv(os.path.join(HERE,"quantum_log.csv")),lambda: self.save()):
            try: fn()
            except Exception: pass
    def save(self,path="memory_crystal.json"):
        return save_json(path,{"telemetry":list(self.telemetry)[-500:],"poses":self.poses[-200:],"input_log":self.input_log[-500:],"quantum_telemetry":list(self.quantum_telemetry)[-500:],"autopilot_log":self.autopilot_log[-500:]})
    def load(self,path="memory_crystal.json"):
        try:
            with open(os.path.join(HERE,path)) as f: data=json.load(f)
        except Exception: return False
        self.telemetry=deque(data.get("telemetry",[]),maxlen=36000); self.poses=data.get("poses",[]); self.input_log=data.get("input_log",[]); self.quantum_telemetry=deque(data.get("quantum_telemetry",[]),maxlen=36000); self.autopilot_log=data.get("autopilot_log",[]); return True
    def replay_inputs(self,env_like):
        n=0
        for e in self.input_log:
            if e.get("key") in (49,50,51,52,53,54):
                n+=1
                try:
                    if hasattr(env_like,"spawn_body"): env_like.spawn_body(["cube","sphere","capsule","pyramid"][e["key"]-49],[0.0,2.0,0.0])
                except Exception: pass
        return n
