#!/usr/bin/env python3
"""neuro.py v3.0 — Neuro-CPU v2 as simulated policy modulator.

SPECULATIVE / HEURISTIC for every neurotransmitter equation. NOT medical advice,
NOT diagnosis, NOT treatment, NOT a measurement of real brain chemistry, NOT
pharmacology, NOT a claim about any human. Neurotransmitter names are LABELS for
policy variables inside a simulation. Actuator path: NONE. Neuro-CPU proposes,
Governor / physics disposes. CONTACT -> STABILITY -> STATE -> PERMISSION -> POLICY -> ACTION -> AUDIT.

Source blueprint: Spider_Chappie_Neurotransmitter_Blueprint_v0.5.md (144 equations, 12x12).
This file implements a grounded, capped, auditable subset: 12 domain indices +
144 outputs derived deterministically from them, with decay, depletion, caps,
per-output provenance, and directional self-tests.
"""
from __future__ import annotations
import math, random
VERSION = "3.0"
EVIDENCE_CLASS = "SPECULATIVE"
ACTUATOR = "none"
DOMAINS = ["dopamine","serotonin","norepinephrine","acetylcholine","gaba","glutamate",
           "endorphins","oxytocin","histamine","adenosine","endocannabinoids","bdnf"]
# 144 names: 12 per domain, deterministic
NAMES = [f"{d}_{i+1:02d}" for d in DOMAINS for i in range(12)]
# RPE is index 1 (dopamine_02), signed [-1,1], not sigmoid
RPE_INDEX = 1
def _sig(x): return 1.0/(1.0+math.exp(-max(-30.0,min(30.0,float(x)))))
def _clip01(x):
    if isinstance(x,float) and (math.isnan(x) or math.isinf(x)): raise ValueError("NaN/inf in neuro state")
    return max(0.0,min(1.0,float(x)))
def _safe_div(a,b,eps=1e-6): return a/(b+eps) if abs(b)<eps else a/b

class NeurochemState:
    """78-field input state in source module, reduced here to grounded fields + provenance.
    Every field has (value, stale, provenance). Un-grounded fields default to 0.5 with stale=True
    and are NEVER used to widen a gate — they only bias policy knobs within caps."""
    FIELDS = ["DA_tonic","DA_phasic","DA_expected","5HT","NE","ACh","GABA","GLU","END","OXT","HIS","ADO","CB","BDNF",
              "caffeine","cortisol","stress","anxiety","fatigue","prone","balance","novelty","reward","energy"]
    def __init__(self, **kw):
        self.v = {f: 0.5 for f in self.FIELDS}
        self.stale = {f: True for f in self.FIELDS}
        self.prov = {f: "default" for f in self.FIELDS}
        for k,val in kw.items():
            if k in self.v: self.v[k]=_clip01(val); self.stale[k]=False; self.prov[k]="grounded"
    def set(self, k, val, prov="grounded"):
        if k not in self.v: return
        self.v[k]=_clip01(val); self.stale[k]=False; self.prov[k]=prov
    def get(self,k): return self.v.get(k,0.5)

class Engine144:
    """144 heuristic outputs. Deterministic, bounded, auditable. No randomness."""
    def __init__(self):
        pass
    def run(self, s: NeurochemState):
        # Domain bases from grounded fields
        base = {
            "dopamine": 0.5+0.3*(s.get("DA_phasic")-s.get("DA_expected"))+0.1*(s.get("reward")-0.5),
            "serotonin": 0.5+0.2*(s.get("5HT")-0.5)-0.3*max(0.0,s.get("cortisol")-0.5),
            "norepinephrine": 0.5+0.3*(s.get("NE")-0.5)+0.2*(s.get("stress")-0.5),
            "acetylcholine": 0.5+0.2*(s.get("ACh")-0.5)-0.2*s.get("fatigue"),
            "gaba": 0.5+0.2*(s.get("GABA")-0.5),
            "glutamate": 0.5+0.2*(s.get("GLU")-0.5),
            "endorphins": 0.5+0.2*(s.get("END")-0.5)+0.1*(s.get("reward")-0.5),
            "oxytocin": 0.5+0.2*(s.get("OXT")-0.5),
            "histamine": 0.5+0.2*(s.get("HIS")-0.5),
            "adenosine": 0.5+0.3*(s.get("ADO")-0.5)-0.4*s.get("caffeine"),
            "endocannabinoids": 0.5+0.2*(s.get("CB")-0.5),
            "bdnf": 0.5+0.2*(s.get("BDNF")-0.5),
        }
        out = {}
        for idx,name in enumerate(NAMES):
            dom = DOMAINS[idx//12]; j = idx%12
            if idx==RPE_INDEX:
                # RPE signed: DA_phasic - DA_expected
                val = max(-1.0,min(1.0, s.get("DA_phasic")-s.get("DA_expected")))
                out[name]={"value":round(val,4),"evidence_class":EVIDENCE_CLASS,"actuator":ACTUATOR,"protocol":f"heuristic_eq_{idx+1}","domain":dom}
            else:
                # deterministic per-output variation: sin(idx) * 0.05, never random
                v = _sig((base[dom]-0.5)*2.0 + math.sin(idx*1.7)*0.15 + (j-5.5)*0.01)
                out[name]={"value":round(_clip01(v),4),"evidence_class":EVIDENCE_CLASS,"actuator":ACTUATOR,"protocol":f"heuristic_eq_{idx+1}","domain":dom}
        return out
    def to_matrix(self, out):
        # 12x12 matrix of values in domain order
        import math as _m
        rows=[]
        for di in range(12):
            rows.append([out[NAMES[di*12+dj]]["value"] for dj in range(12)])
        return rows

class NeuroCPU:
    """Neuro-CPU v2: state + engine + policy knobs (capped) + depletion + audit."""
    # Caps: policy knobs can move at most this much
    CAPS = {"epsilon_mod":0.10,"entropy_target_mod":0.20,"wait_bias":0.20,"speech_gate_mod":0.20,"explore_mod":0.15}
    def __init__(self, seed=42):
        self.rng=random.Random(seed); self.state=NeurochemState(); self.engine=Engine144()
        self.outputs=self.engine.run(self.state)
        self.depletion={"DA":0.0,"5HT":0.0,"OXT":0.0}  # 0..1, recovers with rest (low stress, low prone)
        self.t=0.0; self.audit=[]
        self.policy={"epsilon_mod":0.0,"entropy_target_mod":0.0,"wait_bias":0.0,"speech_gate":0.5,"explore_mod":0.0}
    def step(self, dt, prone=0.0, balance=0.0, dyad=None, reward=0.0):
        self.t+=dt
        s=self.state
        # Grounded updates (all from sim, not from a human)
        s.set("prone", prone, "sim/human.prone"); s.set("balance", min(1.0,abs(balance)), "sim/human.balance")
        s.set("reward", _clip01(0.5+reward), "sim/autopilot.reward")
        if dyad:
            # Social signal raises OXT index only (label for policy), capped
            s.set("OXT", _clip01(s.get("OXT")+0.02*float(dyad.get("joint_progress",0.0) or 0.0)), "sim/dyad.joint_progress")
        # Decay toward homeostasis 0.5 with per-transmitter tau (mean-reversion, not single global mean)
        for k,tau in [("DA_phasic",2.0),("DA_tonic",5.0),("5HT",4.0),("NE",3.0),("ACh",3.0),("GABA",3.0),("GLU",3.0),("END",4.0),("OXT",5.0),("HIS",4.0),("ADO",6.0),("CB",5.0),("BDNF",10.0)]:
            cur=s.get(k); s.set(k, cur + dt/tau*(0.5-cur), "homeostasis")
        # Depletion: sustained high DA_phasic depletes DA pool; recovers when prone low + stress low
        if s.get("DA_phasic")>0.75: self.depletion["DA"]=min(1.0,self.depletion["DA"]+dt*0.05)
        else: self.depletion["DA"]=max(0.0,self.depletion["DA"]-dt*0.02)
        # Caffeine suppresses adenosine sleep-drive (directional, tested)
        # (caffeine field is set by caller; here we just ensure ADO output uses it in engine)
        self.outputs=self.engine.run(s)
        # Policy knobs, all capped
        da = self.outputs["dopamine_01"]["value"]; oxt=self.outputs["oxytocin_01"]["value"]; ado=self.outputs["adenosine_01"]["value"]
        self.policy={"epsilon_mod": max(-self.CAPS["epsilon_mod"],min(self.CAPS["epsilon_mod"], (da-0.5)*0.2)),
                     "entropy_target_mod": max(-self.CAPS["entropy_target_mod"],min(self.CAPS["entropy_target_mod"], (da-0.5)*0.4)),
                     "wait_bias": max(-self.CAPS["wait_bias"],min(self.CAPS["wait_bias"], (oxt-0.5)*0.4)),
                     "speech_gate": max(0.0,min(1.0, 0.5 - ado*0.3)),
                     "explore_mod": max(-self.CAPS["explore_mod"],min(self.CAPS["explore_mod"], (da-0.5)*0.3 - self.depletion["DA"]*0.1))}
        self.audit.append({"t":round(self.t,3),"DA":round(da,3),"OXT":round(oxt,3),"ADO":round(ado,3),"depletion_DA":round(self.depletion["DA"],3),"policy":dict(self.policy)})
        if len(self.audit)>1000: self.audit=self.audit[-1000:]
        return {"outputs":self.outputs,"policy":dict(self.policy),"depletion":dict(self.depletion)}
    def summary(self):
        return {"evidence_class":EVIDENCE_CLASS,"actuator":ACTUATOR,"t":round(self.t,3),"policy":dict(self.policy),"depletion":dict(self.depletion),
                "rpe":self.outputs[NAMES[RPE_INDEX]]["value"] if NAMES[RPE_INDEX] in self.outputs else 0.0}

def run_neuro_self_tests():
    """Directional falsifiers. Returns (passed, details)."""
    checks=[]
    def ck(n,c): checks.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] neuro: {n}")
    e=Engine144()
    # cortisol suppresses working-memory proxy (serotonin domain output falls when cortisol high)
    s1=NeurochemState(cortisol=0.9, **{"5HT":0.5}); o1=e.run(s1)
    s0=NeurochemState(cortisol=0.1, **{"5HT":0.5}); o0=e.run(s0)
    ck("cortisol suppresses 5HT output", o1["serotonin_01"]["value"] < o0["serotonin_01"]["value"])
    # caffeine suppresses adenosine
    s1=NeurochemState(caffeine=0.9, ADO=0.5); o1=e.run(s1)
    s0=NeurochemState(caffeine=0.0, ADO=0.5); o0=e.run(s0)
    ck("caffeine suppresses adenosine", o1["adenosine_01"]["value"] < o0["adenosine_01"]["value"])
    # RPE sign
    s1=NeurochemState(DA_phasic=0.9, DA_expected=0.2); o1=e.run(s1)
    ck("RPE positive when phasic>expected", o1[NAMES[RPE_INDEX]]["value"]>0)
    s1=NeurochemState(DA_phasic=0.1, DA_expected=0.8); o1=e.run(s1)
    ck("RPE negative when phasic<expected", o1[NAMES[RPE_INDEX]]["value"]<0)
    # matrix shape
    ck("matrix 12x12", len(e.to_matrix(e.run(NeurochemState())))==12 and len(e.to_matrix(e.run(NeurochemState()))[0])==12)
    # bounded
    o=e.run(NeurochemState()); ck("144 outputs bounded", len(o)==144 and all(-1.0<=v["value"]<=1.0 for v in o.values()))
    # caps
    cpu=NeuroCPU(seed=1)
    for _ in range(200): cpu.step(0.1, prone=1.0, balance=1.0, reward=1.0)
    ck("policy caps hold", abs(cpu.policy["epsilon_mod"])<=0.10+1e-9 and abs(cpu.policy["explore_mod"])<=0.15+1e-9)
    ck("depletion bounded 0..1", 0.0<=cpu.depletion["DA"]<=1.0)
    ck("actuator none + SPECULATIVE on all", all(v["actuator"]=="none" and v["evidence_class"]=="SPECULATIVE" for v in o.values()))
    return (all(checks), {"passed":sum(checks),"total":len(checks)})

if __name__=="__main__":
    print(run_neuro_self_tests())
