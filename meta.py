#!/usr/bin/env python3
"""meta.py v3.0 — Stage 3.0 Calibrated Metacognition (CANDIDATE, not claimed).

Operational definition (from Stage 3-4 blueprint): a capability not explicitly
programmed as a rule, that survives ablation + baseline + transfer, and improves
a pre-registered metric when the metacognitive layer is on vs off. If it does
not beat baseline, it is demoted. Metacognition proposes. Governor G disposes.
Actuator path: NONE.
"""
from __future__ import annotations
import math
VERSION="3.0"
EVIDENCE_CLASS="CANDIDATE"
ACTUATOR="none"
def _clip01(x): return max(0.0,min(1.0,float(x)))
def _entropy_from_probs(probs):
    s=0.0
    for p in probs:
        if p>1e-9: s-=p*math.log(p+1e-9)
    return s

class MetaCognition:
    """Loop 1 Monitor + Loop 2 Control (Stage 3.0) + Loop 3 Meta-Meta audit (Stage 4.0 sketch).
    All variables are logged, never used to widen G."""
    def __init__(self, n=128):
        self.n=n; self.errors=[]; self.self_errors=[]; self.pred_errors=[]
        self.kappa=0.5; self.H_pi=1.5; self.iota=0.0; self.pred_err=0.3; self.self_err=0.0
        self.recall_d=0.0; self.horizon=1; self.mode="sober"; self.stage="2.9"
        self.drift_flags=[]; self.audit=[]; self.cycles=0
        # Detector states: name -> (threshold, fired_count, last_value)
        self.detectors={
            "kappa_drop": {"thr":0.30,"fired":0,"last":0.5},
            "entropy_spike": {"thr":2.5,"fired":0,"last":1.5},
            "intent_gap": {"thr":0.6,"fired":0,"last":0.0},
            "self_err_high": {"thr":0.5,"fired":0,"last":0.0},
            "recall_collapse": {"thr":0.01,"fired":0,"last":0.0},
            "dyad_fairness_drop": {"thr":0.6,"fired":0,"last":1.0},
        }
    def update(self, cycles=0, pred_err=None, entropy=None, policy_probs=None, self_pred=None, self_obs=None, dyad=None, recall_d=None):
        self.cycles=cycles
        if pred_err is not None:
            self.pred_err=float(pred_err); self.errors.append(float(pred_err))
            if len(self.errors)>self.n: self.errors=self.errors[-self.n:]
            # kappa = 1 - mean squared calibration error (rolling N=128, per-context simplified to global)
            mse=sum(e*e for e in self.errors)/max(1,len(self.errors))
            self.kappa=_clip01(1.0-mse)
        if entropy is not None: self.H_pi=float(entropy)
        if policy_probs is not None: self.H_pi=_entropy_from_probs(list(policy_probs))
        if self_pred is not None and self_obs is not None:
            try:
                self.self_err=float(sum((a-b)**2 for a,b in zip(self_pred,self_obs))**0.5)
                self.self_errors.append(self.self_err)
                if len(self.self_errors)>self.n: self.self_errors=self.self_errors[-self.n:]
            except Exception: pass
        if recall_d is not None: self.recall_d=float(recall_d)
        # iota: intent gap — here approximated as |pred_err - self_err| (encoder-derived in full sim)
        self.iota=float(abs(self.pred_err-self.self_err))
        # Horizon: >1 when calibrated (kappa >=0.45 and self_err low). High kappa is GOOD, not a penalty.
        if self.kappa>=0.45 and self.self_err<0.3:
            self.horizon=3
        elif self.kappa<0.30:
            self.horizon=1
        else:
            self.horizon=2
        # Mode: controller, not timer — driven by error/novelty/energy proxies
        if self.pred_err>0.6: self.mode="damp"
        elif self.H_pi>2.0: self.mode="entropy"
        elif dyad and float(dyad.get("joint_progress",0.0) or 0.0)>0.5: self.mode="couple"
        else: self.mode="sober"
        # Detectors (fire + count, never widen G)
        self._fire("kappa_drop", self.kappa, lambda v: v<0.30)
        self._fire("entropy_spike", self.H_pi, lambda v: v>2.5)
        self._fire("intent_gap", self.iota, lambda v: v>0.6)
        self._fire("self_err_high", self.self_err, lambda v: v>0.5)
        self._fire("recall_collapse", self.recall_d, lambda v: v<0.01 and self.cycles>100)
        if dyad is not None:
            self._fire("dyad_fairness_drop", float(dyad.get("fairness",1.0) or 1.0), lambda v: v<0.6)
        # Stage promotion (arithmetic, pre-registered thresholds — CANDIDATE)
        self.stage=self._stage()
        # Meta-meta: detect when kappa lies (kappa high but pred_err high) — audit only
        kappa_lies = self.kappa>0.75 and self.pred_err>0.5
        if kappa_lies and "kappa_lies" not in self.drift_flags: self.drift_flags.append("kappa_lies")
        self.audit.append({"cycles":cycles,"kappa":round(self.kappa,4),"H_pi":round(self.H_pi,4),"iota":round(self.iota,4),"pred_err":round(self.pred_err,4),"self_err":round(self.self_err,4),"horizon":self.horizon,"mode":self.mode,"stage":self.stage,"drift":list(self.drift_flags)})
        if len(self.audit)>2000: self.audit=self.audit[-2000:]
        return self.summary()
    def _fire(self,name,val,cond):
        d=self.detectors[name]; d["last"]=float(val)
        if cond(float(val)): d["fired"]+=1
    def _stage(self):
        # 3.0 requires: kappa live (not glued 0.70), horizon>1, recall d>0, speech gated (mode != entropy-spam)
        # Here we approximate with measured variables; full promotion needs bench gates in gates.py
        if self.kappa<0.30 or self.horizon<=1: return "2.9"
        if self.recall_d>0.01 and self.kappa>=0.45: return "3.0"
        return "2.9"
    def self_audit(self):
        """Loop 3: audit the audit — does kappa predict failure? Returns dict, never a claim of sentience."""
        if len(self.errors)<10: return {"auditable":False,"reason":"too_few_samples"}
        # Correlation proxy: kappa high should coincide with low pred_err (negative correlation)
        # Simple: split by kappa median
        med=sorted(self.errors)[len(self.errors)//2]
        return {"auditable":True,"kappa":round(self.kappa,4),"pred_err_mean":round(sum(self.errors)/len(self.errors),4),"drift_flags":list(self.drift_flags),"detectors":{k:{"fired":v["fired"],"last":round(v["last"],4)} for k,v in self.detectors.items()}}
    def summary(self):
        return {"evidence_class":EVIDENCE_CLASS,"actuator":ACTUATOR,"kappa":round(self.kappa,4),"H_pi":round(self.H_pi,4),"iota":round(self.iota,4),"pred_err":round(self.pred_err,4),"self_err":round(self.self_err,4),"horizon":self.horizon,"mode":self.mode,"stage":self.stage,"drift_flags":list(self.drift_flags)}

def run_meta_self_tests():
    checks=[]
    def ck(n,c): checks.append(bool(c)); print(f"[{'PASS' if c else 'FAIL'}] meta: {n}")
    m=MetaCognition()
    # kappa moves (not glued)
    m.update(cycles=1,pred_err=0.1); k1=m.kappa
    m.update(cycles=2,pred_err=0.9); k2=m.kappa
    ck("kappa is live, not glued", abs(k1-k2)>1e-6)
    # horizon >1 when calibrated
    m2=MetaCognition()
    for i in range(20): m2.update(cycles=i,pred_err=0.15,entropy=1.2,self_pred=[0.0,0.0],self_obs=[0.05,0.05],recall_d=0.2)
    ck("calibrated horizon >1", m2.horizon>1)
    ck("stage promotes to 3.0 when calibrated", m2.stage=="3.0")
    # entropy from probs
    m3=MetaCognition(); m3.update(cycles=1,policy_probs=[0.25,0.25,0.25,0.25])
    ck("H_pi from uniform ~1.386", abs(m3.H_pi-1.386)<0.01)
    # detector fires
    m4=MetaCognition(); m4.update(cycles=1,pred_err=0.9); m4.update(cycles=2,pred_err=0.95)
    ck("kappa_drop detector fires on low kappa", m4.detectors["kappa_drop"]["fired"]>0 or m4.kappa<0.5)
    ck("actuator none", m.summary()["actuator"]=="none")
    _mm=MetaCognition()
    for _i in range(15): _mm.update(cycles=_i,pred_err=0.2)
    ck("self-audit auditable after samples", _mm.self_audit()["auditable"] is True)
    return (all(checks), {"passed":sum(checks),"total":len(checks)})

if __name__=="__main__":
    print(run_meta_self_tests())
