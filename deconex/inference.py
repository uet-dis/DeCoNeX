"""Budgeted offline verification of a finite experimental frontier."""
from dataclasses import dataclass
from typing import Callable, Hashable, Optional
import math

@dataclass(frozen=True)
class Candidate:
    key: Hashable
    cost: float
    priority: float
    payload: Optional[bytes]
    def __post_init__(self):
        hash(self.key)
        if self.payload is not None and not isinstance(self.payload,bytes):
            raise TypeError("payload must be immutable serialized bytes")

@dataclass(frozen=True)
class AuditResult:
    status: str
    incumbent: Optional[Candidate]
    calls: int
    ledger: tuple

@dataclass
class Budget:
    limit: int
    used: int = 0
    def __post_init__(self):
        if not isinstance(self.limit,int) or self.limit<0 or self.used!=0:
            raise ValueError("invalid budget")
    def reserve(self,count):
        if not isinstance(count,int) or count<0:
            raise ValueError("invalid reservation")
        if self.used+count>self.limit:
            return False
        self.used+=count
        return True

def audit_frontier(frontier, oracle: Callable, verifier: Callable, budget: Budget,
                   margin: float, fifo_every: int=8, expand: Optional[Callable]=None,
                   score_rtol: float=1e-5, score_atol: float=1e-6):
    """Offline audit of supplied candidates, not packet synthesis.

    Oracle and verifier are reserved one forward each; accounting is conservative
    if an evaluation exits early. The verifier independently recomputes the
    reference score and returns (bool, score, reason). The caller must perform
    the original-state checks and include query/policy/schema/checkpoint in keys.
    Expansion may supply further immutable candidates based on feedback.
    """
    if (not math.isfinite(margin) or margin<=0 or fifo_every<1 or
        not math.isfinite(score_rtol) or not math.isfinite(score_atol) or
        score_rtol<0 or score_atol<0):
        raise ValueError("invalid inference configuration")
    pending=list(frontier)
    seen=set()
    incumbent=None
    ledger=[]
    steps=0
    while pending:
        if budget.used+2>budget.limit:
            break
        idx=0 if (steps+1)%fifo_every==0 else max(range(len(pending)),
              key=lambda i: pending[i].priority)
        candidate=pending.pop(idx)
        if candidate.key in seen:
            continue
        seen.add(candidate.key)
        if not math.isfinite(candidate.cost) or candidate.cost<0 or not math.isfinite(candidate.priority):
            ledger.append((candidate.key,"invalid_candidate",budget.used,None))
            continue
        if not budget.reserve(2):
            break
        steps+=1
        try:
            score=float(oracle(candidate))
            valid,ref,reason=verifier(candidate)
            ref=float(ref)
            agrees=(math.isfinite(score) and math.isfinite(ref) and
                    math.isclose(score,ref,rel_tol=score_rtol,abs_tol=score_atol))
            passed=valid is True and agrees and score<=-margin and ref<=-margin
            if valid is True and not agrees: reason="score_discrepancy"
            elif valid is True and not passed: reason="margin"
        except Exception as exc:
            passed=False
            reason="evaluation_error:"+type(exc).__name__
        if passed and (incumbent is None or candidate.cost<incumbent.cost):
            incumbent=candidate
        ledger.append((candidate.key,"verified" if passed else str(reason),
                       budget.used,None if incumbent is None else incumbent.cost))
        if expand is not None:
            pending.extend(expand(candidate,passed,reason,budget.limit-budget.used))
    return AuditResult("Verified" if incumbent is not None else "Abstain",
                       incumbent,budget.used,tuple(ledger))
