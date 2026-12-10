"""C1/C4: explicit raw-feature contracts and graph reconstruction primitives.

No extractor relation is inferred from correlations. The caller must supply
verified schema provenance and actual raw original records.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Field:
    unit: str
    mutable: bool = False
    integer: bool = False
    lower: float = -math.inf
    upper: float = math.inf
    atol: float = 1e-8

@dataclass(frozen=True)
class Rate:
    target: str
    total: str
    duration: str
    provenance: str
    factor: float = 1.
    rtol: float = .01
    atol: float = 1e-8

class Closure:
    """Deterministic completion of explicitly declared acyclic rate relations."""
    def __init__(self, fields, relations=()):
        self.fields = dict(fields)
        if not self.fields or any(not f.unit or f.lower > f.upper or f.atol < 0
                                  for f in self.fields.values()):
            raise ValueError("invalid field schema")
        pending = list(relations)
        targets = {r.target for r in pending}
        if len(targets) != len(pending):
            raise ValueError("duplicate derived target")
        for r in pending:
            if not r.provenance or not set((r.target,r.total,r.duration)) <= self.fields.keys():
                raise ValueError("missing relation provenance or fields")
            if not math.isfinite(r.factor) or r.rtol < 0 or r.atol < 0:
                raise ValueError("invalid relation coefficients")
        self.relations = []
        resolved = set(self.fields) - targets
        while pending:
            ready = [r for r in pending if {r.total,r.duration} <= resolved]
            if not ready:
                raise ValueError("cyclic dependencies")
            for r in ready:
                pending.remove(r)
                self.relations.append(r)
                resolved.add(r.target)
        self.primitive = frozenset(n for n,f in self.fields.items()
                                   if f.mutable and n not in targets)

    def validate(self, raw, original):
        if set(raw) != set(self.fields) or set(original) != set(self.fields):
            return ["field_set"]
        errors = []
        for name,f in self.fields.items():
            v, v0 = float(raw[name]), float(original[name])
            if not math.isfinite(v) or not math.isfinite(v0):
                errors.append(name + ":nonfinite")
                continue
            if not f.mutable and not math.isclose(v,v0,rel_tol=0,abs_tol=f.atol):
                errors.append(name + ":immutable")
            if v < f.lower-f.atol or v > f.upper+f.atol:
                errors.append(name + ":bounds")
            if f.integer and abs(v-round(v)) > f.atol:
                errors.append(name + ":integer")
        for r in self.relations:
            d,t,v = (float(raw[n]) for n in (r.duration,r.total,r.target))
            if not all(map(math.isfinite,(d,t,v))) or d <= 0:
                errors.append(r.target + ":unsupported_relation")
            elif not math.isclose(v,r.factor*t/d,rel_tol=r.rtol,abs_tol=r.atol):
                errors.append(r.target + ":relation")
        return errors

    def complete(self, original, edits):
        if self.validate(original,original):
            raise ValueError("original violates declared contract")
        if not set(edits) <= self.primitive:
            raise ValueError("only editable primitive fields allowed")
        raw = dict(original)
        raw.update(edits)
        # Preserve exact original fields if no upstream value changed.
        for r in self.relations:
            if raw[r.total] != original[r.total] or raw[r.duration] != original[r.duration]:
                if float(raw[r.duration]) <= 0:
                    raise ValueError("unsupported duration")
                raw[r.target] = r.factor*float(raw[r.total])/float(raw[r.duration])
        errors = self.validate(raw,original)
        if errors:
            raise ValueError(";".join(errors))
        return raw

def incident_means(edges, src, dst, n, include=None):
    """Independent reference via explicit incidence accumulation; self-loop twice."""
    edges = np.asarray(edges,dtype=np.float64)
    src,dst = np.asarray(src),np.asarray(dst)
    if edges.ndim != 2 or src.shape != (len(edges),) or dst.shape != src.shape:
        raise ValueError("incompatible graph shapes")
    if n < 1 or not np.issubdtype(src.dtype,np.integer) or not np.issubdtype(dst.dtype,np.integer):
        raise ValueError("invalid endpoints")
    if np.any(src<0) or np.any(dst<0) or np.any(src>=n) or np.any(dst>=n):
        raise ValueError("endpoint outside graph")
    if not np.isfinite(edges).all():
        raise ValueError("nonfinite graph")
    mask = np.ones(len(edges),dtype=bool) if include is None else np.asarray(include,dtype=bool)
    if mask.shape != src.shape:
        raise ValueError("invalid policy membership")
    sums=np.zeros((n,edges.shape[1]),dtype=np.float64)
    deg=np.zeros(n,dtype=np.int64)
    for k in np.flatnonzero(mask):
        for v in (src[k],dst[k]):
            sums[v]+=edges[k]
            deg[v]+=1
    return sums/np.maximum(deg,1)[:,None],deg

def affine_update(hosts, delta, src, dst, k, degrees, included=True):
    """Fast fixed-membership affine lift; does not change topology."""
    out=np.array(hosts,dtype=np.float64,copy=True)
    delta=np.asarray(delta,dtype=np.float64)
    if delta.shape != (out.shape[1],) or not np.isfinite(delta).all():
        raise ValueError("invalid intervention")
    if included:
        for v in (src[k],dst[k]):
            if degrees[v] <= 0:
                raise ValueError("invalid incident degree")
            out[v]+=delta/degrees[v]
    return out

def discrepancy_bound(le,lv,omega,rs,rp):
    terms=(le,lv,omega,rs,rp)
    if any(not math.isfinite(x) or x<0 for x in terms):
        raise ValueError("bounds and residuals must be finite and nonnegative")
    return (le+lv*omega)*rs+lv*rp
