"""Independent offline reference audit of already supplied graph explanations."""
import math
import numpy as np
from .contract import incident_means

def verify_graph_record(*, schema, original_raw, proposed_raw, preprocess,
                        original_edges, proposed_edge, proposed_hosts,
                        src,dst,n,k,score,margin,include=None,rtol=1e-6,atol=1e-6):
    """Check declared raw semantics, frozen preprocessing and full graph rebuild.

    score(edges,hosts) must evaluate the frozen detector at the queried edge.
    The caller owns topology/policy provenance and checks original alert status.
    No relation is inferred, and no packet-level feasibility is certified.
    Returns (bool, reference_score, reason); failure may have no score.
    """
    if not math.isfinite(margin) or margin<=0:
        raise ValueError("positive finite margin required")
    try:
        if schema.validate(original_raw,original_raw):
            return False,float("nan"),"original_schema"
        if schema.validate(proposed_raw,original_raw):
            return False,float("nan"),"semantic"
        edges=np.array(original_edges,dtype=np.float64,copy=True)
        original=np.asarray(preprocess(original_raw),dtype=np.float64)
        new=np.asarray(preprocess(proposed_raw),dtype=np.float64)
        if original.shape!=edges[k].shape or not np.allclose(original,edges[k],rtol=rtol,atol=atol):
            return False,float("nan"),"original_identity"
        pe=np.asarray(proposed_edge,dtype=np.float64)
        if new.shape!=edges[k].shape or pe.shape!=new.shape or not np.isfinite(new).all() or not np.allclose(pe,new,rtol=rtol,atol=atol):
            return False,float("nan"),"preprocessing"
        edges[k]=new
        hosts,_=incident_means(edges,src,dst,n,include)
        ph=np.asarray(proposed_hosts,dtype=np.float64)
        if ph.shape!=hosts.shape or not np.allclose(ph,hosts,rtol=rtol,atol=atol):
            return False,float("nan"),"graph_policy"
        q=float(score(edges,hosts))
        return (True,q,"verified") if math.isfinite(q) and q<=-margin else (False,q,"margin")
    except (TypeError,ValueError,KeyError,IndexError,OverflowError,ZeroDivisionError):
        return False,float("nan"),"invalid_configuration"
