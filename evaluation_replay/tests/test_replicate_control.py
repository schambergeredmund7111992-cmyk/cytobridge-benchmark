"""Regression checks for the cross-plate label-permutation calibration."""
from pathlib import Path
import sys,itertools,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from trained_stats_v2 import null_from_perms,test_only_scores

# Full enumeration: fixing a query and permuting target labels has mean 1/2,
# even with ties. No query substitution or same-target self-match is introduced.
idx=np.arange(4)
s=np.array([[1,.2,.2,-.3],[.5,1,.1,.1],[.3,.7,1,-.2],[.3,.3,.6,1.]])
key=('plate','context');groups={key:(idx,s)}
perms={key:np.array(list(itertools.permutations(range(4))))}
np.testing.assert_allclose(null_from_perms(groups,perms,4).mean(axis=0),.5,atol=1e-14,rtol=0)

# Real data: every observed query comes from another plate, same drug/context;
# scoring agrees itemwise with the frozen positive-control output.
root=Path(__file__).resolve().parents[1]
meta=pd.read_csv(root/'benchmark/sciplex/test_item_targets_metadata.csv')
for target,source in [('drug_s','drug_id'),('context_s','context_id'),('batch_s','batch')]:
    meta[target]=meta[source].astype(str).str.strip()
z=np.load(root/'benchmark/sciplex/test_item_targets.npz',allow_pickle=True)
truth=z['truth' if 'truth' in z.files else 'true'].astype(float)
partners=np.empty(len(meta),dtype=int)
for _,g in meta.groupby(['drug_s','context_s']):
    assert len(g)==2
    a,b=g.index;assert meta.loc[a,'batch_s']!=meta.loc[b,'batch_s']
    partners[a]=b;partners[b]=a
panels=json.loads((root/'benchmark/sciplex/training_gene_panels.json').read_text())
scores,_=test_only_scores(truth[partners],truth,meta,panels)
ref=pd.read_csv(root/'outputs/sciplex/plate_replicate_per_item.csv')
np.testing.assert_allclose(scores,ref.replicate_score,atol=1e-12,rtol=0)
assert np.all(partners==ref.partner_index)
print('PASS: exact permutation symmetry, cross-plate query identity, unchanged positive scores')
