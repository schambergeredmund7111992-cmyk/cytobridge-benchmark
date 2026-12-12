from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from trained_stats_v2 import load_benchmark,load_pred,verify_against_targets
root=Path(__file__).resolve().parents[1]
b=load_benchmark(root/'benchmark/sciplex');p,t,m,g=load_pred(root/'predictions/sciplex/cytobridge_full_seed11.npz',len(b['genes']))
assert verify_against_targets(m,t,g,b,'real reference')['independent_plate_item_truth_check']
wrong=t.copy();wrong[0,0]+=1
try:verify_against_targets(m,wrong,g,b,'tampered truth')
except ValueError:pass
else:raise AssertionError('changed plate-item truth was accepted')
wrong=m.copy();wrong.loc[0,'n_cells']+=1
try:verify_against_targets(wrong,t,g,b,'tampered cell count')
except ValueError:pass
else:raise AssertionError('changed item cell count was accepted')
print('PASS independent item truth and cell-count rejection checks (2)')
