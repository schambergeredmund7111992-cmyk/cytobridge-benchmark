from pathlib import Path
import subprocess,sys,argparse,json,hashlib
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('replayed'));args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
missing=[x for x in ['predictions/sciplex','predictions/tahoe'] if not (root/x).is_dir()]
if missing: raise SystemExit('Extract S2 Data, S3 Data and S4 Data into the same folder as S1 Data before running: missing '+','.join(missing))
bad=[]
for line in (root/'CHECKSUMS.sha256').read_text('utf-8').splitlines():
 h,rel=line.split(maxsplit=1);p=root/rel.strip()
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:bad.append(rel)
if bad:raise RuntimeError('Checksum failure: '+str(bad))
def run(arguments):
 subprocess.run([sys.executable,*map(str,arguments)],cwd=root,check=True)
run([root/'tests/test_scorer.py'])
run([root/'tests/test_item_reference.py'])
run([root/'tests/test_replicate_control.py'])
for ds in ['sciplex','tahoe']:
 d=out/ds;d.mkdir(exist_ok=True)
 run([root/'code/trained_stats_v2.py','--benchmark',root/'benchmark'/ds,'--pred-dir',root/'predictions'/ds,'--panels',root/'benchmark'/ds/'training_gene_panels.json','--out-prefix',d/'final','--n-perm','10000'])
 run([root/'code/correlation_ddc.py','--benchmark',root/'benchmark'/ds,'--pred-dir',root/'predictions'/ds,'--panels',root/'benchmark'/ds/'training_gene_panels.json','--ddc-per-item',d/'final_per_item.csv','--out-prefix',d/'correlation','--figure',d/'correlation.png'])
run([root/'code/e_replicate_control.py','--truth-npz',root/'benchmark/sciplex/test_item_targets.npz','--pred-dir',root/'benchmark/sciplex','--panels',root/'benchmark/sciplex/training_gene_panels.json','--out-prefix',out/'sciplex/plate_replicate','--figure',out/'sciplex/plate_replicate.png','--n-perm','2000'])
import pandas as pd,numpy as np
report={}
for ds in ['sciplex','tahoe']:
 for suffix in ['summary','paired_summary','per_seed','per_drug','per_item']:
  a=pd.read_csv(root/'outputs'/ds/('final_'+suffix+'.csv'));b=pd.read_csv(out/ds/('final_'+suffix+'.csv'))
  if list(a.columns)!=list(b.columns) or a.shape!=b.shape:raise AssertionError((ds,suffix,'shape mismatch'))
  nums=a.select_dtypes(include=[np.number]).columns
  for col in a.columns.difference(nums):
   if not a[col].fillna('').astype(str).equals(b[col].fillna('').astype(str)):raise AssertionError((ds,suffix,col,'identity mismatch'))
  delta=float(np.nanmax(np.abs(a[nums].to_numpy()-b[nums].to_numpy()))) if len(nums) else 0
  if delta>1e-12:raise AssertionError((ds,suffix,delta))
  report[ds+'_'+suffix+'_max_abs_difference']=delta
ref=json.loads((root/'outputs/sciplex/plate_replicate_summary.json').read_text());new=json.loads((out/'sciplex/plate_replicate_summary.json').read_text())
for key in ['mean_replicate_score','null_mean','null_sd','p_positive']:
 if abs(ref[key]-new[key])>1e-12:raise AssertionError(('positive control',key))
report['calibration_reproduced']=True
for ds in ['sciplex','tahoe']:
 a=pd.read_csv(root/'outputs'/ds/('correlation_'+ds+'_summary.csv'));b=pd.read_csv(out/ds/'correlation_summary.csv');pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=0)
report['matched_correlation_reproduced']=True
report['status']='PASS'
(out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
