from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
root=Path('/root/sciplex_human_only_control_20261103/benchmark')
out=Path('/root/submission_truth_audit_20261211');out.mkdir(exist_ok=True)
m=pd.read_parquet(root/'test.parquet').reset_index(drop=True)
treated=np.load(root/'test_treated_counts.npy',mmap_mode='r')
ctrl=np.load(root/'test_truth_control_counts.npy',mmap_mode='r')
inputs=np.load(root/'test_input_control_counts.npy',mmap_mode='r')
records=[];truths=[];refs=[];target_means=[]
def digest(values):
 h=hashlib.sha256()
 for v in values:
  b=str(v).encode();h.update(len(b).to_bytes(8,'little'));h.update(b)
 return h.hexdigest()
for (drug,ctx,batch),idx in m.groupby(['drug_id','cell_line','batch'],sort=True).indices.items():
 idx=np.sort(np.asarray(idx))
 if len(idx)<10:continue
 t=np.asarray(treated[idx],dtype='float64').mean(0);r=np.asarray(ctrl[idx],dtype='float64').mean(0)
 truths.append((np.log1p(t)-np.log1p(r)).astype('float32'));refs.append(r.astype('float32'));target_means.append(t.astype('float32'))
 records.append(dict(drug_id=str(drug).strip(),context_id=ctx,batch=batch,n_cells=len(idx),treatment_ids_sha256=digest(m.iloc[idx].treated_cell_id.astype(str)),input_control_ids_sha256=digest(m.iloc[idx].input_control_cell_id.astype(str))))
genes=np.load(root/'test_targets.npz',allow_pickle=True)['gene_ids']
truth=np.stack(truths);meta=pd.DataFrame(records);meta.to_csv(out/'test_item_targets_metadata.csv',index=False)
np.savez_compressed(out/'test_item_targets.npz',true=truth,gene_ids=genes,treated_mean=np.stack(target_means),truth_reference=np.stack(refs))
# Sample and whole-array equality against the source raw-count export, independent of predictions.
src=Path('/root/autodl-tmp/cytobridge_accept_data/processed/sciplex_accept/drug_disjoint_v2/splits')
rawcheck={}
for name,arr in [('treated',treated),('truth_control',ctrl),('input_control',inputs)]:
 raw=np.load(src/('sciplex_test_'+name+'_counts.npy'),mmap_mode='r')
 maxdiff=0.
 for start in range(0,len(arr),1000):maxdiff=max(maxdiff,float(np.max(np.abs(np.asarray(arr[start:start+1000],dtype='float64')-np.asarray(raw[start:start+1000,:2148],dtype='float64')))))
 rawcheck[name]=maxdiff
z=np.load('/root/sciplex_human_only_control_20261103/predictions/cytobridge_full_seed11.npz',allow_pickle=True)
pm=pd.read_csv('/root/sciplex_human_only_control_20261103/predictions/cytobridge_full_seed11_metadata.csv')
key=lambda x:list(x.drug_id.astype(str).str.strip()+'||'+x.context_id.astype(str)+'||'+x.batch.astype(str))
pos={k:i for i,k in enumerate(key(meta))};order=[pos[k] for k in key(pm)]
report={'n_items':len(meta),'n_drugs':int(meta.drug_id.nunique()),'n_genes':len(genes),'independent_item_truth_vs_saved_max_abs':float(np.max(np.abs(truth[order]-z['truth']))),'source_count_arrays_vs_original_mixed_human_prefix_max_abs':rawcheck,'source':'separate benchmark cell-level counts and per-cell test manifest; no prediction array used to construct targets','independence_limit':'reconstruction from frozen count export, not reprocessing FASTQ'}
(out/'independent_truth_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
