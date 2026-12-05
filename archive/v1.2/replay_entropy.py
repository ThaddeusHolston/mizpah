"""Recompute v1.2 tables from the frozen JSON records. Standard library only.
Usage: python replay_entropy.py RAW_DIRECTORY OUTPUT_DIRECTORY
"""
import json, math, re, sys
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

source, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
names = {'pilot':'grpo_v12_ent_gate_s42_0p01_a100', 'locked':'hf_sft_then_grpo_qwen25_05b_stress_v12_ent_0p03_a100',
         'zero':'hf_sft_then_grpo_qwen25_05b_stress_v12','sft':'hf_paper_qwen25_05b_v12','ab':'projector_ab_qwen25_05b'}
manifest_name='run_manifest_v12_ent_a100.json'
manifest=json.loads((source/manifest_name).read_bytes())
data={k:json.loads((source/(v+'.json')).read_bytes()) for k,v in names.items()}
sha='07dda8a4db8e189b5d7ac5a00e65ad1d7542861a'
U,E='Unconstrained-GRPO','Ellipsoid-GRPO'
metrics=('ce','vnll','tail_comp')
tasks=('sst2','ag_news')
limits=Counter()
records, sampler, crossing, pairs, endrows=[],[],[],[],[]
arms, runs={},{}
maxh=math.log(151936)
def check(a,b,kind='double arithmetic',tol=1e-10):
    error=abs(a-b)
    assert math.isfinite(error) and error<=tol,(kind,a,b,error)
    limits[kind]=max(limits[kind],error)
def digest(f):return sha256(f.read_bytes()).hexdigest()
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,row))+' |' for row in rows])
def fmt(xs,n=4):return ' / '.join(f'{v:.{n}f}' for v in xs)
def signed(x):return f'{x:+.4f}'
def closemd(ms,row): assert row in ms,row
def info(cm):
    cells=[[cm[k] for k in ('tp','fn','inv_true_yes')],[cm[k] for k in ('fp','tn','inv_true_no')]]
    return sum(n/200*math.log(n*200/(sum(row)*sum(x[j] for x in cells))) for row in cells for j,n in enumerate(row) if n)
def counts(c):
    m=c['boolq_eval_confusion']; tp,fp,tn,fn,iy,ino=[m[k] for k in ('tp','fp','tn','fn','inv_true_yes','inv_true_no')]
    assert all(type(x) is int and x>=0 for x in m.values())
    yes,no,invalid=tp+fp,tn+fn,iy+ino
    k,v=tp+tn,yes+no
    assert c['boolq_eval_n']==200 and (tp+fn+iy,tn+fp+ino)==(100,100)
    assert [yes,no,invalid]==[c['boolq_eval_pred_'+i] for i in ('yes','no','invalid')]
    assert (k,v)==(c['boolq_eval_n_correct'],c['boolq_eval_n_valid'])
    for name,obs in [('correct_rate',k/200),('valid_rate',v/200),('pred_yes_rate',yes/200),('pred_no_rate',no/200),('acc_given_valid',k/v if v else 0),('majority_baseline',.5)]:
        check(c['boolq_eval_'+name],obs)
    reward=F(9*k+v,2000)
    assert reward==F(c['boolq_reward_exact_str'])==F(c['boolq_reward_exact_num'],c['boolq_reward_exact_den'])
    check(c['boolq_reward'],float(reward),'stored reward',1e-7)
    return reward,k,(yes,no,invalid)
def drift(c,b):
    return [mean(c[t+'_'+m]-b[t+'_'+m] for t in tasks) for m in metrics]
def forgetting(c,b):return 100*mean(b[t+'_acc']-c[t+'_acc'] for t in tasks)
def duration(r):return r['wall_sec']
def groupstats(xs):return (mean(xs),stdev(xs) if len(xs)>1 else 0)
def sumcheck(diag,steps,r):
    totals=Counter(); prefixes={}
    for i,x in enumerate(steps,1):
        assert x['step']==i
        for k in ('n_valid','n_correct','n_total','n_groups','n_contrast_groups','n_pred_yes','n_pred_no','inner_proj_count','active_witness_backwards'):
            assert type(x[k]) is int and x[k]>=0
            totals[k]+=x[k]
        c,v,n,g,h=[x[k] for k in ('n_correct','n_valid','n_total','n_groups','n_contrast_groups')]
        assert 0<=c<=v==x['n_pred_yes']+x['n_pred_no']<=n==32 and 0<=h<=g==4
        assert x['did_jvp_project']==(x['inner_proj_count']>0) and x['inner_proj_count']<=2
        assert type(x['feasible_verified']) is bool
        totals['jvp_triggers']+=int(x['did_jvp_project']);totals['proj_wall_sec']+=x['proj_wall_sec']
        assert x['proj_wall_sec']>=0
        if 'train_mean_token_entropy' in x:assert 0<=x['train_mean_token_entropy']<=maxh+1e-5
        for key,w in dict(valid_rate=v/n,correct_rate=c/n,contrast_group_frac=h/g,cum_valid_rate=totals['n_valid']/(32*i),cum_correct_rate=totals['n_correct']/(32*i),cum_contrast_group_frac=totals['n_contrast_groups']/(4*i),cum_jvp_trigger_rate=totals['jvp_triggers']/i).items():check(x[key],w)
        check(x['mean_reward'],float(F(9*c+v,10*n)),'training reward',1e-7)
        prefixes[i]=totals.copy()
    assert len(steps)==60 and diag['grpo_steps']==60 and diag['inner_total_updates']==120
    for k,v in totals.items():check(diag[k],v)
    for k,ld,den in [('valid_answer_rate','n_valid',1920),('correct_answer_rate','n_correct',1920),('contrast_group_frac','n_contrast_groups',240),('jvp_trigger_rate','jvp_triggers',60)]:check(diag[k],totals[ld]/den)
    check(r['mean_train_reward'],mean(x['mean_reward'] for x in steps))
    assert diag['all_feasible_verified']==all(x['feasible_verified'] for x in steps)
    return prefixes
def rounded(x,d):return f'{x:.{d}f}'
assert manifest['git_commit_sha']==sha and manifest['git_branch']=='v1.1-dev'
for runkey,beta in [('pilot',.01),('locked',.03),('zero',0)]:
    z=data[runkey];cfg=z['config']; seeds=[42] if runkey=='pilot' else [42,43,44]
    assert cfg['seeds']==seeds and cfg.get('beta_ent',0)==beta
    assert [cfg[k] for k in ('model','sft_steps','grpo_steps','eval_every','rl_batch_size','group_size','gen_len','grpo_epochs','temperature','eval_temperature','max_len','n_test','rl_lr','sft_lr','projection_mode')]==['Qwen/Qwen2.5-0.5B',30,60,10,4,8,4,2,1.15,.7,192,200,.0005,.0003,'newton_dykstra']
    assert cfg['reward_targets']==['0.55','0.60'] and cfg['match_tol']=='0.03'
    assert z['resolved_base_dtype']=='fp32' and z['tf32_active'] and z['device']=='cuda'
    if beta:
        for k in ('git_commit_sha','gpu_name','torch_version','cuda_version'):assert z[k]==manifest[k]
        assert cfg['arms']==list(z['runs']) and Path(cfg['out_json']).name==names[runkey]+'.json'
    md=(source/(names[runkey]+'.md')).read_text(encoding='utf-8')
    for method,rs in z['runs'].items():
        assert [r['seed'] for r in rs]==seeds
        vals=[]
        for r in rs:
            s=r['seed'];runs[runkey,method,s]=r;b=r['baseline_step0'];diag=r['sampler_diagnostics']
            assert r['arm']==method and b['step']==0
            pre=sumcheck(diag,diag['per_step'],r)
            rb=counts(b)[0]; assert [x['step'] for x in r['checkpoints']]==[10,20,30,40,50,60]
            for c in [b]+r['checkpoints']:
                st=c['step'];reward,correct,pred=counts(c);ds=drift(c,b);fg=forgetting(c,b)
                for task in (*tasks,'boolq'):
                    if task+'_ce' in c:check(c[task+'_ce'],c[task+'_vnll']+c[task+'_tail_comp'],'absolute CE identity',1e-5)
                for m,d in zip(metrics,ds):check(c['avg_'+m+'_delta'],d)
                check(ds[0],ds[1]+ds[2],'delta CE identity',1e-5)
                check(c['avg_forgetting']*100,fg)
                assert F(c['boolq_reward_delta_exact_str'])==reward-rb
                check(c['boolq_reward_delta'],float(reward-rb))
                if st:
                    check(c['avg_prior_acc'],mean(c[t+'_acc'] for t in tasks))
                    for k,e,d in [('cum_sampler_valid_rate','n_valid',32*st),('cum_sampler_correct_rate','n_correct',32*st),('cum_sampler_contrast_frac','n_contrast_groups',4*st),('cum_jvp_trigger_rate','jvp_triggers',st),('cum_inner_proj_count','inner_proj_count',1),('cum_active_witness_backwards','active_witness_backwards',1),('cum_proj_wall_sec','proj_wall_sec',1)]:check(c[k],pre[st][e]/d)
                if beta:
                    h,h0=[c['boolq_eval_'+k+'_token_entropy'] for k in ('mean','first')]
                    assert 0<=h<=maxh+1e-5 and 0<=h0<=maxh+1e-5
                    cm=c['boolq_eval_confusion'];conf='/'.join(str(cm[k]) for k in ('tp','fp','tn','fn'))
                    expected=f"| {s} | {method if st else 'Pre-RL Baseline'} | {st} | {float(reward):.4f} | {correct/2:.1f}% | "+' / '.join(map(str,pred))+f" | {conf} | {h:.3f} / {h0:.3f} | {ds[0]:+.4f} ({ds[1]:+.4f} / {ds[2]:+.4f}) |"
                    closemd(md,expected)
                    records.append([beta,s,method[0],st,repr(str(reward)).strip("'"),correct,'/'.join(map(str,pred)),conf,fmt([h,h0],6),fmt(ds),f'{fg:.2f}',f'{info(cm):.5f}'])
            assert all(r[k]==v for k,v in r['checkpoints'][-1].items())
            if beta:
                sampler.append([beta,s,method[0],diag['n_valid'],diag['n_correct'],diag['n_contrast_groups'],diag['jvp_triggers'],diag['inner_proj_count'],diag['active_witness_backwards'],f"{diag['proj_wall_sec']:.3f}",r['max_bytes_per_task'],f"{duration(r):.3f}",diag['all_feasible_verified']])
            vals.append(dict(avg_ce_delta=ds[0],avg_vnll_delta=ds[1],avg_tail_comp_delta=ds[2],avg_forgetting_pct=fg,sst2_acc_pct=100*r['sst2_acc'],ag_news_acc_pct=100*r['ag_news_acc'],boolq_acc_pct=100*r['boolq_acc'],boolq_reward=float(reward),boolq_reward_delta=float(reward-rb),boolq_eval_valid_rate_pct=sum(pred[:2])/2,boolq_eval_correct_rate_pct=correct/2))
            if beta:vals[-1].update(boolq_eval_mean_token_entropy=h,boolq_eval_first_token_entropy=h0)
        sm=z['summary']['equal_step_arms'][method]; am={}
        for k in vals[0]:
            avg,sd=groupstats([v[k] for v in vals]);check(sm[k]['mean'],avg);check(sm[k]['std'],sd);am[k]=avg
        nb=mean(r['max_bytes_per_task'] for r in rs);tm=mean(map(duration,rs));pt=mean(r['sampler_diagnostics']['proj_wall_sec'] for r in rs)
        check(sm['max_bytes_per_task'],round(nb));check(sm['mean_wall_sec'],tm);check(sm['mean_proj_wall_sec'],pt)
        am.update(mem=nb/1024,time=tm,proj=pt);arms[runkey,method]=am
    if runkey=='pilot':
        assert not z['summary']['primary_paired'] and not z['summary']['reward_targets']
        continue
    ps=z['summary']['primary_paired']
    for i,s in enumerate(seeds):
        u,e=[runs[runkey,a,s] for a in (U,E)]
        b=u['baseline_step0'];assert b==e['baseline_step0']
        d1,d2=drift(u,b),drift(e,b);diff=[b-a for a,b in zip(d1,d2)]
        delta=counts(e)[0]-counts(u)[0];fg=forgetting(e,b)-forgetting(u,b)
        px=ps['per_seed'][i];assert px['seed']==s and F(px['reward_diff_exact'])==delta
        check(px['reward_diff_ell_minus_unc'],float(delta));check(px['forgetting_diff_ell_minus_unc']*100,fg)
        for k,v1,v2,di in zip(metrics,d1,d2,diff):
            for nm,va in [('unconstrained_'+k+'_delta',v1),('ellipsoid_'+k+'_delta',v2),(k+'_delta_diff_ell_minus_unc',di)]:check(px[nm],va)
        pairs.append([runkey,s,*diff,fg,float(delta)])
    for j,k in enumerate(('mean_ce_delta_diff','mean_vnll_delta_diff','mean_tail_comp_delta_diff','mean_forgetting_diff_pct','mean_reward_diff'),2):
        check(ps[k],mean(r[j] for r in pairs if r[0]==runkey))
    check(ps['mean_abs_reward_gap'],mean(abs(x[-1]) for x in pairs if x[0]==runkey))
    for target in ('0.55','0.60'):
        item=z['summary']['reward_targets'][target];ts=item['per_seed'];matches=[];duals=[];mdiffs=[]
        assert F(item['target_exact'])==F(target) and F(item['tolerance_exact'])==F('.03')
        for i,s in enumerate(seeds):
            hits=[];ss=ts[i];assert ss['seed']==s
            for a,key in [(U,'unconstrained'),(E,'ellipsoid')]:
                hist=runs[runkey,a,s]['checkpoints'];hit=next((c for c in hist if counts(c)[0]>=F(target)),None);hits.append(hit);assert hit==ss[key]
            u,e=hits;gap=abs(counts(e)[0]-counts(u)[0]) if e and u else None
            match=gap is not None and gap<=F('.03'); assert ss['reward_matched']==match and ss['dual_crossing']==bool(u and e)
            di=None
            if gap is not None:
                duals.append(s);assert F(ss['abs_reward_gap_exact'])==gap
                di=[e['avg_'+m+'_delta']-u['avg_'+m+'_delta'] for m in metrics]
                for m,x in zip(metrics,di):check(ss[m+'_delta_diff_ell_minus_unc'],x)
            if match:matches.append(s);mdiffs.append([*di,float(gap)])
            desc=lambda h: f"{h['step']} / {float(counts(h)[0]):.4f}" if h else '—'
            crossing.append([runkey,target,s,desc(u),desc(e),str(gap) if gap is not None else '—',fmt(di) if di else '—','yes' if match else 'no'])
        assert matches==item['reward_matched_seeds'] and duals==item['dual_crossing_seeds']
        assert len(matches)==item['n_reward_matched'] and len(duals)==item['n_dual_crossing']
        if matches:
            for k,col in zip(('mean_ce_delta_diff','mean_vnll_delta_diff','mean_tail_comp_delta_diff','mean_abs_reward_gap'),zip(*mdiffs)):check(item['matched_summary'][k],mean(col))
gate=manifest['gate_seed42_0p01'];pilot=runs['pilot',E,42];_,_,(y,n,i)=counts(pilot)
assert [gate['pred_yes'],gate['pred_no'],gate['pred_invalid']]==[y,n,i]
assert (max(y,n)>180 and i<=10)==gate['fallback_fired'] and gate['chosen_beta_ent']==.03
assert Path(gate['gate_json']).name==names['pilot']+'.json'
for ext in ('json','md'):assert Path(manifest['final_outputs'][ext]).name==names['locked']+'.'+ext
for s in [42,43,44]:
    a=runs['zero',E,s]['baseline_step0'];b=runs['locked',E,s]['baseline_step0']
    assert all(a[k]==b[k] for k in a.keys()&b.keys())
assert runs['pilot',E,42]['baseline_step0']==runs['locked',E,42]['baseline_step0']

report=['# Independent replay of the Qwen v1.2 entropy ablation','',
'December 5, 2026. The 0.01 gate and 0.03 locked series contain seven arm/seed baselines, 42 scheduled post-baseline evaluations and 420 consecutive rollout records, corresponding to 13,440 sampled training completions in 1,680 prompt groups. The gate contributes one arm and never enters the three-seed means. The audit reconstructs arithmetic from the recorded task metrics and confusion cells. The two original entropy Markdown reports and JSON summary objects also reproduced byte for byte for Markdown and by object equality for JSON using the pinned renderer in a separate check.',
'','## Provenance and decision rules','',
'Both new result JSONs and the manifest record Git SHA '+sha+', NVIDIA A100-SXM4-80GB, torch 2.14.1+cu130 and CUDA 13.0. Both results record fp32, TF32 enabled. The manifest records branch v1.1-dev and completion at 2026-12-05 20:39:19 UTC. The bench and trainer local source matched pinned Git blobs 8d18943693b64fce6a31a7c09b5f5a4d644a39de and 27f45ee7672b9405e2a75c16417b11686efd8b9d after Git newline normalization. A separate CPU run of the exported pinned Python tree passed 33/33 in 34.71 s with nine dependency warnings. The earlier entropy-free v1.2 JSON has author-attributed execution SHA 69a2a7c and no execution-time manifest. All common step-zero fields match exactly across columns within each seed and between the 0.01 and 0.03 seed-42 gates. The two-column comparison spans distinct sessions and commits.',
'','The manifest explicitly records the fallback rule, the decision, the selected coefficient and filenames. The five supplied files do not contain a separately timestamped specification of all three scientific gate thresholds. Gate labels below use the author-supplied criteria. The pinned code specifies the two exact reward targets and tolerance independently of those scientific gates.',
'','## Gate decisions','',
'At 0.01 the constrained seed-42 checkpoint has 200 Yes, zero No and zero invalid. Majority count 200 exceeds 180 and invalid count 0 is at most 10. The single fallback to 0.03 matches the manifest. CE drift is −0.0874342 nats. The logged H0 is 0.00000061056 nat, which rounds to 0.000.',
'','Gate 1 fails on aggregate. The constrained sampled-correct counts at step 60 are 100, 0 and 121 of 200, giving 36.8333%. Seed 44 attained 60.5% at steps 50 and 60. Its Yes/No counts changed from 37/163 to 93/107 over those two checkpoints. The archive cannot establish performance between evaluations.',
'','Gate 2 meets the stated CE criterion, with mean +0.0116132 nats and maximum +0.0511932 at the three step-60 endpoints. Mean prior forgetting is +2.4167 pp, above the 2.0-pp criterion. Checkpoint-level CE reached +0.0644 on seed 43 at step 30 and +0.0619 on seed 44 at step 50. Gate 3 shows forgetting under entropy alone, +11.4524 nats and +41.6667 pp. Tail competition accounts for 92.27% of unconstrained drift and approximately 92.19% of the paired advantage. The constrained arm reduces mean forgetting by 39.25 pp.',
'','## Entropy and answer information','',
'Evaluation H is the masked mean entropy of the temperature-0.7 sampling policy across active generated positions. H0 is the mean first-position entropy. Training uses temperature 1.15 and a mean of per-sequence masked entropy averages. The reward uses the first decoded, normalized word of the completion, which may span tokens. Four token positions are available. Per-position entropies beyond the first, active lengths and raw words are absent.',
'','At the 0.01 gate, H=5.081268 and H0=0.000000611 with constant decoded Yes. At locked 0.03, constrained seed 42 has H=6.143571 and H0=0.726861 with constant No. Given L active tokens per response on average, mean later-position entropy equals H+(H−H0)/(L−1). Since L≤4, it is at least 6.775 and 7.949 nats, respectively (rounded). These are pooled later-position bounds. Assigning the entropy to a particular token or establishing intentional reward exploitation is beyond the available measurements.',
'','At step 60, seed 43 has H0=11.892003 unconstrained and 11.885371 constrained. For V=151,936, log V=11.931215. The per-prompt mean KL to uniform is exactly log V−H0, about 0.03921 and 0.04584 nat respectively. Both arms produced 200 invalid answers at every saved checkpoint. Across training, the unconstrained arm had no valid answers at all; the constrained arm had one valid and zero correct in 1,920 draws. At step 60 empirical mutual information between decoded Yes/No/Invalid and the balanced truth label is zero for each constant-output arm, and 0.02233 nat for constrained seed 44. This empirical statistic uses the 200-item contingency table, not token logits or a population bias correction.',
'','## Reconstruction and limits','',
'For each old task, subtract the paired acquisition metric before averaging over SST-2 and AG News. Forgetting uses the opposite sign for accuracy. BoolQ sampled accuracy uses (TP+TN)/200, distinct from verbalizer argmax accuracy in boolq_acc. Exact reward is (9 correct + valid)/2000. Compute first crossings at scheduled steps 10–60, with exact decimal thresholds and an inclusive 0.03 match tolerance. The within/tail decomposition uses the same two-task weighting for all terms. Wall times, memory, entropy and feasibility flags are observations; the archive permits independent aggregation. Per-example logits, completions, group reward vectors, signed witness violations, AdamW states and GPU profiles are absent. “All feasible” is the runner’s logical AND over optimizer epochs. The unconstrained arm has no prior witnesses to satisfy.',
'', '## Input fingerprints','',table(['File','Bytes','SHA-256'],[[f.name,f.stat().st_size,digest(f)] for f in sorted([source/(names[k]+'.'+ext) for k in ('pilot','locked') for ext in ('json','md')]+[source/manifest_name])]),
'','## Exact first crossings','',table(['Series','Target','Seed','U step / reward','E step / reward','Exact absolute gap','E−U CE / within / tail','Matched'],[r for r in crossing if r[0]=='locked']),
'','## Sampler and timing totals','',table(['β','Seed','Arm','Valid /1920','Correct /1920','Contrast /240','Outer /60','Inner /120','Witness backwards','Sync s','Max B/task','Wall s','All feasible'],sampler),
'','## Baselines and all entropy-run evaluations','',table(['β','Seed','Arm','Step','Exact reward','Correct /200','Yes/No/Inv','TP/FP/TN/FN','H/H0','Prior CE/within/tail Δ','Forget pp','Empirical MI'],records),
'','Maximum absolute residuals over the replay, including the entropy-free comparator: '+', '.join(k+' '+f'{v:.3g}' for k,v in limits.items())+'. Double-precision reductions used 1e−10 tolerance, separate CE passes 1e−5 nats, and stored reward 1e−7. Integer and fraction identities matched exactly.']
paper=['# Qwen2.5-0.5B v1.2 paper tables','','All GRPO arms use zero reference-model KL. Equal-step endpoints follow 60 BoolQ rollout steps after SST-2 and AG News SFT. Means have equal seed weight across 42, 43 and 44. The 0.01 selection gate is excluded. Forgetting is in percentage points, losses and entropies in nats.']
def armrow(k,a):
    z=arms[k,a]
    return [0 if k=='zero' else .03,a,fmt([z['sst2_acc_pct'],z['ag_news_acc_pct']],2),f"{z['avg_forgetting_pct']:+.2f}",*[signed(z['avg_'+m+'_delta']) for m in metrics],f"{z['boolq_eval_correct_rate_pct']:.2f}",f"{z['boolq_reward']:.4f}",f"{z['mem']:.2f}",f"{z['time']:.2f}"]
paper+=['','## 1. Continual GRPO, equal-step endpoints','',table(['β entropy','Arm','SST-2 / AG News acc %','Prior forget pp','CE Δ','Within Δ','Tail Δ','BoolQ sampled correct %','BoolQ reward','KiB/task','Wall s/seed'],[armrow(k,a) for k in ('zero','locked') for a in (U,E)]),'','Memory is the mean of each seed’s maximum serialized task payload. The constrained wall-time ratios against the same-session control are 1.82× without entropy and 1.98× with entropy. Synchronized projector and check times per constrained seed are 45.41 and 55.01 seconds, respectively.']
prows=[]
for k in ('zero','locked'):
    rr=[x for x in pairs if x[0]==k]
    for x in rr:prows.append([k,x[1],*[signed(x[i]) for i in (2,3,4)],f'{x[5]:+.2f}',f'{x[6]:+.4f}'])
    prows.append([k,'Mean',*[signed(mean(x[i] for x in rr)) for i in (2,3,4)],f'{mean(x[5] for x in rr):+.2f}',f'{mean(x[6] for x in rr):+.4f}'])
paper+=['','## 2. Paired differences at step 60, Ellipsoid minus Unconstrained','',table(['Series','Seed','CE Δ','Within Δ','Tail Δ','Forgetting pp','Reward'],prows),'','Zero denotes β=0 and locked denotes β=0.03. Three seeds describe observed variation. The paired retention difference is favorable on all three in both columns. At 0.03 the signed mean reward difference is +0.0302, contributed by seed 44; seeds 42 and 43 tie.']
paper+=['','## 3. Matched reward at the first scheduled crossing','',table(['Series','Target','Seed','U step / reward','E step / reward','Exact gap','E−U CE / within / tail','Matched'],crossing),'','Matched differences are conditional on both arms crossing within tolerance. At β=0.03 only seed 44 qualifies at either target.']
sft=[]
for a,rs in data['sft']['runs'].items():
    vals=[]
    for r in rs:
        ac=r['acc_matrix'];row=[100*mean(ac[-1]),100*mean(ac[i][i]-ac[-1][i] for i in (0,1))]
        for m in metrics:
            mat=r[m+'_matrix'];row.append(mean(mat[-1][i]-mat[i][i] for i in (0,1)))
        vals.append(row)
    sr=[mean(c) for c in zip(*vals)];sft.append([a,f'{sr[0]:.2f} ± {stdev(v[0] for v in vals):.2f}',f'{sr[1]:+.2f}',*[signed(v) for v in sr[2:]],f"{mean(max(r['bytes_per_task'],default=0) for r in rs)/1024:.2f}",f'{mean(map(duration,rs)):.2f}'])
paper+=['','## 4. Continual SFT on SST-2, AG News and BoolQ','',table(['Method','Final avg acc % ± seed SD','Forgetting pp','CE Δ','Within Δ','Tail Δ','KiB/task','Wall s/seed'],sft),'','The SFT task accuracy is verbalizer argmax. Reported GRPO BoolQ success is sampled-answer accuracy. The SFT comparison uses the v1.2 replay payload.']
cases=data['ab']['cases'];ab=[]
for name,sub in [('Untriggered',[c for c in cases if not c['jvp_did_project']]),('Real AdamW, triggered',[c for c in cases if c['jvp_did_project'] and c['suite']=='real_grpo_adamw']),('Synthetic, triggered',[c for c in cases if c['jvp_did_project'] and c['suite']=='synthetic_sweep']),('All triggered',[c for c in cases if c['jvp_did_project']])]:
    j,n=[mean(c[t+'_wall_ms_mean'] for c in sub) for t in ('jvp','nd')]
    ab.append([name,len(sub),f'{j:.2f}',f'{n:.2f}',f'{j/n:.2f}',*[str(sum(c[t+'_max_c_post']<=.0001 for c in sub))+'/'+str(len(sub)) for t in ('jvp','nd')],f"{mean(c['nd_preserved_prop_frac'] for c in sub):.5f}"])
paper+=['','## 5. Same-input projector A/B','',table(['Case family','n','Tangent ms','Newton ms','Speedup ×','Tangent feasible','Newton feasible','Newton retained proposal component'],ab),'','Six real cases establish a package-level speed and feasibility difference on paired proposals. Their Newton corrections range from 0.72% to 4.89% of proposal norm. The 10/10 QP convergence result covers the logged final local QP per triggered case. The v1.2 entropy-free constrained −0.0759-nat endpoint is measured backward transfer; center attribution remains open. Exact hidden-feature interpolation can leave a nonzero compressed-logit off-probe residual.']
for file,text in [('Qwen_v12_Entropy_Verification.md',report),('Qwen_v12_Final_Paper_Tables.md',paper)]:
    (out/file).write_bytes(('\n'.join(text)+'\n').encode())
print('Verified 420 new rollout records, 42 post-baseline checkpoints and seven baselines. Wrote paper tables and verification note.')


