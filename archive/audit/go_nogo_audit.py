#!/usr/bin/env python3
"""STReEF Fatal Dependency Audit (GO/NO-GO) — 2026-08-14
사전 등록 STOP 규칙 (숫자 확인 전에 고정):
  - 가설 A NO-GO: SC=1 & SOZ관여 쌍 >0 AND SC=1 & 비SOZ 쌍 >0 인 환자 < 8명
  - 가설 B NO-GO: 반복 자극 쌍(방향별 >=5 trial) 비율 < 70%
블라인딩: EC×SOZ 교차표(가설 A의 결과)는 계산하지 않는다.
"""
import os
import numpy as np, scipy.io as sio, csv, glob
from collections import Counter

B = os.environ.get("STREEF_ROOT", "../07.STReEF")
AGES = {'01':15,'02':27,'03':37,'04':44,'05':17,'06':45,'07':50,'08':50,'09':25,'10':16,'11':17,'12':14,'13':10}
PED = {s for s,a in AGES.items() if a < 18}

rows = []
agg_dir_trials = Counter()   # trial count per directional site
agg_unord_trials = Counter() # trial count per unordered pair
qmax_all = 0.0
mat_pair_info = []

for s in [f'{i:02d}' for i in range(1,14)]:
    sub = f'sub-STREEF{s}'
    ec = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Effective_Connectivity.mat', squeeze_me=True)
    sc = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Structural_Connectivity.mat', squeeze_me=True)
    ch_sel = [str(c).strip() for c in ec['ch_select']]
    soz = np.asarray(ec['soz_select']).astype(bool)
    SC = np.asarray(sc['SC_matrix']).astype(int)
    n = len(ch_sel)
    assert SC.shape == (n, n), f'{sub}: SC shape {SC.shape} != {n}'

    # ---- check 2: 가설 A 분모 (SC=1 쌍의 SOZ관여/비관여 분해) ----
    iu = np.triu_indices(n, 1)
    sc1 = SC[iu] == 1
    inv = soz[iu[0]] | soz[iu[1]]
    sc1_soz = int((sc1 & inv).sum())
    sc1_non = int((sc1 & ~inv).sum())

    # ---- check 1: SOZ 생존 ----
    E = list(csv.DictReader(open(glob.glob(f'{B}/{sub}/ses-1/ieeg/*_electrodes.tsv')[0]), delimiter='\t'))
    soz_tsv = sum(r.get('soz') == 'yes' for r in E)
    soz_surv = int(soz.sum())
    sil = {r['name'].strip() for r in E if r.get('silicon') == 'yes'}

    # ---- check 3: 채널 매핑 복원성 ----
    chf = sorted(glob.glob(f'{B}/{sub}/ses-1/ieeg/*_channels.tsv'))[0]
    C = list(csv.DictReader(open(chf), delimiter='\t'))
    tsv_names = {r['name'].strip() for r in C}
    pred_rule = {r['name'].strip() for r in C
                 if r['type'] in ('ECOG', 'SEEG') and r.get('status') == 'good'} - sil
    sel_set = set(ch_sel)
    in_tsv = len(sel_set - tsv_names) == 0
    miss = sorted(pred_rule - sel_set)
    extra = sorted(sel_set - pred_rule)

    # ---- check 4: trial 반복 분포 + check 5: 양자화 ----
    dir_sites = Counter(); unord = Counter(); qmax = 0.0; n_na_site = 0
    for ev in sorted(glob.glob(f'{B}/{sub}/ses-1/ieeg/*_events.tsv')):
        for r in csv.DictReader(open(ev), delimiter='\t'):
            if r['trial_type'] != 'electrical_stimulation':
                continue
            site = r.get('electrical_stimulation_site', 'n/a')
            if site in ('n/a', ''):
                n_na_site += 1
                continue
            dir_sites[site] += 1
            unord[tuple(sorted(site.split('-')))] += 1
            try:
                q = abs(float(r['onset']) * 2048 - float(r['sample_start']))
                qmax = max(qmax, q)
            except ValueError:
                pass
    qmax_all = max(qmax_all, qmax)
    agg_dir_trials.update(Counter(dir_sites.values()))
    agg_unord_trials.update(Counter(unord.values()))
    n_dir = len(dir_sites)
    n_unord = len(unord)
    dir_ge5 = sum(1 for v in dir_sites.values() if v >= 5)
    unord_ge10 = sum(1 for v in unord.values() if v >= 10)
    bidir = sum(1 for (a, b) in unord
                if dir_sites.get(f'{a}-{b}', 0) > 0 and dir_sites.get(f'{b}-{a}', 0) > 0)

    # ---- N1sChecked 커버리지 (검증 1부의 분모) ----
    mat_pairs = 0; checked_frac = []
    for nf in sorted(glob.glob(f'{B}/derivatives/{sub}/*N1sChecked.mat')):
        m = sio.loadmat(nf, squeeze_me=True)
        cc = np.atleast_2d(m['cc_stimchans'])
        mat_pairs += cc.shape[0]
        chk = np.asarray(m['checked'])
        checked_frac.append(float(chk.mean()))
    mat_pair_info.append((s, mat_pairs, n_unord, round(float(np.mean(checked_frac)), 3)))

    rows.append(dict(s=s, age=AGES[s], ped=s in PED, n_sel=n,
                     soz_tsv=soz_tsv, soz_surv=soz_surv,
                     sc1=int(sc1.sum()), sc1_soz=sc1_soz, sc1_non=sc1_non,
                     map_ok=in_tsv, n_miss=len(miss), n_extra=len(extra),
                     miss=miss[:6], extra=extra[:6],
                     n_dir=n_dir, n_unord=n_unord, dir_ge5=dir_ge5,
                     unord_ge10=unord_ge10, bidir=bidir, n_na=n_na_site, qmax=qmax))

# ================= 출력 =================
print('=' * 100)
print('CHECK 1+2 | SOZ 생존 & 가설 A 분모  (EC 교차표는 블라인딩 — 미계산)')
print('=' * 100)
hdr = f"{'sub':>3} {'age':>3} {'ped':>3} {'n_sel':>5} | {'soz_tsv':>7} {'soz_surv':>8} | {'SC=1':>5} {'SC1&SOZ':>7} {'SC1&non':>7} | A기여"
print(hdr)
a_ok = []
for r in rows:
    ok = r['soz_surv'] > 0 and r['sc1_soz'] > 0 and r['sc1_non'] > 0
    a_ok.append(ok)
    print(f"{r['s']:>3} {r['age']:>3} {'Y' if r['ped'] else '':>3} {r['n_sel']:>5} | "
          f"{r['soz_tsv']:>7} {r['soz_surv']:>8} | {r['sc1']:>5} {r['sc1_soz']:>7} {r['sc1_non']:>7} | {'O' if ok else 'X'}")
nA = sum(a_ok)
nA_ped = sum(1 for r, ok in zip(rows, a_ok) if ok and r['ped'])
print(f"\n>> 가설 A 기여 가능 환자: {nA}/13  (사전 STOP: <8이면 NO-GO)  | 소아 기여: {nA_ped}/6")

print('\n' + '=' * 100)
print('CHECK 3 | 채널 매핑 복원성  (규칙: type∈{ECOG,SEEG} & status=good & silicon≠yes → ch_select?)')
print('=' * 100)
for r in rows:
    flag = 'OK' if (r['map_ok'] and r['n_miss'] == 0 and r['n_extra'] == 0) else 'MISMATCH'
    detail = ''
    if flag != 'OK':
        detail = f"  miss(예:{','.join(r['miss'])}) extra(예:{','.join(r['extra'])})"
    print(f"sub-{r['s']}: ch_select⊆channels.tsv={r['map_ok']}  규칙대비 miss={r['n_miss']} extra={r['n_extra']}  [{flag}]{detail}")

print('\n' + '=' * 100)
print('CHECK 4 | trial 반복 분포 (가설 B 분모)')
print('=' * 100)
print(f"{'sub':>3} | {'방향쌍':>6} {'>=5tr':>6} {'비율':>6} | {'무방향쌍':>8} {'>=10tr':>6} {'양방향자극':>8} | site=n/a")
tot_dir = tot_dir5 = 0
for r in rows:
    pct = r['dir_ge5'] / r['n_dir'] * 100 if r['n_dir'] else 0
    tot_dir += r['n_dir']; tot_dir5 += r['dir_ge5']
    print(f"{r['s']:>3} | {r['n_dir']:>6} {r['dir_ge5']:>6} {pct:>5.0f}% | {r['n_unord']:>8} {r['unord_ge10']:>6} {r['bidir']:>8} | {r['n_na']}")
pctB = tot_dir5 / tot_dir * 100
print(f"\n방향쌍 trial 수 분포(전체): {dict(sorted(agg_dir_trials.items()))}")
print(f"무방향쌍 trial 수 분포(전체): {dict(sorted(agg_unord_trials.items()))}")
print(f">> 가설 B: >=5 trial 방향쌍 = {tot_dir5}/{tot_dir} = {pctB:.1f}%  (사전 STOP: <70%면 NO-GO)")

print('\n' + '=' * 100)
print('CHECK 5 | 타임스탬프 양자화: max |onset*2048 - sample_start| = %.6f sample' % qmax_all)
print('=' * 100)

print('\nN1sChecked 커버리지 (mat 자극쌍 수 vs events 무방향쌍 수, checked 비율)')
for s, mp, nu, cf in mat_pair_info:
    print(f"  sub-{s}: mat={mp}  events_unord={nu}  checked_frac={cf}")

print('\n===== 판정 =====')
print(f"가설 A: {'GO' if nA >= 8 else 'NO-GO'}  ({nA}/13, 기준 >=8)")
print(f"가설 B: {'GO' if pctB >= 70 else 'NO-GO'}  ({pctB:.1f}%, 기준 >=70%)")
