#!/usr/bin/env python3
"""가설 C 분모 감사 — 자극쌍 순수성 규칙 (계획서 v0.2 §3-C)

방향 단위 동결 규칙:
  - 소스 = 자극쌍. 단 두 접점이 모두 ch_select에 있고 SOZ 라벨이 동일한 '순수' 쌍만 인정
  - 혼합(SOZ+비SOZ) / 무라벨 자극쌍은 소스에서 제외
  - 전극 i가 소스 측정 가능 = i를 포함하고 i의 라벨과 일치하는 순수 자극쌍이 1개 이상 존재
  - C 대상 쌍 (i,j): SC=1 & 정확히 한쪽 SOZ & 양쪽 모두 소스 측정 가능
  - 대조 쌍: SC=1 & 양쪽 비SOZ & 양쪽 모두 소스 측정 가능

사전 등록 STOP: 대상>=10 & 대조>=10 인 환자 < 6명이면 C NO-GO.
블라인딩: EC 값은 사용하지 않는다 (분모만 센다).
"""
import os
import numpy as np, scipy.io as sio, csv, glob

B = os.environ.get("STREEF_ROOT", "../07.STReEF")
SUBJECTS = ['01','02','03','04','05','06','07','08','10','11','12']  # 09,13 = SOZ 미확정, 제외

print(f"{'sub':>3} | {'자극쌍':>5} {'순수':>4} {'혼합':>4} {'무라벨':>6} | {'1-SOZ':>6} {'대조':>6} | 기여")
ok = 0; tot = 0
for s in SUBJECTS:
    sub = f'sub-STREEF{s}'
    ec = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Effective_Connectivity.mat', squeeze_me=True)
    sc = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Structural_Connectivity.mat', squeeze_me=True)
    ch = [str(c).strip() for c in ec['ch_select']]; idx = {c: i for i, c in enumerate(ch)}
    soz = np.asarray(ec['soz_select']).astype(bool)
    SC = np.asarray(sc['SC_matrix']).astype(int)

    pairs = set()
    for ev in sorted(glob.glob(f'{B}/{sub}/ses-1/ieeg/*_events.tsv')):
        for r in csv.DictReader(open(ev), delimiter='\t'):
            if r['trial_type'] == 'electrical_stimulation' and r.get('electrical_stimulation_site', 'n/a') not in ('n/a', ''):
                pairs.add(tuple(sorted(x.strip() for x in r['electrical_stimulation_site'].split('-'))))

    pure = set(); mixed = 0; nolabel = 0
    src_ok = np.zeros(len(ch), bool)
    for a, b in pairs:
        if a in idx and b in idx:
            if soz[idx[a]] == soz[idx[b]]:
                pure.add((a, b)); src_ok[idx[a]] = True; src_ok[idx[b]] = True
            else:
                mixed += 1
        else:
            nolabel += 1

    n = len(ch); iu = np.triu_indices(n, 1)
    sc1 = SC[iu] == 1
    nsoz = soz[iu[0]].astype(int) + soz[iu[1]].astype(int)
    meas = src_ok[iu[0]] & src_ok[iu[1]]
    one = int((sc1 & meas & (nsoz == 1)).sum())
    ctrl = int((sc1 & meas & (nsoz == 0)).sum())
    contrib = one >= 10 and ctrl >= 10
    ok += contrib; tot += one
    print(f"{s:>3} | {len(pairs):>5} {len(pure):>4} {mixed:>4} {nolabel:>6} | {one:>6} {ctrl:>6} | {'O' if contrib else 'X'}")

print(f"\n>> 기여 환자 {ok}/{len(SUBJECTS)}  (STOP: <6이면 NO-GO)  | 1-SOZ 쌍 총 {tot}")
print(f">> 판정: 가설 C {'GO' if ok >= 6 else 'NO-GO'}")
