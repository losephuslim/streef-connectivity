#!/usr/bin/env python3
"""PDA-1 (결정 D-001) 재감사 — 가설 A의 대비를 '경계쌍 vs 0-SOZ'로 변경한 뒤 분모 재확인.

변경 전: SOZ 관여 = 한쪽이라도 SOZ (OR)
변경 후: 경계쌍 = 정확히 한쪽만 SOZ / SOZ-SOZ 쌍은 별도 범주(기술 보고)
사전 등록 STOP: 경계쌍>0 & 0-SOZ>0 인 환자 < 8명이면 A NO-GO.
블라인딩: EC 값 미사용.
"""
import os
import numpy as np, scipy.io as sio

B = os.environ.get("STREEF_ROOT", "../07.STReEF")
SUBJECTS = ['01','02','03','04','05','06','07','08','10','11','12']

print(f"{'sub':>3} | {'SC=1':>5} {'경계(1-SOZ)':>11} {'SOZ-SOZ':>7} {'0-SOZ':>6} | 기여")
ok = 0
for s in SUBJECTS:
    sub = f'sub-STREEF{s}'
    ec = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Effective_Connectivity.mat', squeeze_me=True)
    sc = sio.loadmat(f'{B}/derivatives/{sub}/{sub}_ses-1_Structural_Connectivity.mat', squeeze_me=True)
    soz = np.asarray(ec['soz_select']).astype(bool)
    SC = np.asarray(sc['SC_matrix']).astype(int)
    n = len(soz); iu = np.triu_indices(n, 1)
    sc1 = SC[iu] == 1
    ns = soz[iu[0]].astype(int) + soz[iu[1]].astype(int)
    one = int((sc1 & (ns == 1)).sum()); two = int((sc1 & (ns == 2)).sum()); zero = int((sc1 & (ns == 0)).sum())
    c = one > 0 and zero > 0; ok += c
    print(f"{s:>3} | {int(sc1.sum()):>5} {one:>11} {two:>7} {zero:>6} | {'O' if c else 'X'}")
print(f"\n>> 기여 환자 {ok}/{len(SUBJECTS)}  (STOP: <8이면 NO-GO) → {'GO 유지' if ok >= 8 else 'NO-GO'}")
