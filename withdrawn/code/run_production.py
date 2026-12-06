"""
run_production_v2.py
====================
RTX 3090 생산 실행 스크립트 — SIGMA-μOR-SBI v2 (θ_cell 재보정판)

변경사항 요약 (v2 대비 v1):
  1. θ_cell 재보정: k_p=0.010→0.015, k_e=0.002→0.003 (Tol_72h 범위 확장)
  2. 데이터셋: ChEMBL+Gillis(80개) → Schmid2017+Gillis(19개)
     enkephalin/herkinorin 제거 → V2 rho 개선 기대
  3. abc_sampler.py: τ_init 공식 동일 유지, 모델 한계 주석 추가
  4. NAMED_CPDS에 SR-17018, SR series 추가

사용법:
  python run_production_v2.py

진행상황 모니터링:
  subprocess.Popen으로 stdout 스트리밍 → Jupyter에서 실행 권장
"""

import subprocess, sys, os, time

# ── 경로 설정 ──────────────────────────────────────────────────────────────
CELL_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(CELL_DIR, "outputs_v2")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 실행 명령 ──────────────────────────────────────────────────────────────
cmd = [
    sys.executable, "-u",
    os.path.join(CELL_DIR, "analysis_main.py"),
    "--mode", "A",
    "--n_prior", "1500",
    "--out", OUT_DIR,
    # "--quick"  # 빠른 테스트 시 uncomment
]

print(f"Command: {' '.join(cmd)}")
print(f"Output dir: {OUT_DIR}")
print("=" * 60)

# ── subprocess 스트리밍 (Ku 지시: 진행상황 시각화) ────────────────────────
proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    cwd=CELL_DIR,
)

last_status_t = time.time()
STATUS_INTERVAL = 30  # 30초마다 파일 현황

for line in proc.stdout:
    print(line, end="", flush=True)

    # 30초마다 outputs_v2 현황 출력
    now = time.time()
    if now - last_status_t > STATUS_INTERVAL:
        last_status_t = now
        try:
            files = os.listdir(OUT_DIR)
            pngs = [f for f in files if f.endswith(".png")]
            csvs = [f for f in files if f.endswith(".csv")]
            jsons= [f for f in files if f.endswith(".json")]
            sizes = {f: os.path.getsize(os.path.join(OUT_DIR, f))//1024
                     for f in files}
            print(f"\n[STATUS {time.strftime('%H:%M:%S')}] "
                  f"PNG:{len(pngs)}, CSV:{len(csvs)}, JSON:{len(jsons)} | "
                  f"파일: {list(sizes.items())}\n", flush=True)
        except Exception:
            pass

proc.wait()
print(f"\n[완료] exit code={proc.returncode}")

# ── 최종 파일 목록 ──────────────────────────────────────────────────────────
print(f"\n[outputs_v2 최종 파일]")
for f in sorted(os.listdir(OUT_DIR)):
    sz = os.path.getsize(os.path.join(OUT_DIR, f)) // 1024
    print(f"  {f:35s}  {sz:6d} KB")
