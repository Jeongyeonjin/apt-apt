# SDD ledger — plan: docs/superpowers/plans/2026-12-10-tail-story.md
Setup: Ruling: 작업 폴더가 git 저장소가 아니라 sdd 스크립트(task-start/done) 대신 이 파일을 ledger로 쓰고, 커밋은 Task 5에서 클론에 한 번에 — 기존 작업 방식과 같음 — 틀리면 태스크별 커밋 범위가 안 남음
Pre-flight: Task 2 ← Task 1 함수 시그니처 일치 / Task 3·4 ← Task 2 yearly.csv 열 이름 일치, 충돌 없음
Task 1: complete (tests: pytest tests/test_tail_story.py → 11 passed)
Task 2: Ruling: 부트스트랩 시드를 해마다 year로 (계획은 시드 0) — 같은 시드면 해마다 뽑는 위치가 겹쳐 연도 차이 구간이 좁게 나올 수 있음 — 틀려도 구간 폭 조금 차이
Task 2: Ruling: top_gs.csv(강남·서초 꼭대기 단지 5개, 2017·2021·2025) 추가 — README 단지 이름을 재현 가능하게 — 파일 하나 늘어남
Task 2: Ruling: 그림 D는 위아래 2단(같은 x축), 대책 이름은 위 칸에만 — 두 칸 다 쓰면 겹침 — 아래 칸 선 이름은 위 칸 보고 읽어야 함
Task 2: 대책 4개 확인: 11·3·8·2·7·10은 korea.kr 브리핑, 9·13은 데일리안 보도로 내용·날짜 확인, 설계 문서 문구와 같음
Task 2: Ruling: body_tail_plot.py의 tail_trend()와 analysis/body_tail_split/tail_trend.{csv,png}는 남김 (계획은 삭제) — paper/make_figures.py가 tail_trend.csv를 읽음, README 그림 docs/tail_ratio_trend.png만 지움 — 틀리면 옛 OLS α 계산 코드가 저장소에 남음(README엔 안 나옴)
Task 2: complete (재실행 결과 yearly.csv 동일, pytest tests → 101 passed)
Task 3: complete (README 위쪽 요약·핵심 표 새 지표로)
Task 4: Ruling: README 그림·스크립트 링크 파일 존재 테스트(test_readme_local_files_exist) 추가 — 지운 tail_ratio_trend.png 같은 깨진 그림을 잡음 — 테스트 수 101 → 102
Task 4: complete (README 본문 '분포 모양' 1~6, '선행연구 가설 검정' 재구성, pytest tests → 102 passed)
Final review: self-review (하네스 규칙상 사용자가 요청하지 않으면 서브에이전트를 띄우지 않음) — Review Focus 5개 모두 테스트로 확인, 실제 데이터에 구 매핑 안 된 단지 0개
Final: minor (deferred): cohort_index는 기준 연도에 해당 구 단지가 없으면 KeyError (실데이터엔 없음)
Final: minor (deferred): yearly_table은 강남·서초 단지가 0개인 해가 있으면 lognormal_excess가 실패 (실데이터엔 없음)
