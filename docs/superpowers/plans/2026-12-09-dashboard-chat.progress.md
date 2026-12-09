# SDD ledger — plan: D:/seoul-apt-pipeline/docs/superpowers/plans/2026-12-09-dashboard-chat.md
Ruling: 로컬 폴더가 git이 아님 — 진행 기록은 이 파일, 커밋은 Task 7에서 클론으로 한 번 — 중간 되돌리기는 파일 단위만
Pre-flight: T4는 T1~T3 엔드포인트(/policies, /percentiles, /policy_window)를 HTTP로 씀; T5는 T4 ask/make_tools; T6은 T1~T3 service 함수; T7은 T4·T6 — 충돌 없음
Task 1: Ruling: 시행일 3건 수정(12·16→2019-12-17, 6·27→2025-06-28, 10·15 대출→2025-10-16), 월은 그대로라 분석 결과 불변 — 공식 발표·당시 보도로 확인 — 틀리면 대시보드 날짜 표기만 어긋남
Task 1: Ruling: 엔드포인트 테스트용 tests/test_api.py 추가, requirements-test.txt에 fastapi·httpx 추가(없으면 importorskip) — 계획은 service 테스트만 있었지만 404/422를 실제로 확인하려고 — CI 설치 시간 조금 늘어남
Task 1: complete (tests: pytest tests → 36 passed)
Task 2: Ruling: percentiles에 today_ym 인자와 start_ym·end_ym·unit 키 추가, 연 단위는 진행 중인 달 제외 — '1~10월 기준'을 말하려면 실제 쓴 달이 필요하고 테스트가 날짜에 묶이지 않게 — 키가 늘었을 뿐 기존 계약은 그대로
Task 2: Ruling: 단지 평균 계산을 db.to_complexes()로 빼서 range_complexes와 같이 씀 — 같은 규칙을 두 번 쓰지 않으려고 — 없음(기존 테스트 통과)
Task 2: complete (tests: pytest tests → 40 passed)
Task 3: Ruling: policy_window 결과에 '중위가격' 줄·units·overlapping 추가 — 질문에 자주 나올 값이고 단위가 있어야 숫자 검증 규칙(×100 환산)이 맞음 — 키가 늘었을 뿐
Task 3: Ruling: '완성된 달'을 신고 기한 30일 반영해 today-2개월(last_complete_month)로 정의, percentiles에 적용. policy_window는 스펙 표대로 대시보드 규칙(진행 중인 달만 제외) 유지 — 스펙 5-5 2번(현재 2026-10)과 표(대시보드와 같은 규칙)를 각각 따름 — 정책 창 끝이 최근 달에 닿는 대책이 생기면 두 기준이 어긋날 수 있음(현재 대책들은 해당 없음)
Task 3: complete (tests: pytest tests → 44 passed; 실제 API로 /policies, /percentiles/서울/2026(1~10월), /policy_window 확인)
Task 4: Ruling: 지역 이름은 API 404를 기다리지 않고 도구 안에서 먼저 바로잡음('강남'→강남구, '서울시'→서울, 여러 후보면 부르지 않고 안내) — API는 잘못된 이름에 422를 주고, 한 번 덜 부르는 게 싸고 빠름 — 별칭 목록 밖 표기는 후보 안내로 떨어짐
Task 4: Ruling: 기준 정보(마지막 완성 달·해)는 첫 사용자 메시지 앞이 아니라 시스템 프롬프트 두 번째 블록으로 — Messages API에 대화 중 시스템 메시지가 없고, 한 달에 한 번만 바뀌어 캐시 손해가 작음 — 없음
Task 4: Ruling: 대화 기록은 질문·답 텍스트만 넘김(도구 결과·thinking 블록 제외) — 이어지는 질문은 다시 조회하면 되고 토큰이 적게 듦 — "그 값의 2배는?" 같은 질문에 다시 조회가 필요
Task 4: Ruling: 계획에 없던 fallbacks="default"+server-side-fallback-2026-07-01 베타, 자동 캐시(cache_control), usage 합계, MAX_STEPS=8 추가 — Opus 5.5 권장 기본값과 Task 7 비용 측정용 — 베타 파라미터가 바뀌면 400
Task 4: complete (tests: pytest tests → 51 passed)
Task 5: 진행 중 — 탭·chat_view·compose 환경변수·이미지 재빌드 완료, 키 없을 때 안내와 대시보드 탭 정상 확인(브라우저). 실제 질문 4개 확인과 docs/chat_demo.png는 ANTHROPIC_API_KEY 필요 → 사용자 대기
Task 5: Ruling: 계획의 '탭 하나 추가'를 위해 기존 본문을 '분포 대시보드' 탭으로 감쌈(들여쓰기만), 질문하기 탭을 먼저 그림 — 자치구 화면이 st.stop()으로 끝나 뒤에 두면 채팅이 안 그려짐 — 질문 처리 중엔 대시보드 탭이 늦게 그려짐
Task 6: Ruling: 정답은 service 직접 호출이 아니라 실행 중인 API(HTTP)로 계산 — 스펙 5-4가 "같은 API를 직접 불러"이고 윈도우에서 바로 돌릴 수 있음 — API가 꺼져 있으면 만들 수 없음
Task 6: Ruling: 채점 허용치 = max(상대 0.5%, 표시 자릿수 반올림), 부호 무시(‘35.6만원 낮아졌다’), 연산은 답에 함께 적은 값끼리만(스펙 5-5 4번 그대로), 비율끼리 %p 차이 허용 — 스펙의 '표시 정밀도 안에서' — 0.3처럼 크게 반올림한 값도 정답이 됨
Task 6: Ruling: 범위 밖 문항의 tools_ok는 '도구를 부르지 않음'으로 봄 — 프롬프트 규칙("조회는 하지 않습니다") — 없는 기간을 확인차 조회하면 감점
Task 6: complete (tests: pytest tests → 59 passed; questions.jsonl 50줄 15/15/10/10, 정답 5개를 README 표와 대조 일치)
Task 7: 진행 중 — run_eval.py 작성(이미 답한 문항 건너뛰기, scores.csv·summary.md, 비용 추정 $4/$20 per MTok), 테스트 포함 61 passed. 실제 호출은 ANTHROPIC_API_KEY와 사용자 비용 승인 대기
Task 7: Ruling: run_eval은 키를 환경변수 → 프로젝트 .env → ant 로그인 순으로 찾음 — 대시보드 컨테이너와 같은 .env 한 곳에 키를 두려고 — .env 형식이 KEY=VALUE가 아니면 못 읽음
변경: Ruling: 사용자 결정으로 답 모델을 Claude → 로컬 qwen3.5:4b(Ollama, Docker GPU)로 바꿈. Claude 경로는 남김 — 키·결제 없이 진행 — 로컬 4B 모델은 숫자 지어내기·도구 실수가 늘 수 있음(평가로 측정)
Task 5: Ruling: ollama 서비스는 Compose 프로필 llm으로 분리(NVIDIA GPU·Container Toolkit 필요), 사용자 .env에 COMPOSE_PROFILES=llm — GPU 없는 PC에서도 나머지는 그대로 뜨게 — 틀리면 README 실행법 한 줄이 더 필요할 뿐
Task 5: Ruling: ask_ollama는 Ollama /api/chat 직접 호출(temperature 0, num_ctx 8192, think 기본 꺼짐·OLLAMA_THINK=1로 켬). Claude와 같은 @beta_tool 6개를 to_dict()로 변환해 재사용, 반환 형식 동일 — 6GB GPU에서 속도 우선, SDK 추가 의존성 없음 — 생각 끄면 정확도가 낮을 수 있음(평가로 비교 가능)
Task 5: Ruling: 질문하기 탭은 로컬 모델이 기본, ANTHROPIC_API_KEY가 있을 때만 Claude 선택 버튼이 보임(assistant.backends) — 키 없이도 탭이 동작 — 없음
Task 7: Ruling: run_eval 기본 --backend ollama(비용 0, 요약에 '비용 없음'), 결과 폴더 results/<모델 이름>, 토큰 열 추가 — Claude 결과와 나란히 비교하려고 — 없음
Task 7: Ruling: 채점기 거절 표현에 '할 수 없'·'하기 어렵' 추가 — 로컬 시험에서 '전망을 할 수 없습니다'라는 분명한 거절을 놓침(모델과 무관한 채점 버그, 숫자 0개 조건은 그대로) — 숫자 없는 비거절 답을 거절로 셀 수 있음(과잉 거절 지표에 반영됨)
Task 7: Ruling: 채점기 보정 3건 추가 — '근거:'가 같은 줄에 있어도 그 뒤를 뺌, 연산은 답의 반올림 값이 아니라 그 값이 가리키는 도구 값으로, '1 만 3,168 만원' 읽기, 거절 표현 '포함되지 않'·'제공하지 않'. 계산 근거 두 값을 안 적은 %·차이(C03·C04·C12)는 설계 규칙대로 계속 '지어낸 숫자' — 로컬 전체 실행에서 모델과 무관한 채점 오류 5건 확인(보정 전 74%/20% → 후 78%/16%, 둘 다 README에 적음) — 채점이 다소 너그러워질 수 있음
Task 5: Ruling: 로컬 모델 답이 도구 0번인데 숫자를 쓰면 한 번 되돌려 보내고(NUDGE_TEXT), 또 그러면 UNGROUNDED_TEXT로 가림. Claude 경로에는 넣지 않음 — 대시보드 이어지는 질문에서 조회 0번인데 '근거: get_percentiles(...)'와 틀린 숫자가 실제로 나옴. 평가 50문항 중 도구 없이 답한 9건도 같은 원인 — 연도만 적은 정상 거절도 한 번 되돌아감(느려질 뿐 숫자는 안 나옴)
Task 5: Ruling: 새 질문·답을 대화 영역 컨테이너에 그려 입력창 위에 붙임 — 탭 안에서는 chat_input이 아래에 고정되지 않아 새 답이 입력창 밑에 보였음 — 없음
Task 5: Ruling: 숫자 가드 2판 — 숫자 글자 대신 채점과 같은 숫자 읽기 규칙(src/apt_pipeline/numbers.py로 옮겨 공유)으로 판단. 1판(숫자 글자만 봄)은 지어낸 숫자 16%→11%·과잉 거절 10%→0%였지만 연도·'25개 구'를 적은 정상 거절까지 가려 거절률 80%→50% — 1판 결과는 버리고 2판으로 다시 잼 — 규칙이 빼는 표현(연도·순위 등)만으로 된 지어낸 답은 못 막음
Task 7: Ruling: 로컬 모델은 temperature 0이어도 실행마다 답이 달라짐(가드가 안 건드린 45문항 중 11개 답이 다르고 1개는 정답 여부가 바뀜, Ollama 프롬프트 캐시 재사용 등) → 실행 한 번끼리 비교(78% 대 72%)는 잡음. 가드 효과는 같은 실행 안에서 '되돌려 보내기 전 첫 답'과 최종 답을 함께 채점해 짝지어 비교하고, 50문항을 3번 돌려 평균(최소~최대)으로 적음 (run_eval --runs 3, multi_run_md) — 실행 사이 흔들림까지 보이게 — 3번으로도 범위가 넓을 수 있음
Task 7: Ruling: 같은 순서로 연달아 3번 돌리니 답이 글자까지 같았음(어제 단일 실행과도 같음). 반면 가드 전 실행과는 첫 답 12개가 다름 — 앞 요청(가드의 추가 요청 포함)이 바뀌면 Ollama KV 캐시 재사용 경로가 바뀌어 다음 답이 달라지는 것. 그래서 1번째 실행은 원래 순서, 2·3번째는 문항 순서를 섞어(seed=k) 흔들림을 잼 — 같은 순서 반복은 범위 0으로 보여 오해를 줌 — 섞은 순서 2번으로는 범위를 작게 잡을 수 있음
Task 7: Ruling (정정): 바로 위 두 Ruling의 'Ollama KV 캐시 재사용 때문' 설명은 틀림. 문항 순서를 섞은 2·3번째 실행도 1번째와 답이 글자까지 같았고, 다른 요청으로 캐시를 바꾼 뒤 L07을 다시 물어도 같았음. 모델은 22:50에 한 번만 올라갔는데 가드 전 실행(22:5x~23:02)과만 첫 답 12개가 다름 — 원인은 못 찾음, README에도 그렇게 적음. 평가 방법(같은 실행 안 첫 답/최종 답 짝 비교 + 순서 섞은 3번)은 원인과 상관없이 유지 — 원인을 모르니 다른 날·다른 로드에서 결과가 달라질 수 있음
Task 7: Ruling: .env.example의 COMPOSE_PROFILES=llm은 주석으로 둠(사용자 .env는 켜 둠) — GPU 없는 사람이 예시를 그대로 복사하면 compose up이 nvidia 드라이버 오류로 실패 — 없음
Final review: self-review (이 세션은 사용자 요청 없이 서브에이전트를 띄우지 않음) — 사용자에게 알리고 원하면 새 검토자로 다시 봄
2026-12-10: Ruling: 단순 조회 개선 — 조회 가능 기간 명시 + '도구 먼저' 지시 + 조회 0번 '데이터 없음' 1회 되돌림(범위 밖 연도면 제외). R02 회귀로 거절 판단을 도구보다 앞에 둠. 점 날짜(2024.10) 채점·가드 버그 수정 — 비용: 50문항 지어낸 숫자 9→15%(비교 문항 흔들림)
2026-12-10: Ruling: 고칠 때 본 50문항 대신 새 단순 조회 15문항(questions_holdout.jsonl)으로 효과 확인 — 고치기 전 40% → 후 87%. R10 거절 표현 누락은 채점기 안 고치고 README에 적음(같은 문항에 계속 맞추는 걸 피하려고)
