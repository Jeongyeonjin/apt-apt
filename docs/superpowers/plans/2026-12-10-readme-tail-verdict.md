# README 꼬리 결론 통일 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** README의 꼬리(상위 5%) 결론을 요약표 하나로 맞추고, 핵심 결과가 power-law를 믿는 것처럼 읽히지 않게 고친다.

**Architecture:** 코드 변경 없음. README 문장·표만 고치고, 내부 링크(#앵커)가 깨지지 않는지와 분위 표기(95~99.7)가 남지 않았는지를 테스트로 묶는다.

**Tech Stack:** Markdown, pytest

**Spec:** docs/superpowers/specs/2026-12-10-readme-tail-verdict-design.md

## Global Constraints
- 숫자는 README에 이미 있는 값만 쓴다. 분석 다시 안 돌림
- 대시보드·API·파이프라인은 안 건드림 (대시보드는 다음 단계, 별도)
- 말투: 급하게 쓴 회사원 말투, 너무 매끄럽지 않게 (메모리 human-writing-style)
- 구간 표기는 위에서 센다: "상위 5%~0.3%" (맨 위 0.3%는 뺌)

## Review Focus
- 제목을 바꾸면 그 앵커를 쓰는 링크가 깨짐 → Task 1 테스트가 잡음
- 폴더 구조 목록(코드 주석 성격)의 `95~99.7%`도 표기 통일 대상 → Task 1 테스트가 잡음
- 요약표 숫자가 본문과 어긋남 → Task 2 Step 3에서 줄마다 본문 행 번호와 대조
- '두 시장' 표현이 남아 결론과 부딪힘 → Task 2 Step 3에서 grep
- 세 가지 시장 머리 인용문을 지우면 그 절만 읽는 사람이 맥락을 잃음 → 첫 줄 안내로 대신

---

### Task 1: README 검사 테스트

**Files:**
- Create: `tests/test_readme.py`

- [ ] **Step 1: 테스트 작성**
  - `test_readme_internal_links_resolve`: README의 `](#앵커)`가 모두 제목 slug 중 하나와 같다.
    slug = 제목에서 마크다운 링크는 글자만 남기고, `\` 이스케이프 지우고, 소문자, `[^\w\- ]` 지우고, 공백 → `-` (GitHub 규칙)
  - `test_readme_tail_range_counted_from_top`: README에 `95\~99.7`, `95~99.7`이 없다
- [ ] **Step 2: 실행해서 실패 확인** — `PYTHONPATH=src python -m pytest -q tests/test_readme.py`
  Expected: 표기 테스트 FAIL (5군데), 링크 테스트 PASS (지금은 안 깨져 있음)

### Task 2: README 고치기

**Files:**
- Modify: `README.md` (핵심 결과 30~40행, 몸통과 꼬리 절 258~282행, 분포 분석 314행, 세 가지 시장 437~441행, 선행연구 재현 606행, 621·657·779행)

- [ ] **Step 1:** 설계 '바꿀 곳' 1~6을 그대로 적용. 요약표는 '몸통과 꼬리' 절 맨 앞, 설계의 표 그대로 + 0.3%를 뺀 이유 한 줄
- [ ] **Step 2:** `PYTHONPATH=src python -m pytest -q tests` — Expected: 전부 PASS
- [ ] **Step 3:** 요약표 숫자를 본문(273·272·322·441·497·674행 근처)과 대조, `grep -n "두 시장" README.md` 결과가 의도한 곳뿐인지 확인
- [ ] **Step 4:** 깃허브 클론에 복사, 사용자에게 보여주고 푸시 여부 묻기
