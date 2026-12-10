"""README 검사: 내부 링크·파일 링크가 안 깨졌나, 꼬리 구간을 위에서 세는 표기로 맞췄나."""
import re
from pathlib import Path

README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")


def _slug(title):
    """GitHub 제목 앵커 규칙: 링크는 글자만, 이스케이프·구두점 빼고, 소문자, 공백은 '-'."""
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    t = t.replace("\\", "").strip().lower()
    t = re.sub(r"[^\w\- ]", "", t)
    return t.replace(" ", "-")


def test_readme_internal_links_resolve():
    body = re.sub(r"```.*?```", "", README, flags=re.S)
    slugs = {_slug(m) for m in re.findall(r"^#{1,6} (.+)$", body, flags=re.M)}
    links = set(re.findall(r"\]\(#([^)]+)\)", README))
    assert links and links <= slugs, sorted(links - slugs)


def test_readme_tail_range_counted_from_top():
    # '95~99.7%'(아래에서 센 분위)는 '상위 5%~0.3%'로 씀. 위아래 기준이 한 줄에 섞이면 읽는 사람이 헷갈림
    assert not re.search(r"95\\?~99\.7", README)


def test_readme_local_files_exist():
    # 그림·스크립트 링크가 지운 파일을 가리키면 GitHub에서 깨진 그림으로 보임
    root = Path(__file__).resolve().parents[1]
    paths = re.findall(r"\]\(((?:docs|analysis|src|tests|dashboard|api|dags)/[^)#\s]+)\)", README)
    missing = sorted({p for p in paths if not (root / p).exists()})
    assert paths and not missing, missing
