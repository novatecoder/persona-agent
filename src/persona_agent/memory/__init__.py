"""기억·지식 서브시스템.

md 위키 정본 + 파생 인덱스(FTS5+sqlite-vec) + write 파이프라인(proposal → validator →
git commit)으로 구성된다.
"""
