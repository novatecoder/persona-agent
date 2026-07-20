"""감정 상태 패키지 — LLM appraisal(해석) + 결정론 엔진(적분·감쇠·클리핑) 조합.

`appraisal`이 매 턴 사용자 입력을 현재 감정 상태에 비추어 해석해 VAD delta를
산출하고(LLM, mood-congruent), `engine`이 그 delta를 받아 시간 감쇠·클리핑·안전
관성을 적용한다(결정론). 상태 표현(응답측 자연어 서술)은 이후 사이클의
`affect.describe`가 담당한다.
"""
