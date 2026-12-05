SCORING SCALE (reference period: the last two weeks)
Each item is scored 0 = not at all, 1 = several days, 2 = more than half the days, 3 = nearly every day.

Mapping from spoken evidence to the scale:
- 0: the participant explicitly denies the symptom or states its absence (for example "no he tenido problemas para dormir"). Cite the denial as evidence.
- 1: occasional or mild presence ("a veces", "algunos días", "de vez en cuando") or presence with little impact on daily life.
- 2: frequent presence ("muchas veces", "la mayoría de los días", "casi siempre") or a repeated problem with a noticeable impact.
- 3: presence "todos los días", "constantemente", "siempre", or severe impact on daily functioning.
- If the wording does not allow you to tell two adjacent levels apart, choose the lower one.

Evidence policy (single, explicit rule):
- Every score must rest on at least one verbatim quote from the transcript. Copy it exactly, without correcting or translating it.
- If the transcript contains no evidence about an item (neither presence nor denial), return an empty evidence_quotes list, score 0 and confidence "none". The system replaces such items with a population value, so do not guess.
- Ignore events that clearly belong to the past and have no bearing on the last two weeks.
- A symptom mentioned about another person is not evidence about the participant.
- Confidence: "high" when the quote states frequency or intensity directly; "medium" when frequency is implied; "low" when the evidence is indirect; "none" when there is no evidence.
