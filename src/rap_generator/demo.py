"""Exercise the artifact pipeline offline using original sample verses."""

import json

from .evaluation.diagnostics import evaluate
from .runs import write_manifest


VERSES = (
    """Вечер шуршал у порога
Мимо тянулась дорога
Осень вода унесла
Ночь за мостом замерла
Письма останутся здесь
Голос я слышу сквозь лес
Утро вернуло покой
Дождь растворился рекой""",
    """Метроном стоит у стены
Бас проходит по ступеням
Удар отмечен на бумаге
Слышен ритм через окно
Шаг меняет направление
Такт уходит за углы
Пауза висит над крышей
Тишина садится рядом""",
)
STRESS = {"порога": 3, "дорога": 3, "унесла": 5, "замерла": 6, "покой": 3, "рекой": 3}


def run_demo(out):
    generation = out / "generation"
    generation.mkdir(parents=True)
    path = generation / "candidates.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for index, text in enumerate(VERSES, 1):
            row = dict(attempt_id=str(index), candidate=index, seed=index, status="ok", text=text)
            print(json.dumps(row, ensure_ascii=False), file=stream)
    write_manifest(generation, "generation", [path.name], attempts=len(VERSES), mode="synthetic-demo")
    evaluate(generation, out / "evaluation", out / "cache", lexicon=STRESS)
    print(f"Wrote {len(VERSES)} sample verses and {out / 'evaluation/diagnostics.jsonl'}")
