"""Exercise the artifact pipeline offline using original, fixed sample verses."""

import json
import re

from .cli import evaluate_run
from .evaluation.rhyme import rhyme_score
from .runs import write_manifest


VERSES = {
    "Лирический": (
        """Вечер шуршал у порога
Мимо тянулась дорога
Осень вода унесла
Ночь за мостом замерла
Письма останутся здесь
Голос я слышу сквозь лес
Утро вернуло покой
Дождь растворился рекой""",
        """Дождь нарисовал квартал
Я оставил зонт у стены
Ветер поднял старый лист
В окнах опустили шторы
Утро вышло на вокзал
Письма ждали на столе
Я взглянул на пустой перрон
Дорога скрылась за домами""",
    ),
    "Ритмичный": (
        """Бас и удар — новый раунд
Бит разгоняет мой саунд
Шаг на бетоне звучит
Старый динамик ворчит
Меряет время мой такт
Каждый подъезд держит контакт
Пауза, выдох и счёт
Гул на площадку течёт""",
        """Метроном стоит у стены
Бас проходит по ступеням
Удар отмечен на бумаге
Слышен ритм через окно
Шаг меняет направление
Такт уходит за углы
Пауза висит над крышей
Тишина садится рядом""",
    ),
}
KEYWORDS = {
    "Лирический": {"письма", "дождь", "ветер", "дорога", "утро", "ночь"},
    "Ритмичный": {"бас", "бит", "удар", "такт", "шаг", "пауза", "ритм"},
}
STRESS = {"порога": 3, "дорога": 3, "унесла": 5, "замерла": 6, "покой": 3, "рекой": 3,
          "звучит": 4, "ворчит": 4, "контакт": 4, "течёт": 3}


def score_samples(rows):
    for row in rows:
        words = set(re.findall(r"\w+", row["text"].casefold()))
        counts = {style: 1 + len(words & keywords) for style, keywords in KEYWORDS.items()}
        probabilities = {style: count / sum(counts.values()) for style, count in counts.items()}
        probability = probabilities[row["artist"]]
        rhyme = rhyme_score(row["text"], STRESS)
        row.update(artist_probability=probability, probabilities=probabilities,
                   classified_as=max(counts, key=counts.__getitem__), rhyme=rhyme,
                   score=0.5 * probability + 0.5 * rhyme["score"])


def run_demo(out):
    generation = out / "generation"
    generation.mkdir(parents=True)
    path = generation / "candidates.jsonl"
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for index, (style, verses) in enumerate(VERSES.items(), 1):
            for attempt, text in enumerate(verses, 1):
                row = dict(attempt_id=f"{index}-{attempt}", candidate=attempt, artist=style,
                           seed=index * 10 + attempt, status="ok", text=text,
                           lines=8, within_line_range=True)
                print(json.dumps(row, ensure_ascii=False), file=stream)
                count += 1
    write_manifest(generation, "generation", [path.name], attempts=count, mode="synthetic-demo")
    evaluation = out / "evaluation"
    config = {"artist_weight": 0.5, "rhyme_weight": 0.5, "mode": "synthetic-demo"}
    evaluate_run(config, generation, evaluation, score_samples, "built-in synthetic examples")
    print(f"Wrote {count} sample attempts and {evaluation / 'selected.json'}")
