"""Score Russian end rhymes using a pinned stress dictionary."""

from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import os
import re
from shutil import copyfileobj
from ssl import SSLCertVerificationError, create_default_context
from urllib.error import URLError
from urllib.request import urlopen


STRESS_REVISION = '43f8dbb2b1af21350ec8d4109055de2dab06dc0f'
STRESS_SOURCE = ('https://raw.githubusercontent.com/eugenysilin/russian-ukrainian-stress-data/'
                 f'{STRESS_REVISION}/data/ru-stress-dict.gz')
VOWELS = 'аеёиоуыэюя'
STRESSED = str.maketrans('яёюе', 'аоуэ')
UNSTRESSED = str.maketrans('ояеёю', 'аииоу')
DEVOICE = str.maketrans('бвгджз', 'пфктшс')


def line_ending(line):
    without_adlibs = re.sub(r'\([^()]*\)', '', line.casefold())
    words = re.findall(r'[^\W\d_]+', without_adlibs)
    return words[-1] if words and re.fullmatch(r'[а-яё]+', words[-1]) else None


def _open_stress_dictionary():
    try:
        return urlopen(STRESS_SOURCE, timeout=60)
    except URLError as error:
        if (not isinstance(error.reason, SSLCertVerificationError)
                or os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR")):
            raise

        import certifi

        context = create_default_context(cafile=certifi.where())
        return urlopen(STRESS_SOURCE, timeout=60, context=context)


def stress_lexicon(verses, cache):
    """Read only the word forms needed here from the Wiktionary stress export."""
    wanted = {word for text in verses for line in text.splitlines() if (word := line_ending(line))}
    dictionary = cache / 'ru-stress-dict.gz'
    if not dictionary.exists():
        temporary = dictionary.with_suffix('.download')
        with _open_stress_dictionary() as source, temporary.open('wb') as output:
            copyfileobj(source, output)
        temporary.replace(dictionary)
    with gzip.open(dictionary, 'rt', encoding='utf-8') as file:
        entries = (line.rstrip('\n').split('\t', 1) for line in file if '\t' in line)
        return {word: int(position) - 1 for word, position in entries if word in wanted}


def rhyme_tail(word, lexicon):
    vowels = [index for index, char in enumerate(word) if char in VOWELS]
    stress = word.index('ё') if 'ё' in word else lexicon.get(word)
    if stress is None and len(vowels) == 1:
        stress = vowels[0]
    if stress not in vowels:
        return None
    tail = word[stress].translate(STRESSED) + word[stress + 1:].translate(UNSTRESSED)
    tail = tail.replace('ъ', '').replace('ь', '')
    return tail[:-1] + tail[-1].translate(DEVOICE)


def pair_strength(first, second, first_tail, second_tail):
    if (not first_tail or not second_tail or first.replace('ё', 'е') == second.replace('ё', 'е')
            or first_tail[0] != second_tail[0]):
        return 0.0
    if first_tail == second_tail:
        return .2 if len(first_tail) == 1 else 1.0
    if min(len(first_tail), len(second_tail)) < 2 or first_tail[1] != second_tail[1]:
        return 0.0
    a = sum(char in VOWELS for char in first_tail)
    b = sum(char in VOWELS for char in second_tail)
    if a != b:
        return 0.0
    similarity = SequenceMatcher(None, first_tail, second_tail, autojunk=False).ratio()
    return round(.75 * similarity, 4) if similarity >= .65 else 0.0


def rhyme_score(text, lexicon):
    """Score disjoint neighbouring end rhymes, allowing one intervening line."""
    endings = [line_ending(line) for line in text.splitlines() if line.strip()]
    size = len(endings)
    tails = [rhyme_tail(word, lexicon) if word else None for word in endings]
    weights = {}
    for first, first_word in enumerate(endings):
        for second in range(first + 1, min(size, first + 3)):
            score = pair_strength(first_word, endings[second], tails[first], tails[second])
            if score:
                weights[first, second] = score

    @lru_cache(maxsize=None)
    def match(first, used):
        if first == size:
            return 0.0, ()
        if used & 1:
            return match(first + 1, used >> 1)
        best = match(first + 1, used >> 1)
        for second in range(first + 1, min(size, first + 3)):
            strength = weights.get((first, second))
            offset = 1 << (second - first)
            if strength and not used & offset:
                rest, pairs = match(first + 1, (used | offset) >> 1)
                if strength + rest > best[0]:
                    best = strength + rest, ((first, second), *pairs)
        return best

    points, pairs = match(0, 0)
    return dict(score=points / max(1, size // 2), ending_coverage=sum(t is not None for t in tails),
                pairs=[dict(lines=[a + 1, b + 1], words=[endings[a], endings[b]], score=weights[a, b])
                       for a, b in pairs])
