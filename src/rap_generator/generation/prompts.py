"""Build a Russian verse prompt from a topic and a free-form style description."""


def messages(topic, style, line_range):
    low, high = line_range
    instructions = [f"Напиши оригинальный рэп-куплет на русском языке из {low}–{high} строк.",
                    "Выведи только куплет."]
    if topic:
        instructions.append(f"Тема — {topic}.")
    if style:
        instructions.append(f"Подача — {style}.")
    return [{"role": "user", "content": " ".join(instructions)}]
