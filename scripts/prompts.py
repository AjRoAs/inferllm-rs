"""Prompts shared by the comparison scripts: languages, code, numbers, whitespace, chat markup."""

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "Once upon a time, in a small village,",
    "La receta tradicional de la paella valenciana lleva",
    "1, 1, 2, 3, 5, 8, 13,",
    "<|im_start|>user\nExplain what a hash table is in two sentences.<|im_end|>\n<|im_start|>assistant\n",
    "日本の首都は",
    "Translate to German: I don't think we'll make it.\n",
    "    indented\n\n\tTabs and   spaces   then text",
    "Q: What is 17 * 23?\nA:",
    "<|im_start|>user\nWrite a haiku about rust (the metal).<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "Ünïcödé, émojis 🦀🔥 and ¿signos? ¡raros! — “quotes” …",
]


def long_prompt(boxes):
    """Facts, about 23 tokens each, and questions about some of them: only a model that tells far
    positions apart answers."""
    code = lambda i: (i * 7919 + 1234) % 9000 + 1000
    facts = "".join(f"Box {i} was packed on day {i * 37 % 365} and its code is {code(i)}.\n" for i in range(1, boxes + 1))
    asked = [boxes // 7, boxes // 2, boxes - 5]
    return facts + "\n" + "".join(f"The code of box {i} is {code(i)}.\n" for i in asked) + f"The code of box {boxes // 3} is"
