"""Рисует две схемы для ноутбука проекта: python draw_schemes.py
scheme_assistant.png - как устроен ассистент и какие решения выбраны,
scheme_files.png - в каком порядке работают файлы src/rag."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GRAY, BLUE, GREEN, RED = "#eeeeee", "#dbe8f7", "#dff2e1", "#f8dddd"
W, H, LX, RX = 5.6, 0.95, 0.4, 7.6


def draw(left, right, left_title, right_title, links, refuse_at, path, mono=False):
    rows = max(len(left), len(right))
    top = 1.3 * rows + 0.4
    fig, ax = plt.subplots(figsize=(16, 0.95 * rows + 1.6))
    ax.set_xlim(0, 16.6); ax.set_ylim(0, top + 0.9); ax.axis("off")

    def box(x, y, title, text, color):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color, ec="#555555", lw=1.2))
        ax.text(x + 0.2, y + H - 0.3, title, fontsize=12.5, fontweight="bold", va="center", family="monospace" if mono else None)
        ax.text(x + 0.2, y + 0.3, text, fontsize=10.5, va="center")

    def arrow(x1, y1, x2, y2, label=None, dy=0.12):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444444"))
        if label:
            ax.text(x1 + 0.15, y1 + dy, label, fontsize=10, color="#444444", style="italic")

    ax.text(LX + W / 2, top + 0.45, left_title, ha="center", fontsize=14, fontweight="bold")
    ax.text(RX + W / 2, top + 0.45, right_title, ha="center", fontsize=14, fontweight="bold")
    ly = [top - 1.3 * (i + 1) + 0.35 for i in range(len(left))]
    ry = [top - 1.3 * (i + 1) + 0.35 for i in range(len(right))]
    for (t, d, c), y in zip(left, ly):
        box(LX, y, t, d, c)
    for a, b in zip(ly, ly[1:]):
        arrow(LX + W / 2, a, LX + W / 2, b + H)
    for (t, d, c), y in zip(right, ry):
        box(RX, y, t, d, c)
    for a, b in zip(ry, ry[1:]):
        arrow(RX + W / 2, a, RX + W / 2, b + H)
    for li, ri, label, shift, dy in links:
        arrow(LX + W, ly[li] + H / 2, RX, ry[ri] + H / 2 + shift, label, dy)
    y = ry[refuse_at] + H / 2
    ax.text(15.3, y, "ниже порога:\n\"В документах\nнет ответа\",\nмодель не\nвызывается",
            fontsize=10, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.4", fc=RED, ec="#aa5555"))
    arrow(RX + W, y, 14.5, y)
    plt.tight_layout()
    fig.savefig(path, dpi=110)


draw(
    left=[
        ("101 документ", "статьи сообщества, законы, новости: md, pdf, docx", GRAY),
        ("Парсинг", "md как текст, pdf через Docling, docx по таблицам", BLUE),
        ("Чистка", "метки картинок, линии подчеркивания, пустые поля", BLUE),
        ("Чанки по разделам", "заголовок раздела в начале, таблицы по строкам", BLUE),
        ("Склейка до 256 токенов", "e5 читает до 512 токенов, итого 2853 чанка", BLUE),
        ("multilingual-e5-small", "векторы чанков, префикс \"passage: \"", BLUE),
        ("BM25 по леммам", "слова в начальной форме, разряды чисел склеены", BLUE),
    ],
    right=[
        ("Вопрос пользователя", "на русском", GRAY),
        ("Порог 0.82", "сходство вопроса с самым близким чанком", GREEN),
        ("Гибридный поиск", "20 лучших от e5 + 20 от BM25 → RRF → 20", GREEN),
        ("Реранкер mmarco-mMiniLMv2", "читает вопрос с каждым кандидатом, сортирует", GREEN),
        ("Контекст до 1000 токенов", "без дублей, у фрагмента [C1], название и дата", GREEN),
        ("Qwen3.5 9B в Ollama", "temperature 0, только по фрагментам", GREEN),
        ("Ответ", "со ссылками [C1] и списком источников с датами", GRAY),
    ],
    left_title="Подготовка корпуса, один раз", right_title="Что происходит с вопросом",
    links=[(5, 2, "векторы", 0.15, 0.12), (6, 2, "индекс BM25", -0.25, -0.35)],
    refuse_at=1, path="../images/scheme_assistant.png",
)

draw(
    left=[
        ("config.py", "пути к данным и настройки из .env", GRAY),
        ("chunking.py", "загружает чанки и склеивает их до 256 токенов", BLUE),
        ("embeddings.py", "векторы всех чанков моделью e5, кеш на диске", BLUE),
        ("retrieval.py", "индекс BM25 по леммам слов", BLUE),
    ],
    right=[
        ("pipeline.answer()", "получает вопрос пользователя", GRAY),
        ("embeddings.py", "вектор вопроса, сравнение с порогом 0.82", GREEN),
        ("pipeline.py · Searcher", "по 20 чанков от e5 и BM25 → RRF → 20 лучших", GREEN),
        ("retrieval.py", "реранкер пересортировывает 20 кандидатов", GREEN),
        ("context.py", "без дублей, до 1000 токенов, метки и даты", GREEN),
        ("llm.py", "Qwen3.5 в Ollama отвечает по фрагментам", GREEN),
        ("ответ", "текст со ссылками [C1] и список источников", GRAY),
    ],
    left_title="Подготовка, один раз", right_title="На каждый вопрос",
    links=[(2, 2, "векторы чанков", 0.15, 0.12), (3, 2, "индекс BM25", -0.25, -0.35)],
    refuse_at=1, path="../images/scheme_files.png", mono=True,
)
