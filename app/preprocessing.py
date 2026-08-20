import re

import jieba

STOPWORDS = {
    "的", "了", "和", "是", "就", "都", "而", "及", "与", "着", "或",
    "一个", "没有", "我们", "你们", "他们", "她们", "它", "这", "那",
    "这些", "那些", "此", "之", "在", "于", "对", "被", "把", "让",
    "向", "从", "到", "上", "下", "中", "里", "外", "也", "还", "又",
    "再", "很", "更", "最", "吗", "呢", "吧", "啊", "呀", "哦", "嗯",
    "什么", "怎么", "为什么", "因为", "所以", "但是", "如果", "那么",
    "然后", "可以", "需要", "应该", "能够", "进行", "通过", "对于",
    "关于", "按照", "根据", "以及", "并且", "或者", "不仅", "而且",
    "虽然", "然而", "不过", "只是", "就是", "我", "你", "他", "她",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "and", "or", "but",
    "not", "this", "that", "these", "those", "it", "as", "by", "from",
    "your", "you",
}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\u4e00-\u9fa5a-z0-9]+", " ", text)
    return text.strip()


def tokenize(text):
    text = clean_text(text)
    words = jieba.lcut(text)
    return [w for w in words if w and w not in STOPWORDS]