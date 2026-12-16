"""Every word the builder writes into a page, per language, and the page names. Nothing else is language specific."""

WORDS = {
    "en": {
        "html_lang": "en", "figure": "Figure", "table": "Table", "contents": "Contents", "references": "References",
        "abstract": "Abstract", "back": "↩ Back to where I was", "hint": "Scroll sideways to see the whole figure",
        "card": "Card", "cards_here": "Cards and ideas in this section", "idea": "Idea only",
        "idea_title": "Idea only: no proof of concept yet", "noscript": "", "want": "figure to be made",
    },
    "zh": {
        "html_lang": "zh-Hant", "want": "\u5f85\u88fd\u4f5c\u7684\u5716", "figure": "圖", "table": "表", "contents": "目錄", "references": "參考文獻",
        "abstract": "摘要", "back": "↩ 回到剛才的位置", "hint": "左右滑動可以看到整張圖",
        "card": "卡", "cards_here": "這一節的卡片與構想", "idea": "僅構想",
        "idea_title": "僅構想：還沒有 PoC", "noscript": "",
    },
}

# the maturity of what supports a statement: (short label, one-line meaning)
MATURITY = {
    "en": {
        "renderer": ("In the renderer", "Integrated in the renderer"),
        "research": ("Research program", "Measured in the research program"),
        "poc": ("Standalone PoC", "A standalone proof of concept"),
        "derivation": ("Derivation only", "Derived on paper; not yet built"),
        "idea": ("Not yet done", "An idea that is not yet done"),
    },
    "zh": {
        "renderer": ("已整合於 renderer", "已整合進 renderer"),
        "research": ("研究程式量測", "在研究程式中量到"),
        "poc": ("獨立 PoC", "獨立的 proof of concept"),
        "derivation": ("僅推導", "只有推導，尚未實作"),
        "idea": ("尚未實作", "還沒有做的構想"),
    },
}

# card status chips
STATUS = {
    "en": {"accepted": "Accepted", "rejected": "Rejected", "conditional": "Conditional", "open": "Open"},
    "zh": {"accepted": "接受", "rejected": "否定", "conditional": "條件成立", "open": "仍不確定"},
}

# the six fields of a card, in order
FIELDS = ["question", "attempt", "evidence", "conclusion", "consequence", "serves"]
FIELD_LABELS = {
    "en": ["Question", "Attempt", "Evidence", "Conclusion", "Design consequence", "Serves"],
    "zh": ["問題", "嘗試", "證據", "結論", "設計後果", "對應"],
}

# the page's name (the <title>) and the fallback h1, per (artifact, lang)
NAMES = {
    ("blog", "zh"): "Pluma 技術文章",
    ("blog", "en"): "Pluma Tech Blog",
    ("paper", "en"): "Pluma Paper",
    ("note", "zh"): "Pluma 研究紀錄",
}
LOOKS = {"blog": "blog", "paper": "paper", "note": "note"}
EDITIONS = list(NAMES)
