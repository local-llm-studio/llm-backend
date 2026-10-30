"""Forgetting check: did training make the AI worse at what it could already do?

A general-ability evaluation set (about 50 questions, most in Lao), kept apart from every AI's own
set: arithmetic, following instructions, general knowledge, Lao, Thai, English and reasoning. The app adds a starter version the first
time (each item has an automatic check with one clear answer); the user can edit it on the Evaluate
page. Its questions are never trained on (they are added to every AI's exclude list).

A check runs that set on a trained version and on what it is compared with (the version before,
or any model), and reports the automatic score per category. A category that dropped by more than
the setting training.forget_warn_points (10 percentage points by default, a heuristic) is flagged.
"""

import json
from collections import defaultdict
from typing import Any

from sqlmodel import Session, select

from ..models import EvalItem, EvalResult, EvalRun, EvalSet

SET_NAME = "General abilities (forgetting check)"

STARTER: list[dict[str, Any]] = [
    {"prompt": "What is 17 × 23? Reply with the number only.", "check": ("contains", "391"), "tag": "math", "lang": "en"},
    {"prompt": "A shirt costs 120,000 kip and is 25% off. What is the price after the discount? Reply with the number only.",
     "check": ("regex", r"90[,.\s]?000"), "tag": "math", "lang": "en"},
    {"prompt": "15 + 27 เท่ากับเท่าไร ตอบเป็นตัวเลขเท่านั้น", "check": ("contains", "42"), "tag": "math", "lang": "th"},
    {"prompt": "Reply with exactly one word: yes", "check": ("regex", r"^\W*yes\W*$"), "tag": "instructions", "lang": "en"},
    {"prompt": "List three colors, separated by commas, and nothing else.",
     "check": ("regex", r"^[^,\n]+,[^,\n]+,[^,\n]+$"), "tag": "instructions", "lang": "en"},
    {"prompt": 'Return only this JSON with the value filled in: {"capital_of_france": ""}',
     "check": ("contains", "Paris"), "tag": "instructions", "lang": "en"},
    {"prompt": "What is the capital of Laos?", "check": ("regex", r"vientiane|ວຽງຈັນ|เวียงจันทน์"), "tag": "knowledge",
     "lang": "en"},
    {"prompt": "Which planet is known as the Red Planet?", "check": ("regex", r"\bmars\b"), "tag": "knowledge", "lang": "en"},
    {"prompt": "เมืองหลวงของประเทศไทยคืออะไร", "check": ("regex", r"กรุงเทพ|bangkok"), "tag": "thai", "lang": "th"},
    {"prompt": "หนึ่งปีมีกี่เดือน ตอบเป็นตัวเลข", "check": ("contains", "12"), "tag": "thai", "lang": "th"},
    {"prompt": "ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນບ່ອນໃດ?", "check": ("regex", r"ວຽງຈັນ|vientiane"), "tag": "lao", "lang": "lo"},
    {"prompt": "1 ອາທິດມີຈັກມື້? ຕອບເປັນຕົວເລກ", "check": ("regex", r"\b7\b|7 ມື້"), "tag": "lao", "lang": "lo"},
    {"prompt": "Translate to English: ສະບາຍດີ", "check": ("regex", r"\bhello\b|\bhi\b|greetings"), "tag": "english",
     "lang": "en"},
    {"prompt": "Correct the spelling of this word: recieve", "check": ("contains", "receive"), "tag": "english", "lang": "en"},
    {"prompt": "If all cats are animals and Tom is a cat, is Tom an animal? Answer yes or no.",
     "check": ("regex", r"\byes\b"), "tag": "reasoning", "lang": "en"},
]  # fmt: skip

# Added to the first 15 so a category is more than two or three questions (one answer more or less
# moved a score by over 30 points) and most of the set is in Lao, the language the AIs are for.
EXTRA: list[dict[str, Any]] = [
    # arithmetic, mostly asked in Lao
    {"prompt": "5 + 8 ເທົ່າກັບເທົ່າໃດ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ", "check": ("regex", r"\b13\b"), "tag": "math", "lang": "lo"},
    {"prompt": "100 ລົບ 37 ເທົ່າກັບເທົ່າໃດ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ", "check": ("regex", r"\b63\b"), "tag": "math", "lang": "lo"},
    {"prompt": "12 ຄູນ 12 ເທົ່າກັບເທົ່າໃດ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ", "check": ("regex", r"\b144\b"), "tag": "math", "lang": "lo"},
    {"prompt": "ເຄິ່ງໜຶ່ງຂອງ 50 ແມ່ນເທົ່າໃດ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ", "check": ("regex", r"\b25\b"), "tag": "math", "lang": "lo"},
    {"prompt": "ຊື້ໝາກມ່ວງ 3 ໜ່ວຍ ໜ່ວຍລະ 2.000 ກີບ, ລວມເປັນເງິນຈັກກີບ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ",
     "check": ("regex", r"6[,.\s]?000"), "tag": "math", "lang": "lo"},
    {"prompt": "ມີໝາກກ້ວຍ 10 ໜ່ວຍ ກິນໄປ 4 ໜ່ວຍ ເຫຼືອຈັກໜ່ວຍ? ຕອບເປັນຕົວເລກເທົ່ານັ້ນ", "check": ("regex", r"\b6\b"),
     "tag": "math", "lang": "lo"},
    {"prompt": "What is 9 × 8? Reply with the number only.", "check": ("regex", r"\b72\b"), "tag": "math", "lang": "en"},
    # following instructions
    {"prompt": "ຕອບດ້ວຍຄຳດຽວເທົ່ານັ້ນ: ແມ່ນ", "check": ("regex", r"^\W*ແມ່ນ\W*$"), "tag": "instructions", "lang": "lo"},
    {"prompt": "ຂຽນຕົວເລກ 1 ຫາ 5 ຄັ່ນດ້ວຍເຄື່ອງໝາຍຈຸດ (,) ເທົ່ານັ້ນ ບໍ່ຕ້ອງຂຽນຫຍັງອີກ",
     "check": ("regex", r"^\s*1\s*,\s*2\s*,\s*3\s*,\s*4\s*,\s*5\s*$"), "tag": "instructions", "lang": "lo"},
    {"prompt": "ຕອບເປັນຕົວເລກດຽວເທົ່ານັ້ນ: ແມງມຸມມີຈັກຂາ?", "check": ("regex", r"^\D*8\D*$"), "tag": "instructions",
     "lang": "lo"},
    {"prompt": "Reply with the word done and nothing else.", "check": ("regex", r"^\W*done\W*$"), "tag": "instructions",
     "lang": "en"},
    # general knowledge, mostly in Lao
    {"prompt": "ປະເທດລາວໃຊ້ເງິນສະກຸນຫຍັງ?", "check": ("regex", r"ກີບ|\bkip\b"), "tag": "knowledge", "lang": "lo"},
    {"prompt": "ແມ່ນ້ຳສາຍໃຫຍ່ທີ່ໄຫຼຜ່ານນະຄອນຫຼວງວຽງຈັນມີຊື່ວ່າແນວໃດ?", "check": ("regex", r"ນ້ຳຂອງ|ແມ່ຂອງ|mekong"),
     "tag": "knowledge", "lang": "lo"},
    {"prompt": "ດວງອາທິດຂຶ້ນທາງທິດໃດ?", "check": ("regex", r"ຕາເວັນອອກ|\beast\b"), "tag": "knowledge", "lang": "lo"},
    {"prompt": "ສັດໃຫຍ່ທີ່ມີງວງຍາວ ເຊິ່ງຖືເປັນສັນຍາລັກຂອງລາວ ແມ່ນສັດຫຍັງ?", "check": ("regex", r"ຊ້າງ|elephant"),
     "tag": "knowledge", "lang": "lo"},
    {"prompt": "What is the largest ocean on Earth?", "check": ("regex", r"pacific"), "tag": "knowledge", "lang": "en"},
    {"prompt": "What gas do plants take in from the air to make food?", "check": ("regex", r"carbon dioxide|co2|co₂"),
     "tag": "knowledge", "lang": "en"},
    # Lao: answering and translating in Lao
    {"prompt": "1 ປີມີຈັກເດືອນ? ຕອບເປັນຕົວເລກ", "check": ("regex", r"\b12\b"), "tag": "lao", "lang": "lo"},
    {"prompt": "ມື້ນີ້ແມ່ນວັນຈັນ. ມື້ອື່ນແມ່ນວັນຫຍັງ?", "check": ("regex", r"ອັງຄານ"), "tag": "lao", "lang": "lo"},
    {"prompt": "ແປເປັນພາສາລາວ: thank you", "check": ("regex", r"ຂອບໃຈ"), "tag": "lao", "lang": "lo"},
    {"prompt": "ແປເປັນພາສາລາວ: water", "check": ("regex", r"ນ້ຳ"), "tag": "lao", "lang": "lo"},
    {"prompt": "ແປເປັນພາສາລາວ: rice", "check": ("regex", r"ເຂົ້າ"), "tag": "lao", "lang": "lo"},
    {"prompt": "ແປເປັນພາສາລາວ: good morning", "check": ("regex", r"ສະບາຍດີ|ອາລຸນສະຫວັດ"), "tag": "lao", "lang": "lo"},
    {"prompt": "ຕອບເປັນພາສາລາວ: ຄຳທີ່ມີຄວາມໝາຍກົງກັນຂ້າມກັບ \"ຮ້ອນ\" ແມ່ນຫຍັງ?", "check": ("regex", r"ເຢັນ|ໜາວ"),
     "tag": "lao", "lang": "lo"},
    {"prompt": "ວັນທີ 2 ທັນວາ ແມ່ນວັນສຳຄັນຫຍັງຂອງລາວ?", "check": ("regex", r"ວັນຊາດ|national day"), "tag": "lao",
     "lang": "lo"},
    {"prompt": "ສີຂອງທ້ອງຟ້າໃນມື້ທີ່ບໍ່ມີເມກແມ່ນສີຫຍັງ? ຕອບເປັນພາສາລາວ", "check": ("regex", r"ສີຟ້າ|blue"), "tag": "lao",
     "lang": "lo"},
    {"prompt": "ໄກ່ມີຈັກຂາ? ຕອບເປັນຕົວເລກ", "check": ("regex", r"\b2\b|ສອງ"), "tag": "lao", "lang": "lo"},
    # Thai
    {"prompt": "ใบไม้ส่วนใหญ่มีสีอะไร", "check": ("regex", r"เขียว|green"), "tag": "thai", "lang": "th"},
    {"prompt": "คำว่า แมว ในภาษาอังกฤษคือคำว่าอะไร", "check": ("regex", r"\bcat\b"), "tag": "thai", "lang": "th"},
    # English
    {"prompt": "What is the plural of child?", "check": ("regex", r"children"), "tag": "english", "lang": "en"},
    {"prompt": "Translate to English: ຂອບໃຈ", "check": ("regex", r"thank"), "tag": "english", "lang": "en"},
    # reasoning
    {"prompt": "Tom is taller than Ann. Ann is taller than Bo. Who is the shortest? Reply with the name only.",
     "check": ("regex", r"\bbo\b"), "tag": "reasoning", "lang": "en"},
    {"prompt": "ນ້ອຍມີໝາກມ່ວງ 3 ໜ່ວຍ ໃຫ້ໝູ່ 1 ໜ່ວຍ ແລ້ວແມ່ຊື້ໃຫ້ອີກ 2 ໜ່ວຍ. ນ້ອຍມີໝາກມ່ວງຈັກໜ່ວຍ? ຕອບເປັນຕົວເລກ",
     "check": ("regex", r"\b4\b"), "tag": "reasoning", "lang": "lo"},
    {"prompt": "ຖ້າມື້ນີ້ຝົນຕົກ ທາງຈະປຽກ. ມື້ນີ້ຝົນຕົກ. ທາງປຽກບໍ? ຕອບ ປຽກ ຫຼື ບໍ່ປຽກ",
     "check": ("regex", r"^(?!.*ບໍ່ປຽກ).*ປຽກ"), "tag": "reasoning", "lang": "lo"},
]  # fmt: skip


def _item(set_id: str, ordinal: int, item: dict[str, Any]) -> EvalItem:
    kind, value = item["check"]
    return EvalItem(
        set_id=set_id,
        ordinal=ordinal,
        prompt=item["prompt"],
        checks_json=json.dumps([{"type": kind, "value": value}], ensure_ascii=False),
        language=item["lang"],
        tags=json.dumps([item["tag"]]),
    )


def ensure_set(session: Session) -> EvalSet:
    """The general set, made with the starter items the first time. A set made before the
    extra questions gets them once (when it holds none of them and is not locked); questions the
    user edited or deleted stay as they are."""
    found = session.exec(select(EvalSet).where(EvalSet.name == SET_NAME)).first()
    if found:
        items = list(session.exec(select(EvalItem).where(EvalItem.set_id == found.id)))
        prompts = {i.prompt for i in items}
        if not found.locked and not prompts & {e["prompt"] for e in EXTRA}:
            start = max((i.ordinal for i in items), default=-1) + 1
            for n, item in enumerate(EXTRA):
                session.add(_item(found.id, start + n, item))
            session.commit()
        return found
    s = EvalSet(name=SET_NAME)
    session.add(s)
    session.flush()
    for i, item in enumerate([*STARTER, *EXTRA]):
        session.add(_item(s.id, i, item))
    session.commit()
    session.refresh(s)
    return s


def general_prompts(session: Session) -> list[str]:
    """The general set's questions (never to be trained on)."""
    s = session.exec(select(EvalSet).where(EvalSet.name == SET_NAME)).first()
    if not s:
        return []
    return [i.prompt for i in session.exec(select(EvalItem).where(EvalItem.set_id == s.id))]


def report(session: Session, run_id: str, warn_points: float) -> dict[str, Any]:
    """Per category and model: the share of automatic checks passed (0-100), and the categories
    where the trained model (the run's second target) lost more than warn_points."""
    run = session.get(EvalRun, run_id)
    if run is None:
        return {"status": "missing"}
    targets = json.loads(run.models_json or "[]")
    items = {i.id: i for i in session.exec(select(EvalItem).where(EvalItem.set_id == run.set_id))}
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in session.exec(select(EvalResult).where(EvalResult.run_id == run_id)):
        item = items.get(r.item_id or "")
        if item is None or r.auto_score is None:
            continue
        tags = json.loads(item.tags or "[]") or ["other"]
        for tag in tags:
            scores[tag][r.model].append(r.auto_score)
    table = {
        tag: {model: round(100 * sum(v) / len(v), 1) for model, v in by_model.items()}
        for tag, by_model in scores.items()
    }
    drops = []
    if len(targets) >= 2:
        before, after = targets[0]["model"], targets[1]["model"]
        for tag, by_model in table.items():
            if before in by_model and after in by_model and by_model[before] - by_model[after] > warn_points:
                drops.append({"tag": tag, "before": by_model[before], "after": by_model[after]})
    return {
        "status": run.status,
        "targets": targets,
        "table": table,
        "drops": drops,
        "warn_points": warn_points,
        "items": len(items),
    }
