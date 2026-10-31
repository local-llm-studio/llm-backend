"""Quick test of a trained run: five questions to its model right after training, each answer
checked for the problems a small or badly trained model shows at once: no answer, the same text
again and again, or the wrong language. Not an evaluation (that is the AI's evaluation set): a
first look before the version is used in chats."""

import json
import re
import time
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from ..errors import AppError
from ..models import AIProfile, AIVersion
from ..providers import get_provider
from ..providers.base import ChatParams
from . import myai as myai_service
from .dataset_import import language
from .repetition import repeating_tail, trimmed

QUESTIONS = 5
FROM_DATA = 3  # held-out questions (test, then validation split); the rest are general ones
MAX_TOKENS = 256
LOOP_CHECK_CHARS = 64
# letters of other scripts that a Lao or Thai answer has no reason to hold: accented Latin
# (é, ó, ñ…), Greek, Cyrillic, Chinese / Japanese. A few of them are a model making words up.
FOREIGN = re.compile(r"[À-ɏͰ-ϿЀ-ӿ぀-ヿ一-鿿]")
MIXED_LETTERS = 2
# general questions, in Lao: does it still answer what it was not trained on?
GENERAL = [
    "ສະບາຍດີ, ເຈົ້າແມ່ນໃຜ?",
    "ແນະນຳຕົວເອງສັ້ນໆໃຫ້ຟັງແດ່",
    "ບອກວິທີຮັກສາສຸຂະພາບ 3 ຂໍ້",
    "1 + 1 ເທົ່າກັບເທົ່າໃດ?",
    "ນະຄອນຫຼວງຂອງລາວແມ່ນຫຍັງ?",
]


def run_target(session: Session, ai_id: str, run: str) -> dict[str, str] | None:
    """Where a run's model answers: the engine in the app (its GGUF by file name) when that is
    the engine for My AI or the run is not deployed elsewhere, else LM Studio / Ollama."""
    builtin = myai_service.builtin_engine_on(session)
    target = None
    for v in session.exec(select(AIVersion).where(AIVersion.ai_id == ai_id)):
        cfg = json.loads(v.config_json or "{}")
        if cfg.get("run") != run:
            continue
        deployed = None
        if cfg.get("deploy_model"):
            deployed = {"provider": cfg.get("deploy_provider") or "lmstudio", "model": cfg["deploy_model"]}
        if deployed and not builtin:
            target = deployed
            continue
        try:
            target = {"provider": "llamacpp", "model": myai_service.version_gguf(session, v).stem}
        except AppError:
            target = deployed or target
    return target


def questions(folder: Path) -> list[str]:
    """Up to FROM_DATA questions the run did not train on (test, then validation), then general ones."""
    picked: list[str] = []
    for name in ("test.jsonl", "val.jsonl"):
        path = folder / "datasets" / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                users = [m["content"] for m in json.loads(line)["messages"] if m.get("role") == "user"]
            except (ValueError, KeyError, TypeError):
                continue
            if users and users[-1].strip() and users[-1] not in picked and len(picked) < FROM_DATA:
                picked.append(users[-1].strip())
    return picked + GENERAL[: QUESTIONS - len(picked)]


FIXED = "datasets/quick_questions.json"  # the AI's own quick-test questions, kept for every run


def fixed(folder: Path) -> dict[str, Any]:
    """The questions every run of this AI is asked (and their data answers), chosen at the first
    quick test and kept, so runs are compared on the same questions. Reset makes a new set."""
    path = folder / FIXED
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("questions"), list) and data["questions"]:
            return data
    except (OSError, ValueError, AttributeError):
        pass
    asked = questions(folder)
    refs = references(folder)
    data = {"questions": asked, "references": {q: refs[q][:4000] for q in asked if refs.get(q)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def trained_on(folder: Path) -> set[str]:
    """The questions of the last training split: a kept question found there no longer tests
    what the run did not see (the split changes when it is not locked)."""
    out = set()
    path = folder / "datasets" / "train.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                users = [m["content"] for m in json.loads(line)["messages"] if m.get("role") == "user"]
            except (ValueError, KeyError, TypeError):
                continue
            if users:
                out.add(users[-1].strip())
    return out


def references(folder: Path) -> dict[str, str]:
    """The data's own answer to each held-out question (test and validation): what a teacher
    grades the run's answer against."""
    out: dict[str, str] = {}
    for name in ("test.jsonl", "val.jsonl"):
        path = folder / "datasets" / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                messages = json.loads(line)["messages"]
                users = [m["content"] for m in messages if m.get("role") == "user"]
                answer_ = messages[-1]["content"] if messages[-1].get("role") == "assistant" else None
            except (ValueError, KeyError, TypeError, IndexError):
                continue
            if users and answer_:
                out.setdefault(users[-1].strip(), answer_)
    return out


async def grade(result: dict[str, Any], provider: Any, model: str) -> dict[str, Any]:
    """A bigger model (the teacher) scores each answer that has a reference, 1 (wrong) to 5 (same
    meaning, correct), as Evaluate's judge does. The general questions have no reference."""
    from .evals import JUDGE_PROMPT, parse_judge

    scores = []
    for a in result.get("answers") or []:
        a.pop("grade", None)
        if not a.get("reference") or not a.get("answer"):
            continue
        prompt = JUDGE_PROMPT.format(prompt=a["question"], reference=a["reference"], output=a["answer"][:8000])
        reply = await provider.complete(model, [{"role": "user", "content": prompt}], max_tokens=16)
        score = parse_judge(reply)
        if score is not None:
            a["grade"] = score
            scores.append(score)
    result["grade"] = round(sum(scores) / len(scores), 2) if scores else None
    result["graded_by"] = f"{provider.name}:{model}"
    return result


async def answer(provider: Any, model: str, system: str, question: str) -> dict[str, Any]:
    """One answer with its checks; a loop is stopped as soon as it shows."""
    messages = ([{"role": "system", "content": system}] if system.strip() else []) + [
        {"role": "user", "content": question}
    ]
    started = time.monotonic()
    text, unchecked, looping = "", 0, False
    error = None
    try:
        async for ev in provider.stream_chat(model, messages, ChatParams(max_tokens=MAX_TOKENS)):
            text += ev.text
            unchecked += len(ev.text)
            if unchecked >= LOOP_CHECK_CHARS:
                unchecked = 0
                period = repeating_tail(text)
                if period:
                    text, looping = trimmed(text, period), True
                    break
    except AppError as e:
        error = e.code
    text = text.strip()
    problems = []
    if error:
        problems.append("error")
    elif not text:
        problems.append("empty")
    if looping:
        problems.append("repeating")
    lang = language(text) if text else None
    asked = language(question)
    if lang and asked != "other" and lang != asked:
        problems.append("wrong_language")  # answered in another language than it was asked in
    elif lang in ("lo", "th") and len(FOREIGN.findall(text)) - len(FOREIGN.findall(question)) >= MIXED_LETTERS:
        problems.append("mixed")
    return {
        "question": question,
        "answer": text[:2000],
        "seconds": round(time.monotonic() - started, 1),
        "language": lang,
        "problems": problems,
        "error": error,
    }


async def run(session: Session, profile: AIProfile, run_name: str, llama: Any) -> dict[str, Any]:
    target = run_target(session, profile.id, run_name)
    if target is None:
        raise AppError("FORGET_NOT_DEPLOYED", 409, run=run_name)
    if target["provider"] == "llamacpp":
        provider = myai_service.builtin_by_name(session, llama, target["model"])
    else:
        provider = get_provider(target["provider"], session)
    answers = []
    folder = Path(profile.folder)
    kept = fixed(folder)
    refs = kept.get("references") or {}
    seen = trained_on(folder)
    for q in kept["questions"]:
        a = await answer(provider, target["model"], profile.system_prompt or "", q)
        if refs.get(q):
            a["reference"] = refs[q]  # the data's answer: a teacher can grade against it
        if q in seen:
            a["trained_on"] = True  # in this run's training split: it does not test new questions
        answers.append(a)
    langs = [a["language"] for a in answers if a["language"]]
    return {
        "run": run_name,
        "target": target,
        "answers": answers,
        "trained_on": sum(1 for a in answers if a.get("trained_on")),
        "good": sum(1 for a in answers if not a["problems"]),
        "repeating": sum(1 for a in answers if "repeating" in a["problems"]),
        "lao": sum(1 for lang in langs if lang == "lo"),
    }
