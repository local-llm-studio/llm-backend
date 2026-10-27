"""Evaluation suite.

- Automatic checks (contains, regex, exact) are hints. Regex patterns are short and checked for
  the usual catastrophic-backtracking shapes when saved, and run on a capped output.
- The runner goes through the chosen models one at a time (VRAM), unloads each model when it
  is done (if the provider can), and stores every answer with latency and tokens/sec.
- The optional LLM judge gives 1-5 against the reference. It is labeled unreliable everywhere.
"""

import asyncio
import json
import logging
import re
import time

from sqlalchemy import Engine, text
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import EvalItem, EvalResult, EvalRun, now
from ..providers import get_provider
from ..providers.base import THINK_BLOCK, ChatParams
from ..translate.service import is_lao

log = logging.getLogger(__name__)

CHECK_TYPES = ("contains", "regex", "exact")
MAX_PATTERN = 200
MAX_CHECKED_OUTPUT = 20_000
MAX_TOKENS = 2048
# (x+)+, (x*)*, (x+)*, (a|a)+ style patterns can take forever on some inputs.
NESTED_QUANTIFIER = re.compile(r"\((?:[^()\\]|\\.)*[+*}]\)[+*{]")

JUDGE_PROMPT = (
    "You grade an answer against a reference answer. Reply with one number from 1 to 5 and "
    "nothing else: 5 = same meaning as the reference and correct, 1 = wrong or unrelated.\n\n"
    "Question:\n{prompt}\n\nReference answer:\n{reference}\n\nAnswer to grade:\n{output}"
)


def validate_checks(checks: list) -> list[dict]:
    out = []
    for c in checks:
        if not isinstance(c, dict) or c.get("type") not in CHECK_TYPES or not isinstance(c.get("value"), str):
            raise AppError("INVALID_CHECK")
        value = c["value"]
        if not value or len(value) > MAX_PATTERN:
            raise AppError("INVALID_CHECK", reason="length")
        if c["type"] == "regex":
            if NESTED_QUANTIFIER.search(value):
                raise AppError("INVALID_CHECK", reason="slow_pattern")
            try:
                re.compile(value)
            except re.error as e:
                raise AppError("INVALID_CHECK", reason="regex", detail=str(e)[:100]) from e
        out.append({"type": c["type"], "value": value})
    return out


def run_checks(output: str, checks: list[dict]) -> tuple[float | None, list[dict]]:
    """(share of checks passed, per-check results). None when there are no checks."""
    if not checks:
        return None, []
    text_ = output[:MAX_CHECKED_OUTPUT]
    results = []
    for c in checks:
        v = c["value"]
        if c["type"] == "contains":
            ok = v.casefold() in text_.casefold()
        elif c["type"] == "exact":
            ok = " ".join(text_.split()).casefold() == " ".join(v.split()).casefold()
        else:
            ok = re.search(v, text_, re.IGNORECASE) is not None
        results.append({**c, "passed": ok})
    return round(sum(r["passed"] for r in results) / len(results), 3), results


def parse_judge(reply: str) -> float | None:
    m = re.search(r"\b([1-5])(?:\.\d+)?\b", THINK_BLOCK.sub("", reply))
    return float(m.group(1)) if m else None


class EvalRunner:
    """One asyncio task per run. Progress is kept in memory."""

    def __init__(self, engine_fn, translator_fn=None, llama_fn=None):
        self._engine = engine_fn
        self._translator = translator_fn  # Lao pivot runs
        self._llama = llama_fn  # the built-in engine, for targets "llamacpp" (a My AI file)
        self.progress: dict[str, dict] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def start(self, run_id: str) -> None:
        self.progress[run_id] = {"done": 0, "total": 0, "model": None}
        self._tasks[run_id] = asyncio.create_task(self._run(run_id))

    def cancel(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        if task:
            task.cancel()
        return task is not None

    def shutdown(self) -> None:
        for task in self._tasks.values():
            task.cancel()

    async def wait(self, run_id: str) -> None:
        task = self._tasks.get(run_id)
        if task:
            await asyncio.gather(task, return_exceptions=True)

    def _finish(self, run_id: str, status: str, error: dict | None = None) -> None:
        with Session(self._engine()) as s:
            run = s.get(EvalRun, run_id)
            if run:
                run.status, run.finished_at = status, now()
                run.error_json = json.dumps(error) if error else None
                s.add(run)
                s.commit()

    async def _answer(self, provider, model: str, prompt: str) -> tuple[str, int, float | None]:
        from .repetition import repeating_tail, trimmed

        started = time.monotonic()
        out, tps, unchecked = "", None, 0
        async for ev in provider.stream_chat(
            model, [{"role": "user", "content": prompt}], ChatParams(max_tokens=MAX_TOKENS)
        ):
            out += ev.text
            unchecked += len(ev.text)
            if unchecked >= 64:
                # a model stuck in a loop: stop it there (the answer keeps one copy)
                unchecked = 0
                period = repeating_tail(out)
                if period:
                    out = trimmed(out, period)
                    break
            if ev.done:
                tps = ev.tokens_per_sec
                if tps is None and ev.completion_tokens:
                    seconds = time.monotonic() - started
                    tps = ev.completion_tokens / seconds if seconds > 0 else None
        return THINK_BLOCK.sub("", out).strip(), int((time.monotonic() - started) * 1000), tps

    async def _run(self, run_id: str) -> None:
        try:
            with Session(self._engine()) as s:
                run = s.get(EvalRun, run_id)
                if run is None:
                    return
                targets = json.loads(run.models_json)
                judge = json.loads(run.judge_json) if run.judge_json else None
                pivot = run.pivot_lang
                items = list(
                    s.exec(select(EvalItem).where(EvalItem.set_id == run.set_id).order_by(col(EvalItem.ordinal)))
                )
                plan = [(t, i.id, i.prompt, i.reference, json.loads(i.checks_json)) for t in targets for i in items]
            self.progress[run_id] = {"done": 0, "total": len(plan), "model": None}
            last = None
            for target, item_id, prompt, _reference, checks in plan:
                key = (target["provider"], target["model"])
                if key != last:
                    if last:
                        await self._unload(*last)
                    last = key
                    self.progress[run_id]["model"] = target["model"]
                label = f"{target['model']} · pivot {pivot}" if pivot else target["model"]
                result = EvalResult(
                    run_id=run_id, item_id=item_id, model=label, provider=target["provider"], prompt=prompt
                )
                try:
                    # inside: a model that is gone (e.g. a My AI file deleted) is that answer's error
                    with Session(self._engine()) as s:
                        provider = self._provider(s, target["provider"], target["model"])
                    if pivot and is_lao(prompt):
                        result.output, result.latency_ms, tps = await self._pivot_answer(
                            provider, target["model"], prompt, pivot
                        )
                    else:
                        result.output, result.latency_ms, tps = await self._answer(provider, target["model"], prompt)
                    result.tokens_per_sec = round(tps, 1) if tps else None
                    score, detail = run_checks(result.output, checks)
                    result.auto_score, result.checks_json = (
                        score,
                        json.dumps(detail, ensure_ascii=False) if detail else None,
                    )
                except AppError as e:
                    result.error_code = e.code
                with Session(self._engine()) as s:
                    s.add(result)
                    s.commit()
                self.progress[run_id]["done"] += 1
            if last:
                await self._unload(*last)
            if judge:
                await self._judge(run_id, judge)
            self._finish(run_id, "done")
        except asyncio.CancelledError:
            self._finish(run_id, "cancelled")
            raise
        except Exception as e:  # never leave a run "running"
            log.exception("Evaluation run failed")
            self._finish(run_id, "error", {"code": "EVAL_FAILED", "params": {"detail": str(e)[:300]}})
        finally:
            self._tasks.pop(run_id, None)
            self.progress.pop(run_id, None)

    async def _pivot_answer(self, provider, model: str, prompt: str, lang: str) -> tuple[str, int, float | None]:
        """Lao prompt → pivot language → model → back to Lao. Latency includes both translations."""
        translator = self._translator()
        started = time.monotonic()
        question = await asyncio.to_thread(translator.translate, prompt, lang)
        answer, _ms, tps = await self._answer(provider, model, question)
        lao = await asyncio.to_thread(translator.translate, answer, "lo") if answer else ""
        return lao, int((time.monotonic() - started) * 1000), tps

    def _provider(self, session: Session, name: str, model: str):
        if name == "llamacpp":
            from . import myai as myai_service

            return myai_service.builtin_by_name(session, self._llama() if self._llama else None, model)
        return get_provider(name, session)

    async def _unload(self, provider_name: str, model: str) -> None:
        """Free VRAM before the next model. Best effort: some providers cannot unload."""
        if provider_name == "llamacpp":
            return  # one model at a time: the engine changes the model itself
        try:
            with Session(self._engine()) as s:
                provider = get_provider(provider_name, s)
            if provider.capabilities().can_unload:
                await provider.unload(model)
        except AppError:
            pass

    async def _judge(self, run_id: str, judge: dict) -> None:
        with Session(self._engine()) as s:
            provider = self._provider(s, judge["provider"], judge["model"])
            rows = list(
                s.exec(
                    select(EvalResult, EvalItem)
                    .join(EvalItem, EvalItem.id == EvalResult.item_id)  # type: ignore[arg-type]
                    .where(EvalResult.run_id == run_id, EvalItem.reference != "", col(EvalResult.error_code).is_(None))
                )
            )
            work = [(r.id, r.prompt, i.reference, r.output) for r, i in rows]
        self.progress[run_id]["model"] = judge["model"]
        for result_id, prompt, reference, output in work:
            try:
                reply = await provider.complete(
                    judge["model"],
                    [
                        {
                            "role": "user",
                            "content": JUDGE_PROMPT.format(prompt=prompt, reference=reference, output=output[:8000]),
                        }
                    ],
                    max_tokens=1024,
                )
            except AppError:
                continue
            with Session(self._engine()) as s:
                r = s.get(EvalResult, result_id)
                if r:
                    r.judge_score = parse_judge(reply)
                    s.add(r)
                    s.commit()


def mark_interrupted(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE eval_runs SET status='interrupted', finished_at=started_at WHERE status='running'"))


# A small starter set, created once; the user edits it (Lao, Thai, English).
STARTER = {
    "name": "Starter: Lao, Thai, English",
    "items": [
        {"prompt": "ນະຄອນຫຼວງຂອງລາວແມ່ນຫຍັງ? ຕອບສັ້ນໆ.", "reference": "ວຽງຈັນ", "language": "lo",
         "checks": [{"type": "contains", "value": "ວຽງຈັນ"}], "tags": ["facts"]},
        {"prompt": "ແປເປັນພາສາອັງກິດ: ຂ້ອຍມັກກິນເຂົ້າໜຽວກັບລາບ.", "reference": "I like to eat sticky rice with larb.",
         "language": "lo", "checks": [{"type": "contains", "value": "sticky rice"}], "tags": ["translation"]},
        {"prompt": "ຂຽນອີເມວສັ້ນໆເປັນພາສາລາວ ເພື່ອຂໍລາພັກວຽກມື້ອື່ນ ຍ້ອນບໍ່ສະບາຍ.", "reference": "", "language": "lo",
         "checks": [], "tags": ["writing"]},
        {"prompt": "เมืองหลวงของประเทศไทยคืออะไร ตอบสั้น ๆ", "reference": "กรุงเทพมหานคร", "language": "th",
         "checks": [{"type": "regex", "value": "กรุงเทพ|bangkok"}], "tags": ["facts"]},
        {"prompt": "แปลเป็นภาษาลาว: วันนี้อากาศร้อนมาก", "reference": "ມື້ນີ້ອາກາດຮ້ອນຫຼາຍ", "language": "th",
         "checks": [{"type": "contains", "value": "ຮ້ອນ"}], "tags": ["translation"]},
        {"prompt": "สรุปข้อดีของการใช้ AI ในเครื่องตัวเองเป็น 3 ข้อสั้น ๆ", "reference": "", "language": "th",
         "checks": [], "tags": ["writing"]},
        {"prompt": "What is 17 × 23? Reply with the number only.", "reference": "391", "language": "en",
         "checks": [{"type": "exact", "value": "391"}], "tags": ["math"]},
        {"prompt": "Name the river that forms much of the border between Laos and Thailand.", "reference": "The Mekong",
         "language": "en", "checks": [{"type": "contains", "value": "Mekong"}], "tags": ["facts"]},
        {"prompt": "Write a Python function that returns True if a string is a palindrome.", "reference": "",
         "language": "en", "checks": [{"type": "contains", "value": "def "}], "tags": ["code"]},
    ],
}  # fmt: skip
