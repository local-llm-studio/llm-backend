"""General data mix (Phase 16 item 131): "replay" against forgetting.

Fine-tuning on one kind of data makes a model worse at what it could already do (catastrophic
forgetting); the usual remedy is to mix some general data back in. Here that data is the model's
own: a chat model the user picks (normally the base model's installed version in LM Studio or
Ollama) answers the general prompts below once; those answers are kept in
<AI folder>/datasets/mix/general.jsonl (not a training source, not in the example bank). When a run
asks for a share (10% or 20%), training/prepare.py adds that many of them to the train split only
(never to val or test, so the measured scores stay about the AI's own data). Training on the
model's own answers keeps it close to how it already answers general questions (self-distillation
replay), with no outside dataset and no license question.

These prompts are different from the forgetting check's questions, which measure the effect.
"""

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..errors import AppError
from ..models import now

log = logging.getLogger(__name__)

MIX_FILE = "datasets/mix/general.jsonl"
SHARES = (0.0, 0.1, 0.2)
ANSWER_TOKENS = 800

PROMPTS: list[str] = [
    # English
    "A train leaves at 9:40 and the trip takes 2 hours 35 minutes. When does it arrive?",
    "Write a short, polite email asking a colleague to move a meeting to Friday.",
    "Explain in simple words why the sky is blue.",
    "List four ways to save electricity at home.",
    "Summarize in two sentences: Regular exercise improves sleep, mood and energy, and lowers the risk of "
    "many diseases.",
    "What is the difference between weather and climate?",
    "Turn this into a bullet list: buy rice, call the bank, pick up the children, pay the water bill.",
    "If a shop sells 3 pens for 9,000 kip, how much do 7 pens cost?",
    "Give three tips for learning a new language.",
    "Rewrite this sentence to be more formal: hey, can u send me the file asap?",
    "Explain what a password manager is and why it helps.",
    "What should I check before signing a rental contract?",
    "Write a haiku about rain.",
    "Explain the difference between 'their', 'there' and 'they're' with one example each.",
    "How do I make a simple weekly budget?",
    "Which is heavier: a kilogram of cotton or a kilogram of iron? Explain.",
    # Thai
    "อธิบายสั้น ๆ ว่าทำไมต้องล้างมือก่อนกินข้าว",
    "เขียนข้อความขอบคุณลูกค้าที่ซื้อสินค้าจากร้านของเรา",
    "ถ้าซื้อของ 250 บาท จ่ายไป 1,000 บาท จะได้เงินทอนเท่าไร",
    "แนะนำวิธีจัดเวลาอ่านหนังสือสำหรับนักเรียน 3 ข้อ",
    "สรุปให้สั้น: การนอนหลับให้เพียงพอช่วยให้สมองจำได้ดีขึ้นและอารมณ์ดีขึ้น",
    "อธิบายความแตกต่างระหว่างไวรัสกับแบคทีเรียแบบง่าย ๆ",
    "เขียนรายการของที่ต้องเตรียมก่อนเดินทางไกล",
    "แปลเป็นภาษาอังกฤษ: วันนี้อากาศดีมาก",
    "ทำไมเราควรสำรองไฟล์สำคัญไว้หลายที่",
    "ช่วยเขียนประโยคเชิญเพื่อนมางานวันเกิดแบบสุภาพ",
    "รถวิ่ง 60 กิโลเมตรต่อชั่วโมง 3 ชั่วโมงจะได้ระยะทางเท่าไร",
    "บอกข้อดีและข้อเสียของการทำงานที่บ้านอย่างละ 2 ข้อ",
    # Lao
    "ອະທິບາຍສັ້ນໆວ່າເປັນຫຍັງຄວນດື່ມນ້ຳໃຫ້ພຽງພໍໃນແຕ່ລະມື້",
    "ຂຽນຂໍ້ຄວາມຂອບໃຈໝູ່ທີ່ຊ່ວຍເຫຼືອເຮົາ",
    "ຖ້າຊື້ເຂົ້າ 3 ກິໂລ ກິໂລລະ 15,000 ກີບ ຕ້ອງຈ່າຍທັງໝົດເທົ່າໃດ",
    "ແນະນຳວິທີປະຢັດເງິນ 3 ຂໍ້",
    "ສະຫຼຸບໃຫ້ສັ້ນ: ການອອກກຳລັງກາຍເປັນປະຈຳຊ່ວຍໃຫ້ຮ່າງກາຍແຂງແຮງ ແລະ ນອນຫຼັບດີຂຶ້ນ",
    "ອະທິບາຍວ່າອິນເຕີເນັດແມ່ນຫຍັງ ແບບງ່າຍໆ",
    "ຂຽນລາຍການສິ່ງທີ່ຕ້ອງກຽມກ່ອນໄປໂຮງຮຽນ",
    "ແປເປັນພາສາອັງກິດ: ຂ້ອຍມັກກິນເຂົ້າໜຽວ",
    "ເປັນຫຍັງເຮົາຄວນລ້າງມືກ່ອນກິນເຂົ້າ",
    "ຊ່ວຍຂຽນປະໂຫຍກເຊີນໝູ່ມາກິນເຂົ້າແລງແບບສຸພາບ",
    "ລົດແລ່ນ 50 ກິໂລແມັດຕໍ່ຊົ່ວໂມງ 2 ຊົ່ວໂມງຈະໄດ້ໄລຍະທາງເທົ່າໃດ",
    "ບອກຂໍ້ດີ ແລະ ຂໍ້ເສຍຂອງການໃຊ້ໂທລະສັບມືຖືຢ່າງລະ 2 ຂໍ້",
]


def mix_path(folder: Path) -> Path:
    return folder / MIX_FILE


def read_mix(folder: Path) -> list[dict[str, Any]]:
    path = mix_path(folder)
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def status(folder: Path) -> dict[str, Any]:
    rows = read_mix(folder)
    return {
        "rows": len(rows),
        "prompts": len(PROMPTS),
        "model": (rows[0].get("meta") or {}).get("source_model") if rows else None,
    }


@dataclass
class MixJob:
    ai_id: str
    model: str
    total: int
    done: int = 0
    state: str = "running"  # running | done | failed | cancelled
    error: str | None = None
    started_at: str = field(default_factory=lambda: now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GeneralMix:
    """One answering job at a time (it uses one of the user's chat models)."""

    def __init__(self) -> None:
        self.job: MixJob | None = None
        self._task: asyncio.Task | None = None

    def busy(self) -> bool:
        return self.job is not None and self.job.state == "running"

    def start(self, ai_id: str, folder: Path, provider, model: str) -> MixJob:
        if self.busy():
            raise AppError("GENERAL_MIX_BUSY", 409)
        self.job = MixJob(ai_id, f"{provider.name}:{model}", len(PROMPTS))
        self._task = asyncio.create_task(self._run(self.job, folder, provider, model))
        return self.job

    def cancel(self) -> None:
        if self.busy() and self._task:
            self._task.cancel()

    async def _run(self, job: MixJob, folder: Path, provider, model: str) -> None:
        out: list[dict[str, Any]] = []
        try:
            for prompt in PROMPTS:
                messages = [{"role": "user", "content": prompt}]
                answer = (await provider.complete(model, messages, max_tokens=ANSWER_TOKENS)).strip()
                if answer:
                    out.append({"messages": [*messages, {"role": "assistant", "content": answer}],
                                "meta": {"source_kind": "replay", "source_model": job.model}})  # fmt: skip
                job.done += 1
            if not out:
                raise AppError("GENERAL_MIX_EMPTY", 502, model=model)
            path = mix_path(folder)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
            job.state = "done"
        except asyncio.CancelledError:
            job.state = "cancelled"
        except AppError as e:
            job.state, job.error = "failed", e.code
        except Exception as e:  # noqa: BLE001 - the model or the network: say so
            log.warning("General data mix failed: %s", e)
            job.state, job.error = "failed", "GENERAL_MIX_FAILED"
