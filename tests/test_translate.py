"""Lao pivot translation, with a fake translation model."""

import json
import time
from types import SimpleNamespace

import pytest
import respx

from app.errors import AppError
from app.services import evals as eval_service
from app.translate import service
from app.translate.service import Translator
from app.voice.models import MARKER, model_dir
from tests.test_chats_streaming import mock_ollama_reply, new_chat, parse_sse
from tests.test_evals import FakeModels


class FakeSp:
    def encode(self, text, out_type=str):
        return [text]

    def decode(self, tokens):
        return "".join(tokens)


class FakeModel:
    calls: list[str] = []

    def translate_batch(self, batch, **kw):
        out = []
        for [text] in batch:
            FakeModel.calls.append(text)
            target, _, body = text.partition("> ")
            out.append(SimpleNamespace(hypotheses=[[f"{target[2:].upper()}({body})"]]))
        return out


def fake_loader(path):
    return FakeModel(), FakeSp(), "cpu"


@pytest.fixture
def translator(client, cfg):
    t = Translator(cfg.data_dir / "models", loader=fake_loader)
    path = model_dir(cfg.data_dir / "models", "translate")
    path.mkdir(parents=True)
    (path / MARKER).write_text("ok")
    client.app.state.translator = t
    FakeModel.calls = []
    return t


def test_lao_detection_and_pieces():
    assert service.is_lao("ສະບາຍດີ ທຸກຄົນ") and service.is_lao("ຂ້ອຍໃຊ້ AI ທຸກມື້")
    assert not service.is_lao("Hello there") and not service.is_lao("สวัสดีครับ") and not service.is_lao("123")
    long = ("ນີ້ແມ່ນປະໂຫຍກ. " * 60).strip()
    parts = service.pieces(f"para one\n\n{long}")
    assert parts[0] == "para one" and all(len(p) <= service.MAX_PIECE_CHARS for p in parts) and len(parts) > 2


def test_translator(cfg):
    t = Translator(cfg.data_dir / "models", loader=fake_loader)
    with pytest.raises(AppError) as e:
        t.translate("ສະບາຍດີ", "en")
    assert e.value.code == "TRANSLATE_MODEL_MISSING"
    path = model_dir(cfg.data_dir / "models", "translate")
    path.mkdir(parents=True)
    (path / MARKER).write_text("ok")
    assert t.translate("ສະບາຍດີ\n\nໂຊກດີ", "en") == "EN(ສະບາຍດີ)\n\nEN(ໂຊກດີ)"
    assert t.status()["loaded"] and t.device == "cpu"
    with pytest.raises(AppError):
        t.translate("x", "fr")
    t._last_used = time.monotonic() - 100
    assert t.unload_if_idle(10) and not t.status()["loaded"]


@respx.mock
def test_chat_through_the_pivot(client, translator):
    route = mock_ollama_reply("Vientiane is the capital.")
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"pivot_lang": "en"})
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "ນະຄອນຫຼວງແມ່ນຫຍັງ?"}).text)
    names = [e for e, _ in events]
    assert names[0] == "translating" and "translated" in names
    assert events[1][1]["pivot"] == {"lang": "en", "question": "EN(ນະຄອນຫຼວງແມ່ນຫຍັງ?)"}
    sent = json.loads(route.calls[0].request.content)["messages"]
    assert sent[-1] == {"role": "user", "content": "EN(ນະຄອນຫຼວງແມ່ນຫຍັງ?)"}
    user, reply = client.get(f"/api/chats/{chat['id']}").json()["messages"]
    assert user["content"] == "ນະຄອນຫຼວງແມ່ນຫຍັງ?" and user["pivot"] == {"lang": "en", "pivot": "EN(ນະຄອນຫຼວງແມ່ນຫຍັງ?)"}
    assert reply["content"] == "LO(Vientiane is the capital.)"
    assert reply["pivot"] == {"lang": "en", "original": "Vientiane is the capital."}
    # The next turn gives the model the pivot-language texts of earlier turns.
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "ແລ້ວໄທເດ?"})
    sent = json.loads(route.calls[1].request.content)["messages"]
    assert [m["content"] for m in sent] == ["EN(ນະຄອນຫຼວງແມ່ນຫຍັງ?)", "Vientiane is the capital.", "EN(ແລ້ວໄທເດ?)"]
    # A question that is not Lao goes directly.
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "And Thailand?"}).text)
    assert "translating" not in [e for e, _ in events]


@respx.mock
def test_without_the_model_the_chat_answers_directly(client, cfg):
    client.app.state.translator = Translator(cfg.data_dir / "models", loader=fake_loader)  # not downloaded
    route = mock_ollama_reply("ok")
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"pivot_lang": "th"})
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "ສະບາຍດີ"}).text)
    start = next(d for e, d in events if e == "start")
    assert start["pivot"] == {"error": "TRANSLATE_MODEL_MISSING"}
    assert json.loads(route.calls[0].request.content)["messages"][-1]["content"] == "ສະບາຍດີ"
    assert client.patch(f"/api/chats/{chat['id']}", json={"pivot_lang": "fr"}).status_code == 422


def test_status_and_download(client, translator, monkeypatch):
    s = client.get("/api/translate").json()
    assert s["license"] == "Apache-2.0" and s["downloaded"] is True and s["size_bytes"] > 2_900_000_000
    started = []
    monkeypatch.setattr(client.app.state.downloads, "start", lambda kind, size: started.append(kind))
    client.post("/api/translate/download")
    assert started == ["translate"]


def test_eval_run_through_the_pivot(client, translator, monkeypatch):
    FakeModels.unloaded, FakeModels.order = [], []
    monkeypatch.setattr(eval_service, "get_provider", lambda name, session: FakeModels())
    s = client.post(
        "/api/evals/sets", json={"name": "lao", "items": [{"prompt": "ນະຄອນຫຼວງ?"}, {"prompt": "Capital?"}]}
    ).json()
    run = client.post(
        "/api/evals/runs",
        json={"set_id": s["id"], "targets": [{"provider": "ollama", "model": "m"}], "pivot_lang": "en"},
    ).json()
    assert run["pivot_lang"] == "en"
    end = time.monotonic() + 10
    while (r := client.get(f"/api/evals/runs/{run['id']}").json())["status"] == "running" and time.monotonic() < end:
        time.sleep(0.05)
    by = {x["prompt"]: x for x in r["results"]}
    assert by["ນະຄອນຫຼວງ?"]["model"] == "m · pivot en"
    assert by["ນະຄອນຫຼວງ?"]["output"] == "LO(m says ວຽງຈັນ)"  # translated question in, answer back to Lao
    assert by["Capital?"]["output"] == "m says ວຽງຈັນ"  # not Lao: asked directly
    assert "<2en> ນະຄອນຫຼວງ?" in FakeModel.calls


def test_one_message_is_translated_and_not_saved(client, translator):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Chat, Message

    with Session(get_engine()) as s:
        chat = Chat(title="t")
        s.add(chat)
        s.flush()
        m = Message(chat_id=chat.id, role="assistant", content="สวัสดี")
        s.add(m)
        s.commit()
        mid = m.id
    out = client.post(f"/api/messages/{mid}/translate", json={"to": "lo"}).json()
    assert out == {"to": "lo", "text": "LO(สวัสดี)"}
    with Session(get_engine()) as s:
        assert s.get(Message, mid).content == "สวัสดี"
    assert client.post(f"/api/messages/{mid}/translate", json={"to": "fr"}).status_code == 422
    assert client.post("/api/messages/nope/translate", json={"to": "lo"}).status_code == 404
