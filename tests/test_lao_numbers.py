"""Lao number words for read-aloud. The expected words are an AI draft (see lao_numbers.py): a Lao
reader must confirm them; these tests keep the rules from changing by accident."""

from app.voice.lao_numbers import integer_words, number_words, numbers_to_words


def test_place_values_twenty_and_a_final_one():
    assert integer_words(0) == "ສູນ"
    assert integer_words(1) == "ໜຶ່ງ"
    assert integer_words(11) == "ສິບເອັດ"
    assert integer_words(20) == "ຊາວ"
    assert integer_words(21) == "ຊາວເອັດ"
    assert integer_words(101) == "ໜຶ່ງຮ້ອຍເອັດ"
    assert integer_words(2024) == "ສອງພັນຊາວສີ່"
    assert integer_words(15000) == "ໜຶ່ງໝື່ນຫ້າພັນ"
    assert integer_words(2_500_000) == "ສອງລ້ານຫ້າແສນ"


def test_written_forms():
    assert number_words("1,250") == "ໜຶ່ງພັນສອງຮ້ອຍຫ້າສິບ"
    assert number_words("3.5") == "ສາມ ຈຸດ ຫ້າ"
    # Lao digits, and the number set apart from the words around it
    assert numbers_to_words("ປີ໒໐໒໖") == "ປີ ສອງພັນຊາວຫົກ "
    # a very long digit run (an ID or phone number) is read digit by digit
    assert numbers_to_words("1234567890123456").strip().startswith("ໜຶ່ງ ສອງ ສາມ")


def test_the_lao_voice_gets_words_for_numbers():
    from app.voice.tts import prepare_text

    assert prepare_text("ມີ 21 ຄົນ") == "ມີ ຊາວເອັດ ຄົນ"
