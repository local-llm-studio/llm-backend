"""Lao pivot translation (Phase 7 item 37), behind the `translate` extra.

Lao text is translated to a pivot language (English or Thai), the chat model answers in the
pivot language, and the answer is translated back to Lao. The translation model is
MADLAD-400-3B-MT (Apache-2.0) as an int8 CTranslate2 conversion, downloaded only when the user
asks. Errors add up across the steps; the evaluation suite can compare pivot and direct answers.
"""
