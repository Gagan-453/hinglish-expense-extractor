import datetime as dt
import hashlib
import hmac
import json

from hinglish_expense.bot.core import IST, Bot, money
from hinglish_expense.bot.store import Store
from hinglish_expense.bot.telegram import Telegram
from hinglish_expense.bot.wa_cloud import WhatsApp, text_messages, valid_signature
from hinglish_expense.schema import Extraction

ANSWERS = {
    "250 ka petrol, 80 chai": {"is_expense": True, "items": [
        {"amount": "250", "item": "petrol", "category": "fuel"},
        {"amount": "80", "item": "chai", "category": "food"}]},
    "kal dinner 1.2k, 4 logo mein split": {"is_expense": True, "items": [
        {"amount": "1.2k", "item": "dinner", "category": "food", "date": "kal",
         "split": {"people": "4", "includes_me": True}}]},
    "Rahul ne 500 diye": {"is_expense": False, "items": []},
    "made up 999": {"is_expense": True, "items": [{"amount": "999", "item": "ghost", "category": "other"}]},
    "kuch 300": {"is_expense": True, "items": [{"amount": "kuch", "item": "300", "category": "other"}]},
}


class Fake:
    name = "fake"

    def extract(self, text):
        if text not in ANSWERS:
            raise ValueError("invalid")
        return Extraction.model_validate(ANSWERS[text])


NOW = dt.datetime(2026, 12, 12, 20, 0, tzinfo=IST)


def bot():
    return Bot(Store(":memory:"), Fake())


def test_logs_two_items_and_summarises():
    b = bot()
    r = b.handle("u", "250 ka petrol, 80 chai", NOW)
    assert "Logged 2" in r and "₹250 petrol · fuel · today" in r
    s = b.handle("u", "today", NOW)
    assert s.startswith("Today: ₹330 (2 expenses)") and "fuel: ₹250" in s


def test_split_shows_share_and_yesterday():
    r = bot().handle("u", "kal dinner 1.2k, 4 logo mein split", NOW)
    assert "₹300 (your share of ₹1,200) dinner · food · yesterday" in r


def test_not_expense_and_errors_are_not_stored():
    b = bot()
    assert b.handle("u", "Rahul ne 500 diye", NOW).startswith("Not logged")
    assert b.handle("u", "gibberish", NOW).startswith("Sorry")
    assert "couldn't read that reliably" in b.handle("u", "made up 999", NOW)   # ungrounded span
    assert b.handle("u", "last", NOW) == "No expenses yet."


def test_unparseable_amount_is_reported_not_logged():
    b = bot()
    assert "Couldn't read the amount" in b.handle("u", "kuch 300", NOW)
    assert b.handle("u", "last", NOW) == "No expenses yet."


def test_undo_removes_whole_last_message_only():
    b = bot()
    b.handle("u", "kal dinner 1.2k, 4 logo mein split", NOW)
    b.handle("u", "250 ka petrol, 80 chai", NOW)
    assert b.handle("u", "undo", NOW) == "Removed: ₹250 petrol, ₹80 chai"
    assert "dinner" in b.handle("u", "last", NOW)
    b.handle("u", "undo", NOW)
    assert b.handle("u", "undo", NOW) == "Nothing to undo."


def test_users_are_separate_and_export_is_csv():
    b = bot()
    b.handle("a", "250 ka petrol, 80 chai", NOW)
    assert b.handle("b", "month", NOW) == "December: nothing logged."
    csv = b.handle("a", "/export", NOW)
    assert csv.splitlines()[0] == "date,item,category,amount,my_share,flags"
    assert "2026-12-12,petrol,fuel,250,250," in csv


def test_week_starts_monday():
    b = bot()
    b.handle("u", "kal dinner 1.2k, 4 logo mein split", NOW)            # Fri 11 Dec
    assert b.handle("u", "week", NOW).startswith("This week: ₹300")


def test_money_format():
    from decimal import Decimal
    assert money(Decimal("1200")) == "₹1,200" and money(Decimal("333.33")) == "₹333.33"


def test_whatsapp_signature_and_payload():
    body = b'{"x": 1}'
    sig = "sha256=" + hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    assert valid_signature(body, sig, "secret")
    assert not valid_signature(body, sig, "other") and not valid_signature(body, None, "secret")
    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"id": "m1", "from": "919000000000", "timestamp": "1765549800", "type": "text", "text": {"body": "hi"}},
        {"id": "m2", "from": "919000000000", "timestamp": "1765549800", "type": "image"}]}}]}]}
    assert text_messages(payload) == [("m1", "919000000000", "hi", 1765549800)]


def test_whatsapp_dedupes_and_ignores_strangers():
    sent = []
    wa = WhatsApp("t", "p", "v", "s", {"919000000000"}, bot())
    wa.send = lambda to, text: sent.append((to, text))
    msg = lambda mid, frm: {"entry": [{"changes": [{"value": {"messages": [
        {"id": mid, "from": frm, "timestamp": "1765549800", "type": "text", "text": {"body": "help"}}]}}]}]}
    wa.process(msg("m1", "919000000000"))
    wa.process(msg("m1", "919000000000"))          # Meta retry
    wa.process(msg("m2", "911111111111"))          # not allowed
    assert len(sent) == 1 and sent[0][0] == "919000000000"


def test_telegram_allowlist():
    tg = Telegram("t", {"42"}, bot())
    upd = lambda chat: {"update_id": 1, "message": {"chat": {"id": chat}, "date": 1765549800, "text": "help"}}
    assert "private bot" in tg.reply_to(upd(7))[1]
    assert tg.reply_to(upd(42))[1].startswith("Send expenses")
    assert tg.reply_to({"update_id": 2, "message": {"chat": {"id": 42}, "date": 1}}) is None
