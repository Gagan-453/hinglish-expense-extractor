"""Write data/probes/probes_v1.jsonl: a small hand-written challenge set (written by Claude, not
the human test set) that targets suspected weak spots. Used to *diagnose* and to design training
data; the locked test split of the real messages stays the judge (PLAN.md D30).

Each probe: (kind, text, items) where items is a list of
(amount, item, category, date, split) with split = (people, includes_me) or None.
An empty list means "not an expense".
"""

import json
from pathlib import Path

REF = "2026-12-12"
OUT = Path(__file__).resolve().parents[1] / "data/probes/probes_v1.jsonl"

P = [
    # --- a split item followed by more items (no such pattern in data v1/v2)
    ("split_first", "dinner 1.2k, 4 logo mein split. aur 80 ki chai", [("1.2k", "dinner", "food", None, ("4", True)), ("80", "chai", "food", None, None)]),
    ("split_first", "cab 600 split with 2 friends, then 150 for coffee", [("600", "cab", "transport", None, ("2", False)), ("150", "coffee", "food", None, None)]),
    ("split_first", "pizza 900 teen log the, coke 120", [("900", "pizza", "food", None, ("teen", True)), ("120", "coke", "food", None, None)]),
    ("split_first", "kal movie 750 3 logo mein split kiya aur popcorn 300", [("750", "movie", "entertainment", "kal", ("3", True)), ("300", "popcorn", "food", "kal", None)]),
    ("split_first", "hotel 4000 aadha aadha kiya, train ticket 850", [("4000", "hotel", "travel", None, ("aadha aadha", True)), ("850", "train ticket", "travel", None, None)]),
    ("split_first", "groceries 2400 split between 4 of us\nmetro 60", [("2400", "groceries", "groceries", None, ("4", True)), ("60", "metro", "transport", None, None)]),
    ("split_first", "biryani 1500 5 dosto ke saath, aur auto 90", [("1500", "biryani", "food", None, ("5", False)), ("90", "auto", "transport", None, None)]),
    ("split_first", "rent 18000 split 3 ways and wifi 700", [("18000", "rent", "rent", None, ("3", True)), ("700", "wifi", "bills", None, None)]),
    ("split_last", "chai 40, dinner 1600 4 logo mein split", [("40", "chai", "food", None, None), ("1600", "dinner", "food", None, ("4", True))]),
    ("split_last", "petrol 500 aur bowling 1200 split with 3 friends", [("500", "petrol", "fuel", None, None), ("1200", "bowling", "entertainment", None, ("3", False))]),
    # --- own spend mixed with something that is not
    ("mixed", "Rahul ne 500 diye, maine 200 ki chai pi", [("200", "chai", "food", None, None)]),
    ("mixed", "got 1000 back from Neha, spent 350 on lunch", [("350", "lunch", "food", None, None)]),
    ("mixed", "Amit ne dinner pay kiya 2k, maine cab 300 diya", [("300", "cab", "transport", None, None)]),
    ("mixed", "phone 15k ka hai, abhi sirf cover liya 299", [("299", "cover", "shopping", None, None)]),
    ("mixed", "kal 2k ka shopping karna hai, aaj 120 ka juice piya", [("120", "juice", "food", "aaj", None)]),
    ("mixed", "salary aayi 45k, bijli bill 1800 bhara", [("1800", "bijli bill", "bills", None, None)]),
    ("mixed", "Priya ko 500 udhaar diye aur 60 ki maggi khayi", [("60", "maggi", "food", None, None)]),
    ("mixed", "refund mila 400, new charger 650 ka liya", [("650", "charger", "shopping", None, None)]),
    # --- someone else paid
    ("other_paid", "Rohan ne 1200 ka dinner pay kiya", []),
    ("other_paid", "mummy paid 3000 for the electrician", []),
    ("other_paid", "papa ne petrol dalwaya 2000 ka", []),
    ("other_paid", "Sneha booked the cab for 450", []),
    ("other_paid", "uska phone bill 999 aaya", []),
    ("other_paid", "boss ne treat di, 4k ka bill tha", []),
    # --- prices, offers, comparisons
    ("price", "yaha momos 80 ke hai", []),
    ("price", "flat 50% off, shoes 1499 only", []),
    ("price", "iphone 70k ka ho gaya ab", []),
    ("price", "uber is showing 450 right now", []),
    ("price", "pehle 30 ki chai thi ab 40 ki ho gayi", []),
    ("price", "gym membership 2500/month hai wahan", []),
    # --- plans, future, intentions
    ("plan", "kal 1500 ka gift lena hai", []),
    ("plan", "will book tickets for 2400 tonight", []),
    ("plan", "next week 5k ka trip plan hai", []),
    ("plan", "socha 800 ka headphone le lu", []),
    ("plan", "budget 300 rakhte hai dinner ka", []),
    ("plan", "rent 15000 due on 5th", []),
    # --- requests and reminders
    ("request", "bhai mera 400 bhej de", []),
    ("request", "pay me 250 for the movie", []),
    ("request", "tumhara share 600 hua, gpay kar dena", []),
    ("request", "can you send 2k, urgent", []),
    ("request", "reminder: 1200 maintenance pay karna", []),
    # --- received, refunds, income
    ("received", "500 cashback aaya", []),
    ("received", "refund of 1299 credited", []),
    ("received", "Ankit ne 300 return kar diye", []),
    ("received", "freelance ke 8k aaye aaj", []),
    ("received", "got 2000 as birthday money", []),
    # --- loans
    ("loan", "Vikas ko 3000 udhaar diye", []),
    ("loan", "borrowed 1500 from Kunal", []),
    ("loan", "Meena se 700 liye the", []),
    # --- questions and doubts
    ("question", "dinner kitne ka hua tha? 1200?", []),
    ("question", "was the cab 300 or 400?", []),
    ("question", "kya 500 mein ho jayega?", []),
    # --- numbers that are not money
    ("not_money", "train 7:40 pe hai", []),
    ("not_money", "1500 steps chal liye aaj", []),
    ("not_money", "room no 204 mein aa jao", []),
    ("not_money", "score 250 ho gaya", []),
    ("not_money", "otp 4821 hai", []),
    # --- plain own expenses (control: should stay correct)
    ("control", "250 ka petrol dala aaj, 80 chai", [("250", "petrol", "fuel", "aaj", None), ("80", "chai", "food", "aaj", None)]),
    ("control", "parso uber 340", [("340", "uber", "transport", "parso", None)]),
    ("control", "dedh hazaar ki shoes li", [("dedh hazaar", "shoes", "shopping", None, None)]),
    ("control", "paid 450 for movie tickets", [("450", "movie tickets", "entertainment", None, None)]),
    ("control", "doodh 60 sabzi 140", [("60", "doodh", "groceries", None, None), ("140", "sabzi", "groceries", None, None)]),
    ("control", "recharge kiya 299 ka", [("299", "recharge", "bills", None, None)]),
    ("control", "haircut 200", [("200", "haircut", "personal", None, None)]),
    ("control", "medicine 340 kal", [("340", "medicine", "health", "kal", None)]),
]


def record(i: int, kind: str, text: str, items: list) -> dict:
    gold_items = []
    for amount, item, cat, date, split in items:
        for span in (amount, item, date, split[0] if split else None):
            assert span is None or span in text, (text, span)
        gold_items.append({"amount": amount, "item": item, "category": cat, "date": date,
                           "split": {"people": split[0], "includes_me": split[1]} if split else None})
    return {"id": f"probe-v1-{i:03d}", "text": text, "ref_date": REF,
            "gold": {"is_expense": bool(gold_items), "items": gold_items},
            "source": "probe_v1_claude", "kind": kind}


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(record(i, *p), ensure_ascii=False) + "\n" for i, p in enumerate(P)))
    print(f"{len(P)} probes -> {OUT}")
