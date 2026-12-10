# Annotation guidelines (draft v0.1)

How to write the gold label (`Extraction`) for a message. The same rules apply
to human labels *and* to synthetic data, so the model is trained and tested
against one consistent convention. When a new ambiguous case comes up, add a
rule here, with an example, before labelling further.

## 0. Format

```json
{"is_expense": true,
 "items": [{"amount": "250", "item": "petrol", "category": "fuel", "date": "kal", "split": null}]}
```

## 1. Spans are copied, never rewritten
- `amount`, `item`, `date`, `split.people` must be copied **exactly** from the
  message (case and extra spaces may differ). Never normalise: write
  `"dedh sau"`, not `"150"`; keep typos (`"petorl"`).
- Take the **shortest span that carries the meaning**:
  - amount: `"250"` not `"250 ka"`; but keep units/multipliers: `"2.5k"`, `"do hazaar"`.
  - item: the thing bought, without verbs or postpositions: `"chai"` not `"chai pe"`.
  - date: just the date words: `"kal"`, `"pichle somvar"`, `"5 tareekh"`; drop `ko`/`pe` if possible.

## 2. One record per amount
- Each separately stated amount is one item. "250 ka petrol aur 80 chai" → 2 items.
- Several things sharing one amount are **one** item; copy the span covering
  them: "chai samosa 60" → item `"chai samosa"`.
- An amount with no item ("kal 500 gaye") → item is the shortest span that
  says what it was, or the record is skipped if there's nothing at all:
  `is_expense: true`, `items: []`. *(open question: revisit after data collection)*

## 3. Dates carry forward
- A date applies to every later item until another date appears.
  "kal 250 petrol, aur 80 chai" → both items get `"kal"`.
  "kal 250 petrol, aaj 80 chai" → `"kal"`, then `"aaj"`.
- No date anywhere → `null` (the resolver uses the message date).

## 4. Splits
- `split` only when the message says the cost was shared.
- `people` = span with the count; `includes_me` = does that count include the writer?
  - "400 ka dinner, 4 logo mein" → `{"people": "4", "includes_me": true}`
  - "teen dosto ke saath 900 ka pizza" → `{"people": "teen", "includes_me": false}`
  - "aadha aadha kiya" → `{"people": "aadha aadha", "includes_me": true}`
- `amount` is the **total** stated. If the message states only my share
  ("mera hissa 200"), that is the amount and there is no split.

## 5. Categories
`food` eating out, chai, snacks, delivery · `groceries` sabzi, doodh, kirana ·
`transport` auto, cab, metro, bus, parking · `fuel` petrol, diesel, CNG ·
`shopping` clothes, electronics, household items · `bills` recharge, electricity,
internet, subscriptions · `rent` rent, PG, maintenance · `health` medicine,
doctor, tests, gym · `entertainment` movies, events, outings · `travel`
out-of-town tickets, hotels, trips · `education` fees, books, courses ·
`personal` haircut, salon, laundry · `gifts` gifts, donations, shagun · `other`.

When two fit, prefer the more specific one (petrol → `fuel`, not `transport`).

## 6. Not an expense
`is_expense: false`, `items: []` for: greetings, questions ("kitna kharcha
hua?"), income ("salary aayi"), money received ("Rahul ne 200 wapas diye"),
future plans ("kal 500 ka recharge karna hai").

## 7. Open questions (decide when real data shows them)
- Refunds / corrections ("nahi 300 tha").
- Loans given ("Amit ko 500 udhaar diye") — expense or not?
- Ranges ("200-250 ke aas paas").
