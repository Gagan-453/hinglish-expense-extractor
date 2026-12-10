# Annotation guidelines (v0.2)

How to write the gold label (`Extraction`) for a message. The same rules apply
to human labels *and* to synthetic data, so the model is trained and tested
against one consistent convention. When a new ambiguous case comes up, add a
rule here, with an example, before labelling further.

Changes since v0.1 are marked **(v0.2)**. Rules marked *(default)* were chosen
by Claude where the user has not decided yet; change them before labelling a lot.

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
  - amount: `"250"` not `"250 ka"`; keep multipliers: `"2.5k"`, `"do hazaar"`, `"1.5 lakh"`.
  - item: the thing bought, without verbs or postpositions: `"chai"` not `"chai pe"`.
  - date: just the date words: `"kal"`, `"pichle somvar"`, `"5 tareekh"`; drop `ko`/`pe`.
- **(v0.2) Currency markers are outside the amount span**: `"rs 250"`, `"₹250"`,
  `"250 rupaye"`, `"250/-"` all → `"250"`.
- **(v0.2) "k" right after a number means thousand** and is part of the span
  (`"2k"`). If the writer clearly means "ke" ("800 k liye bhai"), the span is
  `"800"`; if you can't tell, mark the message **unsure**.

## 2. One record per amount
- Each separately stated amount is one item. "250 ka petrol aur 80 chai" → 2 items.
- Several things sharing one amount are **one** item; copy the span covering
  them: "chai samosa 60" → item `"chai samosa"`.
- An amount with no item ("kal 500 gaye") → item is the shortest span that
  says what it was, or the record is skipped if there's nothing at all:
  `is_expense: true`, `items: []`.
- **(v0.2) Corrections** *(default)*: only the final value counts.
  "lunch 150, nahi 180 tha" → one item, amount `"180"`.
- **(v0.2) Ranges** *(default)*: "200-250 ka auto" → amount span `"200-250"`.
  The resolver correctly refuses ranges (the app asks the user), so in the
  labelling tool choose **[x] correctly unresolvable**.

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
future plans ("kal 500 ka recharge karna hai"), and **(v0.2)**:
- **Loans given** *(default)*: "Amit ko 500 udhaar diye" — the money comes back.
  But paying someone for something you consumed is an expense:
  "Rahul ko dinner ke 300 diye" → food, 300.
- **Refunds and cashback** *(default)*: "refund aa gaya 200 ka".
- **(found data) Not actually paid**: requests, prices quoted, ads, hypotheticals,
  habits or nostalgia ("rickshaw wala 500 maang raha hai", "bachpan me 20 rs me
  poora din"). An expense needs the writer (or their group) to have paid a
  specific amount for something.

## 7. Found public data (tweets) (v0.2)
- Tweets have no reliable send date. Label date spans as usual, but these
  examples are scored on **extracted spans only**, not on resolved dates.
- @handles and URLs are already replaced with `@user` / `<URL>`.

## 8. Open questions
- Should a loan or a refund be tracked by the app at all (as a separate type)?
- Messages listing a shared total plus "my share" both — which amount?
