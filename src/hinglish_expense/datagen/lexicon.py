"""Vocabulary for synthetic messages: items with realistic price ranges, and phrasing pieces.

Written from general knowledge of Indian spending plus the style statistics of
real chats (data/private/style_stats.json, data/derived/noise_model.json),
NOT from the test-set scenarios (PLAN.md D13).
"""

from __future__ import annotations

from ..schema import Category

# category -> [(item phrase, min price, max price, weight)]
ITEMS: dict[Category, list[tuple[str, int, int, float]]] = {
    Category.FOOD: [("chai", 10, 40, 3), ("coffee", 20, 250, 1.5), ("samosa", 10, 60, 1.5),
                    ("lunch", 80, 600, 2.5), ("dinner", 150, 3000, 2.5), ("nashta", 30, 200, 1),
                    ("khana", 80, 800, 1.5), ("pizza", 200, 900, 1), ("biryani", 150, 500, 1),
                    ("maggi", 20, 80, 0.7), ("momos", 40, 200, 0.8), ("zomato order", 150, 900, 1.2),
                    ("swiggy", 150, 900, 1), ("cold drink", 20, 100, 0.8), ("juice", 30, 120, 0.6),
                    ("snacks", 20, 300, 1), ("thali", 80, 350, 0.6), ("ice cream", 30, 250, 0.5)],
    Category.GROCERIES: [("sabzi", 30, 400, 2), ("doodh", 25, 120, 1.5), ("milk", 25, 120, 1),
                         ("groceries", 200, 4000, 1.5), ("kirana", 100, 2500, 1), ("atta", 150, 600, 0.6),
                         ("eggs", 40, 150, 0.6), ("fruits", 50, 500, 0.8), ("blinkit order", 150, 1500, 0.8)],
    Category.TRANSPORT: [("auto", 20, 300, 2.5), ("cab", 100, 900, 1.5), ("uber", 100, 900, 1.2),
                         ("ola", 100, 800, 0.8), ("rapido", 30, 250, 0.8), ("metro", 10, 100, 1.2),
                         ("bus", 10, 80, 0.8), ("parking", 10, 100, 0.6), ("toll", 40, 300, 0.4)],
    Category.FUEL: [("petrol", 100, 3000, 2.5), ("diesel", 500, 4000, 0.6), ("cng", 100, 800, 0.5)],
    Category.SHOPPING: [("shirt", 300, 2500, 1), ("jeans", 600, 3000, 0.8), ("shoes", 500, 6000, 0.8),
                        ("earphones", 300, 3000, 0.6), ("charger", 200, 1500, 0.6),
                        ("phone cover", 100, 600, 0.5), ("bedsheet", 300, 1500, 0.4), ("kurta", 400, 2500, 0.5)],
    Category.BILLS: [("recharge", 149, 999, 2), ("mobile recharge", 149, 999, 1), ("wifi bill", 400, 1500, 1),
                     ("bijli bill", 300, 4000, 1), ("electricity bill", 300, 4000, 0.8),
                     ("netflix", 149, 649, 0.6), ("spotify", 59, 199, 0.4), ("gas cylinder", 800, 1200, 0.6)],
    Category.RENT: [("rent", 4000, 30000, 1.5), ("kiraya", 3000, 25000, 0.8), ("pg rent", 5000, 15000, 0.6),
                    ("maintenance", 500, 4000, 0.5)],
    Category.HEALTH: [("dawai", 50, 1500, 1.5), ("medicine", 50, 1500, 1), ("doctor fees", 200, 1500, 0.8),
                      ("gym fees", 500, 3000, 0.6), ("blood test", 300, 2500, 0.5)],
    Category.ENTERTAINMENT: [("movie", 150, 800, 1.5), ("movie tickets", 300, 1500, 1),
                             ("concert", 500, 5000, 0.4), ("bowling", 300, 1200, 0.3), ("game", 200, 3000, 0.4)],
    Category.TRAVEL: [("train ticket", 200, 3000, 1.2), ("flight", 2500, 15000, 0.8), ("hotel", 1000, 8000, 0.8),
                      ("bus ticket", 300, 2000, 0.6), ("trip", 2000, 20000, 0.5)],
    Category.EDUCATION: [("books", 200, 2000, 1), ("course", 500, 10000, 0.6), ("stationery", 50, 500, 0.6),
                         ("exam fees", 500, 3000, 0.5)],
    Category.PERSONAL: [("haircut", 100, 500, 1.2), ("salon", 200, 2000, 0.7), ("laundry", 100, 600, 0.6),
                        ("press wala", 30, 200, 0.4)],
    Category.GIFTS: [("gift", 200, 3000, 1), ("shagun", 101, 2100, 0.6), ("birthday gift", 300, 3000, 0.6),
                     ("donation", 51, 1100, 0.4)],
    Category.OTHER: [("courier", 50, 400, 0.6), ("xerox", 5, 100, 0.5), ("fine", 100, 2000, 0.3)],
}
CATEGORY_WEIGHTS = {Category.FOOD: 6, Category.GROCERIES: 3, Category.TRANSPORT: 3.5, Category.FUEL: 1.5,
                    Category.SHOPPING: 1.5, Category.BILLS: 1.5, Category.RENT: 0.6, Category.HEALTH: 1,
                    Category.ENTERTAINMENT: 1, Category.TRAVEL: 0.7, Category.EDUCATION: 0.5,
                    Category.PERSONAL: 0.8, Category.GIFTS: 0.5, Category.OTHER: 0.3}

# (date phrase, days back) — phrase words are all resolver-known; days computed by the resolver
DATES_RELATIVE = [("kal", 1, 6), ("aaj", 0, 3), ("parso", 2, 1.5), ("kal raat", 1, 1), ("aaj subah", 0, 0.7),
                  ("yesterday", 1, 1.2), ("today", 0, 0.8), ("kal shaam", 1, 0.5), ("parson", 2, 0.5)]
WEEKDAY_WORDS = {0: ["monday", "somvar"], 1: ["tuesday", "mangalvar"], 2: ["wednesday", "budhvar"],
                 3: ["thursday", "guruvar"], 4: ["friday", "shukravar"], 5: ["saturday", "shanivar"],
                 6: ["sunday", "ravivar", "itvaar"]}

CURRENCY_BEFORE = ["rs ", "Rs ", "₹", "rs. ", "INR "]
CURRENCY_AFTER = [" rs", " rupaye", " rupees", "/-", " rs.", " rupay"]

NAMES = ["Rahul", "Amit", "Priya", "Neha", "Rohit", "Sneha", "Vikas", "Pooja", "Arjun", "Kavya"]

# v2: multi-word item phrases people actually write (qualifier + thing). Same tuple shape as ITEMS.
QUALIFIED: dict[Category, list[tuple[str, int, int, float]]] = {
    Category.FOOD: [("office lunch", 100, 400, 1), ("team dinner", 800, 4000, 1), ("dominos pizza", 250, 900, 1),
                    ("canteen khana", 50, 200, 1), ("late night maggi", 30, 120, 0.5), ("chai nashta", 40, 200, 1),
                    ("birthday cake", 400, 1500, 0.7), ("mess fees", 2000, 4500, 0.5)],
    Category.GROCERIES: [("monthly ration", 1500, 6000, 1), ("sabzi fruits", 100, 600, 1), ("dmart groceries", 500, 4000, 1)],
    Category.TRANSPORT: [("auto ride", 30, 300, 1), ("uber ride", 120, 900, 1), ("metro card recharge", 100, 1000, 0.8),
                         ("airport cab", 500, 1500, 0.7), ("bike parking", 10, 60, 0.5)],
    Category.FUEL: [("bike petrol", 100, 600, 1), ("car petrol", 1000, 4000, 1), ("scooty petrol", 100, 500, 1)],
    Category.SHOPPING: [("amazon order", 200, 4000, 1), ("flipkart order", 200, 4000, 1), ("new shoes", 800, 5000, 0.7),
                        ("phone case", 150, 600, 0.6)],
    Category.BILLS: [("jio recharge", 199, 999, 1), ("airtel recharge", 199, 999, 1), ("dth recharge", 200, 600, 0.6),
                     ("water bill", 200, 900, 0.6), ("broadband bill", 500, 1500, 0.6)],
    Category.HEALTH: [("eye checkup", 300, 1500, 0.6), ("dental checkup", 300, 2000, 0.6), ("protein powder", 1500, 4000, 0.5)],
    Category.ENTERTAINMENT: [("movie tickets", 300, 1500, 1), ("match tickets", 500, 4000, 0.6), ("bowling game", 300, 1200, 0.5)],
    Category.TRAVEL: [("goa trip", 5000, 25000, 0.7), ("hotel booking", 1500, 8000, 1), ("train tickets", 300, 3000, 1)],
    Category.EDUCATION: [("college fees", 10000, 80000, 0.7), ("tuition fees", 1000, 6000, 0.8), ("exam form", 300, 1500, 0.5)],
    Category.PERSONAL: [("beard trim", 50, 200, 0.7), ("hair spa", 500, 2000, 0.5), ("dry cleaning", 150, 800, 0.7)],
    Category.GIFTS: [("wedding shagun", 501, 5100, 0.8), ("birthday present", 300, 3000, 0.8)],
    Category.OTHER: [("bike service", 400, 2500, 0.8), ("courier charges", 50, 400, 0.6)],
}
# (first, second) category pairs that naturally share one amount: "chai samosa 60",
# "scooty and petrol 465", "movie and popcorn 700". Odd pairs ("toll & haircut") are left out.
COMPOUND_PAIRS = [(Category.FOOD, Category.FOOD), (Category.GROCERIES, Category.GROCERIES),
                  (Category.TRANSPORT, Category.FUEL), (Category.FUEL, Category.TRANSPORT),
                  (Category.ENTERTAINMENT, Category.FOOD), (Category.FOOD, Category.TRANSPORT),
                  (Category.PERSONAL, Category.PERSONAL), (Category.SHOPPING, Category.SHOPPING),
                  (Category.GROCERIES, Category.FOOD)]
COMPOUND_WEIGHTS = [4, 2, 1, 1, 1, 1, 0.5, 1, 1]
# no comma: commas already separate items, so "dinner, ola 3600" would be ambiguous even to a person
COMPOUND_JOINERS = [" and ", " aur ", " + ", " & ", " "]
