"""A small local web app: type expense messages, see what the model read, and browse the month.

    uv run python -m hinglish_expense.web          # then open http://127.0.0.1:8000

Same pipeline and SQLite store as the chat bot (hinglish_expense.bot), so expenses logged from
WhatsApp/Telegram show up here too when HE_WEB_USER names that chat (e.g. "telegram:12345").
Standard library only: http.server + one HTML page, no web framework.
"""
