# Expense bot (WhatsApp or Telegram)

Text the bot the way you'd text a friend; it logs the expense and replies with what it understood.

```
you:  kal raat dinner 1.2k, 4 logo mein split
bot:  Logged:
      • ₹300 (your share of ₹1,200) dinner · food · yesterday
      (reply undo to remove)
you:  week
bot:  This week: ₹970 (4 expenses)
        food: ₹380
        transport: ₹340
        fuel: ₹250
```

Commands: `today`, `week`, `month`, `last`, `undo`, `export` (CSV), `help`.

**Where things run.** Everything runs on your laptop: the model (llama-server), the bot, and the
SQLite database (`data/private/expenses.db`, git-ignored). WhatsApp/Telegram only carry the
messages. When the laptop is off, the bot doesn't answer; Telegram keeps your messages and
delivers them when the bot comes back (for up to 24 hours); Meta retries WhatsApp deliveries for
a while, then gives up.

**Settings** go in `data/private/bot.env` (copy [bot.env.example](bot.env.example)). That folder
is git-ignored, so tokens never reach GitHub.

## Try it in the terminal first

```bash
scripts/bot.sh chat
```

## Telegram (5 minutes)

1. In Telegram, message **@BotFather**, send `/newbot`, pick a name. It gives you a token.
2. Put it in `data/private/bot.env` as `TELEGRAM_BOT_TOKEN=...`.
3. `scripts/bot.sh telegram`, then message your bot. It answers with your chat id.
4. Put that id in `TELEGRAM_ALLOWED=...`, restart the bot. Only listed ids are served.

No public URL needed: the bot asks Telegram for new messages (long polling).

## WhatsApp (about 30 minutes, free)

Uses Meta's official **WhatsApp Cloud API**. Unofficial WhatsApp-Web libraries break WhatsApp's
terms and can get your number banned, so they're not used. Meta gives a free **test number** that
can message up to 5 verified phone numbers; replies to messages you send it are free.

1. **Create the app.** Go to developers.facebook.com, log in, *My Apps → Create app*, choose the
   WhatsApp / "connect with customers" use case, and finish with a test business portfolio.
2. **API Setup page** (WhatsApp → API Setup):
   - copy the **Phone number ID** → `WHATSAPP_PHONE_NUMBER_ID`;
   - copy the **temporary access token** → `WHATSAPP_TOKEN` (expires in 24 h; for a lasting
     one create a *System user* in Business settings and generate a token with the
     `whatsapp_business_messaging` permission);
   - under *To*, add **your own number** and enter the code WhatsApp sends you;
     put it in `WHATSAPP_ALLOWED` (digits only, with country code, e.g. `919876543210`).
3. **App secret**: *App settings → Basic → App secret* → `WHATSAPP_APP_SECRET`.
   Make up a long random `WHATSAPP_VERIFY_TOKEN`.
4. **Start the bot and a tunnel** (two terminals). Meta must reach your laptop over HTTPS; a
   free Cloudflare quick tunnel gives a temporary public address, no account needed:
   ```bash
   scripts/bot.sh whatsapp
   brew install cloudflared && cloudflared tunnel --url http://127.0.0.1:8080
   ```
   Copy the `https://….trycloudflare.com` address it prints.
5. **Webhook** (WhatsApp → Configuration): Callback URL = that address, Verify token = your
   `WHATSAPP_VERIFY_TOKEN`, click *Verify and save*, then **subscribe to `messages`**.
6. Save the test number in your contacts and message it: `250 ka petrol, 80 chai`.

A quick tunnel gets a new address each time it starts, so step 5 must be redone after a restart.
For a fixed address, use a free Cloudflare named tunnel (needs a domain) or keep the laptop
session running.

## How it is built

| file | job |
|---|---|
| `bot/core.py` | commands, extraction → resolver → store, reply text (shared by both apps) |
| `bot/store.py` | SQLite: one *entry* per message, its expenses; undo removes a whole entry |
| `bot/telegram.py` | long polling, chat-id allowlist |
| `bot/wa_cloud.py` | webhook server: Meta's GET verification, HMAC signature check on every POST, duplicate-message filter, number allowlist, replies via the Graph API |

Safety choices: strangers get nothing (WhatsApp) or only their own id (Telegram); spans the model
"invents" (not in your message) make the bot refuse rather than log; amounts it can't parse are
reported, never guessed.
