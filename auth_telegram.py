import asyncio
from telethon import TelegramClient
from config import TG_API_ID, TG_API_HASH, TG_SESSION_NAME

async def main():
    print("=" * 50)
    print("Авторизация в Telegram")
    print("=" * 50)

    if not TG_API_ID or not TG_API_HASH:
        print("❌ Ошибка: TG_API_ID и TG_API_HASH не заданы в .env файле")
        return

    print(f"API ID: {TG_API_ID}")
    print(f"Session: {TG_SESSION_NAME}")
    print()

    client = TelegramClient(TG_SESSION_NAME, TG_API_ID, TG_API_HASH)

    await client.start()

    me = await client.get_me()
    print()
    print("=" * 50)
    print(f"✅ Авторизация успешна!")
    print(f"   Аккаунт: {me.first_name} {me.last_name or ''}")
    print(f"   Username: @{me.username or 'нет'}")
    print(f"   ID: {me.id}")
    print("=" * 50)
    print()
    print(f"Сессия сохранена в: {TG_SESSION_NAME}.session")
    print("Теперь можно запускать приложение: streamlit run app.py")

    await client.disconnect()

if __name__ == "__main__":
    asyncio.run(main())
