"""Offline contract smoke with real python-telegram-bot v22 objects.

Run explicitly after installing python-telegram-bot==22.0. The dependency is
required here (not silently skipped); no real bot token, Telegram I/O or
candidate records are used. The normal stdlib-only suite stays independent.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram import CallbackQuery, InaccessibleMessage, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler

from resumetto_telegram import install
from test_resumetto_telegram import view


def synthetic_update(bot, *, data=None, inaccessible=False):
    actor = {"id": 42, "is_bot": False, "first_name": "Synthetic"}
    message = {
        "message_id": 10, "date": 0 if inaccessible else 1700000000,
        "chat": {"id": 42, "type": "private", "first_name": "Synthetic"},
        "from": actor, "text": "/agent_matches",
        "entities": [{"type": "bot_command", "offset": 0, "length": 14}],
    }
    if inaccessible:
        # The Bot API's inaccessible message has only chat, message_id and date.
        message = {key: message[key] for key in ("chat", "message_id", "date")}
    payload = {"update_id": 1}
    if data is None:
        payload["message"] = message
    else:
        payload["callback_query"] = {
            "id": "synthetic-query", "from": actor,
            "chat_instance": "synthetic-chat", "data": data, "message": message,
        }
    return Update.de_json(payload, bot)


class InstalledPTBContract(unittest.IsolatedAsyncioTestCase):
    async def test_real_updates_markup_and_callback_boundary(self):
        app = Application.builder().token("123:synthetic").updater(None).build()
        shortlist = view()
        bridge = SimpleNamespace(
            open_private=AsyncMock(return_value={"status": "opened", "view": shortlist}),
            dispatch_callback=AsyncMock(return_value={"status": "saved"}),
        )
        self.assertIsNone(install(app, bridge))
        self.assertFalse(app.handlers)
        install(app, bridge, enabled=True, lang="en")
        command, callback = app.handlers[0]
        self.assertIsInstance(command, CommandHandler)
        self.assertIn("agent_matches", command.commands)
        self.assertIsInstance(callback, CallbackQueryHandler)
        identity = {"actor_id": 42, "chat_id": 42, "chat_type": "private"}
        rating = shortlist["cards"][0]["callbacks"]["good"]
        with patch.object(type(app.bot), "send_message", new_callable=AsyncMock) as send, \
                patch.object(type(app.bot), "answer_callback_query", new_callable=AsyncMock) as ack:
            await command.callback(synthetic_update(app.bot), SimpleNamespace(args=[]))
            bridge.open_private.assert_awaited_once_with(**identity)
            send.assert_awaited_once()
            reply = send.await_args.kwargs
            self.assertEqual(reply["chat_id"], 42)
            self.assertIn("<b>Synthetic</b>", reply["text"])
            self.assertIsNone(reply["parse_mode"])
            markup = reply["reply_markup"]
            self.assertIsInstance(markup, InlineKeyboardMarkup)
            self.assertEqual(markup.inline_keyboard[0][0].callback_data, rating)

            foreign = synthetic_update(app.bot, data="unrelated:button")
            self.assertFalse(callback.check_update(foreign))
            inaccessible = synthetic_update(app.bot, data=rating, inaccessible=True)
            # PTB 22.0 CallbackQuery.de_json uses Message, even for date=0.
            # Accessibility, not the concrete Python class, is the security boundary.
            self.assertIs(inaccessible.callback_query.message.is_accessible, False)
            self.assertTrue(callback.check_update(inaccessible))
            await callback.callback(inaccessible, SimpleNamespace())
            ack.assert_awaited_once()
            bridge.dispatch_callback.assert_not_awaited()
            self.assertEqual(send.await_count, 1)

            # Also exercise the typed variant directly, independent of the
            # deserializer used by a particular supported PTB release.
            parsed = inaccessible.callback_query
            typed = InaccessibleMessage(chat=parsed.message.chat,
                                        message_id=parsed.message.message_id)
            self.assertIs(typed.is_accessible, False)
            query = CallbackQuery(id="synthetic-inaccessible", from_user=parsed.from_user,
                                  chat_instance=parsed.chat_instance, message=typed, data=rating)
            query.set_bot(app.bot)
            typed_update = Update(update_id=2, callback_query=query)
            self.assertIsInstance(typed_update.callback_query.message, InaccessibleMessage)
            self.assertTrue(callback.check_update(typed_update))
            await callback.callback(typed_update, SimpleNamespace())
            self.assertEqual(ack.await_count, 2)
            bridge.dispatch_callback.assert_not_awaited()
            self.assertEqual(send.await_count, 1)

            valid = synthetic_update(app.bot, data=rating)
            self.assertTrue(callback.check_update(valid))
            await callback.callback(valid, SimpleNamespace())
            self.assertEqual(ack.await_count, 3)
            bridge.dispatch_callback.assert_awaited_once_with(**identity, data=rating)
            self.assertEqual(send.await_count, 2)
            self.assertEqual(send.await_args.kwargs["text"], "Rating saved.")


if __name__ == "__main__":
    unittest.main()
