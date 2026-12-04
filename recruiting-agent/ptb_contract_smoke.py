"""Offline contract smoke with real python-telegram-bot v22 objects.

Run explicitly after installing python-telegram-bot==22.0. The dependency is
required here (not silently skipped); no real bot token, Telegram I/O or
candidate records are used. The normal stdlib-only suite stays independent.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

from telegram import CallbackQuery, InaccessibleMessage, InlineKeyboardMarkup, Update, User
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          MessageHandler, TypeHandler, filters)

from resumetto_telegram import install
from test_resumetto_telegram import view


def synthetic_update(bot, *, data=None, inaccessible=False, command_name="agent_matches"):
    actor = {"id": 42, "is_bot": False, "first_name": "Synthetic"}
    message = {
        "message_id": 10, "date": 0 if inaccessible else 1700000000,
        "chat": {"id": 42, "type": "private", "first_name": "Synthetic"},
        "from": actor,
    }
    if data is None:
        message["text"] = "/" + command_name
        message["entities"] = [{"type": "bot_command", "offset": 0,
                                "length": len(message["text"])}]
    else:
        message["text"] = "Synthetic shortlist"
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

    async def test_real_dispatch_preserves_legacy_routes_and_rejects_late_install(self):
        app = Application.builder().token("123:synthetic").updater(None).build()
        shortlist = view()
        bridge = SimpleNamespace(
            open_private=AsyncMock(return_value={"status": "opened", "view": shortlist}),
            dispatch_callback=AsyncMock(return_value={"status": "saved"}),
        )
        legacy_command, legacy_callback, activity = AsyncMock(), AsyncMock(), AsyncMock()
        # Resumetto uses group 0 for feature routes and group 1 for activity.
        app.add_handler(TypeHandler(Update, activity), group=1)
        install(app, bridge, enabled=True, lang="en")
        app.add_handler(MessageHandler(filters.COMMAND, legacy_command), group=0)
        app.add_handler(CallbackQueryHandler(legacy_callback), group=0)
        before = {group: list(routes) for group, routes in app.handlers.items()}
        self.assertIsNone(install(app, bridge))
        with self.assertRaisesRegex(ValueError, "before any group 0 handlers"):
            install(app, bridge, enabled=True)
        self.assertEqual(app.handlers, before)

        late = Application.builder().token("123:synthetic").updater(None).build()
        late.add_handler(CallbackQueryHandler(legacy_callback))
        existing = list(late.handlers[0])
        with self.assertRaisesRegex(ValueError, "before any group 0 handlers"):
            install(late, bridge, enabled=True)
        self.assertEqual(late.handlers[0], existing)

        # Initialize the real dispatcher with a synthetic bot identity; no
        # network initialization, shutdown, Telegram send or callback ack.
        bot_type = type(app.bot)
        identity = User(id=123, is_bot=True, first_name="Synthetic bot",
                        username="synthetic_bot")
        rating = shortlist["cards"][0]["callbacks"]["good"]
        errors = AsyncMock()
        app.add_error_handler(errors)
        with patch.object(bot_type, "initialize", new_callable=AsyncMock), \
                patch.object(bot_type, "shutdown", new_callable=AsyncMock), \
                patch.object(bot_type, "bot", new_callable=PropertyMock,
                             return_value=identity), \
                patch.object(bot_type, "send_message", new_callable=AsyncMock) as send, \
                patch.object(bot_type, "answer_callback_query", new_callable=AsyncMock) as ack:
            await app.initialize()
            try:
                await app.process_update(synthetic_update(app.bot))
                bridge.open_private.assert_awaited_once_with(
                    actor_id=42, chat_id=42, chat_type="private")
                legacy_command.assert_not_awaited()
                await app.process_update(synthetic_update(app.bot, command_name="start"))
                legacy_command.assert_awaited_once()
                await app.process_update(synthetic_update(app.bot, data="vf:good:legacy"))
                legacy_callback.assert_awaited_once()
                await app.process_update(synthetic_update(app.bot, data=rating))
                bridge.dispatch_callback.assert_awaited_once_with(
                    actor_id=42, chat_id=42, chat_type="private", data=rating)
                self.assertEqual(legacy_callback.await_count, 1)
                self.assertEqual(activity.await_count, 4)
                self.assertEqual(send.await_count, 2)
                ack.assert_awaited_once()
                errors.assert_not_awaited()
            finally:
                await app.shutdown()


    async def test_real_dispatch_opens_survey_only_on_explicit_private_click(self):
        app = Application.builder().token("123:synthetic").updater(None).build()
        token = "raf:survey:" + "a" * 24 + ":enable"
        bridge = SimpleNamespace(
            open_private=AsyncMock(return_value={"status": "opened", "view": view(0)}),
            open_survey=AsyncMock(return_value={"status": "survey", "phase": "consent",
                                               "buttons": {"enable": token}}),
            dispatch_callback=AsyncMock(return_value={"status": "survey", "phase": "none",
                                                      "buttons": {}}),
        )
        install(app, bridge, enabled=True, lang="en")
        identity = User(id=123, is_bot=True, first_name="Synthetic bot", username="synthetic_bot")
        errors = AsyncMock()
        app.add_error_handler(errors)
        bot_type = type(app.bot)
        with patch.object(bot_type, "initialize", new_callable=AsyncMock), \
                patch.object(bot_type, "shutdown", new_callable=AsyncMock), \
                patch.object(bot_type, "bot", new_callable=PropertyMock, return_value=identity), \
                patch.object(bot_type, "send_message", new_callable=AsyncMock) as send, \
                patch.object(bot_type, "answer_callback_query", new_callable=AsyncMock) as ack:
            await app.initialize()
            try:
                await app.process_update(synthetic_update(app.bot))
                entry = send.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
                self.assertEqual(entry.callback_data, "raf:survey:open")
                bridge.open_survey.assert_not_awaited()
                bridge.dispatch_callback.assert_not_awaited()
                await app.process_update(synthetic_update(app.bot, data=entry.callback_data, inaccessible=True))
                bridge.open_survey.assert_not_awaited()
                await app.process_update(synthetic_update(app.bot, data=entry.callback_data))
                bridge.open_survey.assert_awaited_once_with(actor_id=42, chat_id=42, chat_type="private")
                bridge.dispatch_callback.assert_not_awaited()
                consent = send.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
                self.assertEqual(consent.callback_data, token)
                await app.process_update(synthetic_update(app.bot, data=consent.callback_data))
                bridge.dispatch_callback.assert_awaited_once_with(
                    actor_id=42, chat_id=42, chat_type="private", data=token)
                self.assertEqual(ack.await_count, 3)
                self.assertEqual(send.await_count, 3)
                errors.assert_not_awaited()
            finally:
                await app.shutdown()

    async def test_real_host_composition_revokes_consent_before_feedback(self):
        from unittest.mock import Mock
        from resumetto_binding import BindingGrant
        from resumetto_host import HostCandidateLink, install_linked
        from test_resumetto_binding import api

        app = Application.builder().token("123:synthetic").updater(None).build()
        client = api("a")
        grant = BindingGrant(42, "a" * 64, client)
        lookup = Mock(return_value=HostCandidateLink(grant, True, True))
        self.assertIsNone(install_linked(app, lookup))
        self.assertFalse(app.handlers)
        install_linked(app, lookup, enabled=True, lang="en")
        command, callback = app.handlers[0]
        lookup.assert_not_called()
        with patch.object(type(app.bot), "send_message", new_callable=AsyncMock) as send, \
                patch.object(type(app.bot), "answer_callback_query", new_callable=AsyncMock) as ack:
            await command.callback(synthetic_update(app.bot), SimpleNamespace(args=[]))
            token = send.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            lookup.return_value = HostCandidateLink(grant, True, False)
            await callback.callback(synthetic_update(app.bot, data=token), SimpleNamespace())
            self.assertEqual(send.await_args.kwargs["text"], "No authorized link to the agent.")
            client.request.assert_called_once()
            lookup.return_value = HostCandidateLink(BindingGrant(42, "b" * 64, client), True, True)
            await callback.callback(synthetic_update(app.bot, data=token), SimpleNamespace())
            self.assertEqual(send.await_args.kwargs["text"], "This button is stale. Reopen /agent_matches.")
            client.request.assert_called_once()
            await command.callback(synthetic_update(app.bot), SimpleNamespace(args=[]))
            fresh = send.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
            await callback.callback(synthetic_update(app.bot, data=fresh), SimpleNamespace())
            self.assertEqual(send.await_args.kwargs["text"], "Rating saved.")
            self.assertEqual(client.request.call_count, 3)
            self.assertEqual(lookup.call_count, 5)
            self.assertEqual(ack.await_count, 3)


if __name__ == "__main__":
    unittest.main()
