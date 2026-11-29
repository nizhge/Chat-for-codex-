import unittest
from unittest.mock import patch
from feedback_dispatch import select, dispatch, BOT, READY, DONE


def issue(n, owner="owner", labels=(READY,), assignees=(), **extra):
    return {"number": n, "user": {"login": owner}, "state": "open",
            "labels": [{"name": x} for x in labels],
            "assignees": [{"login": x} for x in assignees], **extra}


class FeedbackDispatchTests(unittest.TestCase):
    def test_only_owner_approved_and_no_duplicates(self):
        items = [issue(1, owner="stranger"), issue(2, labels=()),
                 issue(3, pull_request={"url": "example"}), issue(4, labels=(READY, DONE)),
                 issue(7), issue(6)]
        self.assertEqual(select(items, "owner"), (6, "ready"))
        self.assertEqual(select(items + [issue(8, assignees=(BOT,))], "owner"),
                         (None, "existing_assigned_feedback"))
        self.assertEqual(select(items[:4], "owner"), (None, "empty"))

    @patch("feedback_dispatch.api")
    @patch("feedback_dispatch.list_open")
    def test_dry_run_and_missing_token_never_write(self, inventory, api):
        inventory.return_value = [issue(1)]
        self.assertEqual(dispatch("owner/repo", "reader", None, False),
                         {"state": "dry_run", "issue": 1})
        with self.assertRaises(ValueError):
            dispatch("owner/repo", "reader", None, True)
        api.assert_not_called()

    @patch("feedback_dispatch.api")
    @patch("feedback_dispatch.list_open")
    def test_assignment_requires_readback_and_rechecks(self, inventory, api):
        inventory.return_value = [issue(1)]
        meta = {"full_name": "owner/repo", "default_branch": "main"}
        api.side_effect = [meta, issue(1, assignees=(BOT,))]
        self.assertEqual(dispatch("owner/repo", "reader", "writer", True),
                         {"state": "changed_before_dispatch"})
        self.assertEqual(api.call_count, 2)
        api.reset_mock()
        api.side_effect = [meta, issue(1), issue(1, assignees=(BOT,))]
        self.assertEqual(dispatch("owner/repo", "reader", "writer", True),
                         {"state": "assigned", "issue": 1})
        args = api.call_args.args
        self.assertEqual(args[:3], ("owner/repo", "writer", "/issues/1/assignees"))
        self.assertEqual(args[3]["assignees"], [BOT])
        self.assertEqual(args[3]["agent_assignment"]["base_branch"], "main")
        api.side_effect = [meta, issue(1), issue(1)]
        with self.assertRaises(ValueError):
            dispatch("owner/repo", "reader", "writer", True)


if __name__ == "__main__":
    unittest.main()
