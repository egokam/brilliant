import tempfile
import unittest
from pathlib import Path

from bot.core.database import NotificationStore


class NotificationStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_reservation_suppresses_duplicates_and_can_be_released(self):
        with tempfile.TemporaryDirectory() as directory:
            store = NotificationStore(Path(directory) / "bot.db")
            await store.initialize()
            self.assertTrue(await store.reserve("same-game-move"))
            self.assertFalse(await store.reserve("same-game-move"))
            await store.release("same-game-move")
            self.assertTrue(await store.reserve("same-game-move"))
            await store.mark_sent("same-game-move")
            self.assertFalse(await store.reserve("same-game-move"))


if __name__ == "__main__":
    unittest.main()
