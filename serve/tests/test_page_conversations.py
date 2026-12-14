"""(Lapilli) serve/page_conversations.py: the page's conversations kept by the server (About > Page settings, "Keep
conversations on the server"), and their routes through the server (serve.handler)."""
import json
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import page_conversations as P

ROOT = Path(__file__).resolve().parents[2]


def conv(cid, when, titre="Hello", n=1):
    return {"id": cid, "titre": titre, "modifie": when, "cree": when,
            "messages": [{"role": "user", "texte": f"message {i}", "temps": when} for i in range(n)]}


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lapilli-convs-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = self.tmp / "lapilli-page"
        self.s = P.PageConversations(self.root)

    def refused(self, status, fn, *a):
        with self.assertRaises(P.ConversationError) as e:
            fn(*a)
        self.assertEqual(e.exception.status, status)
        return str(e.exception)

    def test_off_by_default_and_nothing_written(self):
        """Off: each browser keeps its own; every route but the switch is refused, and the server writes nothing."""
        self.assertEqual(self.s.view()["shared"], False)
        self.assertIsNone(self.s.view()["period"])
        msg = self.refused(409, self.s.list)
        self.assertIn("each browser keeps its own", msg)
        self.refused(409, self.s.get, ["a1"])
        self.refused(409, self.s.put, conv("a1", 1000))
        self.refused(409, self.s.delete, "a1")
        self.assertFalse(self.root.exists())

    def test_switch_is_kept_and_each_turning_on_is_a_new_period(self):
        rev = self.s.rev
        v = self.s.share(True)
        self.assertTrue(v["shared"])
        self.assertRegex(v["period"], r"^[0-9a-f]{12}$")
        self.assertNotEqual(v["rev"], rev)
        again = P.PageConversations(self.root)            # a restarted server keeps the switch and its period
        self.assertEqual((again.shared, again.period), (True, v["period"]))
        self.assertEqual(self.s.share(True), v)            # already on: nothing moves
        off = self.s.share(False)
        self.assertEqual((off["shared"], off["period"]), (False, None))
        self.assertFalse(P.PageConversations(self.root).shared)
        on2 = self.s.share(True)
        self.assertNotEqual(on2["period"], v["period"])
        self.refused(400, self.s.share, "yes")

    def test_the_revision_only_grows_a_restart_included(self):
        """A page drops a reading older than what it knows: the revision is a time in milliseconds, one more at each change
        within the same millisecond, and a restarted server starts above the revisions it gave before."""
        self.s.share(True)
        with mock.patch.object(P.time, "time", return_value=1000.0):
            s1 = P.PageConversations(self.root)
            r0 = s1.rev
            s1.put(conv("a1", 1))
            s1.put(conv("b2", 2))
            self.assertEqual((r0, s1.rev), (1_000_000, 1_000_002))
        with mock.patch.object(P.time, "time", return_value=1000.5):
            self.assertGreater(P.PageConversations(self.root).rev, s1.rev)

    def test_put_list_get_delete(self):
        self.s.share(True)
        a, b = conv("a1", 1000, "First"), conv("b2", 2000, "Second", n=3)
        r0 = self.s.rev
        self.assertEqual(self.s.put(a)["kept"], "page")
        self.assertEqual(self.s.put(b)["kept"], "page")
        v = self.s.view()                                  # About says how many the server keeps, and their bytes
        self.assertEqual((v["n"], v["octets"] > 0), (2, True))
        self.assertNotEqual(self.s.rev, r0)
        rows = self.s.list()["conversations"]
        self.assertEqual([(r["id"], r["titre"], r["modifie"]) for r in rows], [("b2", "Second", 2000), ("a1", "First", 1000)])
        self.assertTrue(all(r["octets"] > 0 and "messages" not in r and len(r["empreinte"]) == 16 for r in rows))
        got = self.s.get(["b2", "zz9", "a1", "b2", "../x"])
        self.assertEqual(got["conversations"], [b, a])     # whole, as sent; the unknown and the malformed left out
        self.assertEqual(got["empreintes"], {r["id"]: r["empreinte"] for r in rows})
        # the same content, the same print; a change of any kind (not only of `modifie`) another one
        self.assertEqual(self.s.put(dict(a))["empreinte"], rows[1]["empreinte"])
        a2 = {**a, "messages": a["messages"][:0]}
        self.assertNotEqual(self.s.put(a2)["empreinte"], rows[1]["empreinte"])
        self.s.put(a)
        # a fresh store (a restarted server) reads the same list from the files
        self.assertEqual(P.PageConversations(self.root).list()["conversations"], rows)
        d = self.s.delete("a1")
        self.assertEqual(d["deleted"], a)                  # whole: the page's Undo sends it back
        self.assertEqual([r["id"] for r in self.s.list()["conversations"]], ["b2"])
        self.assertEqual(self.s.list()["deleted"], ["a1"])
        self.assertFalse((self.root / "conversations" / "a1.json").exists())
        self.assertIsNone(self.s.delete("a1")["deleted"])  # already gone: nothing to give back, still deleted

    def test_merge_never_brings_back_an_older_copy(self):
        """A browser's own list joining: the newer copy wins; a deleted conversation comes back only through a change made
        after its deletion, or through Undo (a put that is not a merge)."""
        self.s.share(True)
        self.s.put(conv("a1", 5000, "server"))
        self.assertEqual(self.s.put(conv("a1", 4000, "older"), merge=True)["kept"], "server")
        self.assertEqual(self.s.put(conv("a1", 5000, "same"), merge=True)["kept"], "server")
        self.assertEqual(self.s.put(conv("a1", 6000, "newer"), merge=True)["kept"], "page")
        self.assertEqual(self.s.get(["a1"])["conversations"][0]["titre"], "newer")
        with mock.patch.object(P.time, "time", return_value=1.0):    # a clock behind the browser's: deleted after 6000 anyway
            self.s.delete("a1")
        self.assertGreater(self.s.deleted["a1"], 6000)
        self.assertEqual(self.s.put(conv("a1", 6000, "stale"), merge=True)["kept"], "deleted")
        self.assertEqual(self.s.list()["conversations"], [])
        self.assertEqual(self.s.put(conv("a1", 6000, "undo"))["kept"], "page")     # Undo
        self.assertNotIn("a1", self.s.deleted)
        self.assertNotIn("a1", P.PageConversations(self.root).deleted)
        self.s.delete("a1")
        self.assertEqual(self.s.put(conv("a1", self.s.deleted["a1"] + 1, "changed after"), merge=True)["kept"], "page")

    def test_refusals(self):
        self.s.share(True)
        self.refused(400, self.s.put, "x")
        self.refused(400, self.s.put, {"id": "A1", "modifie": 1, "messages": []})
        self.refused(400, self.s.put, {"id": "a" * 65, "modifie": 1, "messages": []})
        self.refused(400, self.s.put, {"id": "a1", "modifie": True, "messages": []})
        self.refused(400, self.s.put, {"id": "a1", "modifie": 1, "messages": {}})
        self.refused(400, self.s.put, {"id": "a1", "modifie": 1, "messages": [], "titre": "t" * 201})
        self.refused(400, self.s.put, conv("a1", 1), "yes")
        self.refused(400, self.s.get, "a1")
        self.refused(400, self.s.get, ["a"] * (P.MAX_GET + 1))
        self.refused(400, self.s.delete, "../state")
        with mock.patch.object(P, "MAX_BYTES", 200):
            self.assertIn("MB on the server, its images included", self.refused(413, self.s.put, conv("a1", 1, n=20)))
        with mock.patch.object(P, "MAX_CONVERSATIONS", 2):
            self.s.put(conv("a1", 1))
            self.s.put(conv("b2", 2))
            self.assertEqual(self.s.put(conv("b2", 3))["kept"], "page")   # one already kept: changed, not counted again
            self.assertIn("at most 2 conversations", self.refused(409, self.s.put, conv("c3", 4)))
        self.assertEqual([r["id"] for r in self.s.list()["conversations"]], ["b2", "a1"])

    def test_a_broken_file_stays_out_of_the_list(self):
        self.s.share(True)
        self.s.put(conv("a1", 1))
        (self.root / "conversations" / "b2.json").write_text("{not json", encoding="utf-8")
        (self.root / "conversations" / "notes.txt").write_text("x", encoding="utf-8")
        fresh = P.PageConversations(self.root)
        self.assertEqual([r["id"] for r in fresh.list()["conversations"]], ["a1"])
        self.assertEqual(fresh.get(["b2"])["conversations"], [])
        (self.root / "state.json").write_text("[1, 2]", encoding="utf-8")   # a broken state: off, as a new server
        self.assertFalse(P.PageConversations(self.root).shared)

    def test_the_oldest_deletions_are_forgotten_first(self):
        self.s.share(True)
        with mock.patch.object(P, "MAX_DELETED", 3):
            for i, cid in enumerate(["a1", "b2", "c3", "d4"]):
                with mock.patch.object(P.time, "time", return_value=10.0 + i):
                    self.s.delete(cid)
        self.assertEqual(sorted(self.s.deleted), ["b2", "c3", "d4"])


class RouteTest(unittest.TestCase):
    """The routes through the server (serve.handler), from its own page only; /metrics publishes the switch and the
    revision (every open page reads the list again when it moves)."""

    def setUp(self):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.router import Router
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        self.tmp = Path(tempfile.mkdtemp(prefix="lapilli-convs-route-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        self.router = Router([Service(MockEngine(tok, ["Hello."], max_context=4096), tok, tpl, model_name="main")])
        self.router.page_conversations = P.PageConversations(self.tmp / "lapilli-page")
        httpd = serve(self.router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, path, body, origin=None):
        h = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=30) as resp:
            return json.loads(resp.read())["conversations"]

    def test_routes(self):
        m0 = self.metrics()
        self.assertEqual((m0["shared"], m0["period"]), (False, None))
        code, body = self.post("/api/conversations/list", {})
        self.assertEqual(code, 409)
        self.assertIn("each browser keeps its own", body["error"]["message"])
        self.assertEqual(self.post("/api/conversations/share", {"on": True}, "http://evil.example")[0], 403)
        self.assertFalse(self.metrics()["shared"])
        code, body = self.post("/api/conversations/share", {"on": True})
        self.assertEqual((code, body["shared"]), (200, True))
        m1 = self.metrics()
        self.assertEqual((m1["shared"], m1["period"]), (True, body["period"]))
        self.assertNotEqual(m1["rev"], m0["rev"])
        self.assertEqual(self.post("/api/conversations/put", {"conversation": conv("a1", 1000)}, "http://evil.example")[0], 403)
        code, body = self.post("/api/conversations/put", {"conversation": conv("a1", 1000)})
        self.assertEqual((code, body["kept"], body["rev"], len(body["empreinte"])), (200, "page", self.metrics()["rev"], 16))
        self.assertEqual(self.post("/api/conversations/put", {"conversation": conv("a1", 900), "merge": True})[1]["kept"], "server")
        code, body = self.post("/api/conversations/list", {})
        self.assertEqual((code, [r["id"] for r in body["conversations"]], body["deleted"]), (200, ["a1"], []))
        self.assertEqual(self.post("/api/conversations/get", {"ids": ["a1"]})[1]["conversations"], [conv("a1", 1000)])
        self.assertEqual(self.post("/api/conversations/get", {"ids": ["a1"]}, "http://evil.example")[0], 403)
        code, body = self.post("/api/conversations/put", {"conversation": {"id": "a1"}})
        self.assertEqual((code, body["error"]["message"]), (400, "conversation.modifie: a time in milliseconds"))
        code, body = self.post("/api/conversations/delete", {"id": "a1"})
        self.assertEqual((code, body["deleted"]), (200, conv("a1", 1000)))
        self.assertEqual(self.post("/api/conversations/nothing", {})[0], 404)
        self.assertEqual(self.post("/api/conversations/share", {"on": False})[1]["shared"], False)
        self.assertEqual(self.post("/api/conversations/get", {"ids": ["a1"]})[0], 409)

    def test_a_title_cut_in_the_middle_of_an_emoji_is_kept(self):
        # the page cuts a title at 80 of JavaScript's characters, an emoji being two of them
        self.post("/api/conversations/share", {"on": True})
        code, body = self.post("/api/conversations/put", {"conversation": {**conv("a1", 1000), "titre": "x" * 79 + "\ud83d"}})
        self.assertEqual((code, body.get("kept")), (200, "page"), body)
        self.assertEqual(self.post("/api/conversations/get", {"ids": ["a1"]})[1]["conversations"][0]["titre"], "x" * 79 + "\ufffd")

    def test_a_server_without_the_store(self):
        """A router without it (a server built without the page's store): no `conversations` in /metrics, the routes say so."""
        del self.router.page_conversations
        with urllib.request.urlopen(self.base + "/metrics", timeout=30) as resp:
            self.assertNotIn("conversations", json.loads(resp.read()))
        code, body = self.post("/api/conversations/list", {})
        self.assertEqual((code, body["error"]["message"]), (404, "this server does not keep conversations"))


if __name__ == "__main__":
    unittest.main()
