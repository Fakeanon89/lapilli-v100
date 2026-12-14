"""Tool-call parameters are decoded by their declared schema: text stays text where a string is allowed."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.frontend import OutputParser, parse_tool_call  # noqa: E402

NULLABLE = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]}
TOOL = {"name": "write_note", "parameters": {"type": "object", "properties": {
    "path": NULLABLE,
    "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "only": {"anyOf": [{"type": "string"}]},
    "listed": {"type": ["string", "null"]},
    "plain": {"type": "string"},
    "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "n": {"type": "integer"},
    "free": {},
}}}


def call(name, value):
    return f"<function=write_note>\n<parameter={name}>\n{value}\n</parameter>\n</function>"


class ParseToolCall(unittest.TestCase):
    def arg(self, name, value):
        return parse_tool_call(call(name, value), TOOL).arguments[name]

    def test_nullable_string_stays_text(self):
        for name in ("path", "one", "only", "listed", "plain"):
            self.assertEqual(self.arg(name, "notes/x.txt"), "notes/x.txt", name)
            self.assertEqual(self.arg(name, "123"), "123", name)
            self.assertEqual(self.arg(name, "true"), "true", name)
            self.assertEqual(self.arg(name, '["a"]'), '["a"]', name)

    def test_null_is_null_only_where_null_is_a_type(self):
        for name in ("path", "one", "listed"):
            self.assertIsNone(self.arg(name, "null"), name)
        self.assertEqual(self.arg("only", "null"), "null")
        self.assertEqual(self.arg("plain", "null"), "null")

    def test_multiline_text(self):
        self.assertEqual(self.arg("path", "a\nb"), "a\nb")

    def test_non_text_types_are_json(self):
        self.assertEqual(self.arg("count", "7"), 7)
        self.assertIsNone(self.arg("count", "null"))
        self.assertEqual(self.arg("n", "5"), 5)
        self.assertEqual(self.arg("free", "[1, 2]"), [1, 2])

    def test_two_parameters(self):
        body = ("<function=write_note>\n<parameter=path>\nnotes/x.txt\n</parameter>\n"
                "<parameter=one>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, TOOL).arguments, {"path": "notes/x.txt", "one": "42"})


class StreamedCall(unittest.TestCase):
    def run_parser(self, text, step):
        p = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        pieces, calls = [], []
        events = []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        for e in events:
            if e.kind == "tool_args":
                pieces.append(e.text)
            elif e.kind == "tool_call":
                calls.append(e.call)
        return "".join(pieces), calls

    def check(self, name, value, want):
        text = "<tool_call>\n" + call(name, value) + "\n</tool_call>"
        for step in (1, 7, len(text)):
            streamed, calls = self.run_parser(text, step)
            self.assertEqual(json.loads(streamed), {name: want}, (name, value, step))
            self.assertEqual(calls[0].arguments, {name: want}, (name, value, step))

    def test_streamed_matches_final(self):
        self.check("path", "notes/x.txt", "notes/x.txt")
        self.check("path", "123", "123")
        self.check("path", "null", None)
        self.check("plain", "123", "123")
        self.check("n", "5", 5)
        self.check("count", "null", None)


BARE = {"name": "log_visit", "parameters": {"type": "object", "properties": {
    "day": {"anyOf": [{"type": "number"}, {"type": "string"}]},
    "listed": {"type": ["number", "string"]},
    "nullable": {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]},
    "constrained": {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]},
}}}


class BareTypeUnion(unittest.TestCase):
    """A union of bare types decodes identically to the type list it spells: text stays text where string is allowed, and
    (Lapilli) a number is one where number is."""
    def check(self, name, value, want):
        body = f"<function=log_visit>\n<parameter={name}>\n{value}\n</parameter>\n</function>"
        self.assertEqual(parse_tool_call(body, BARE).arguments, {name: want}, (name, value))
        text = "<tool_call>\n" + body + "\n</tool_call>"
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[BARE], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {name: want}, (name, value, step))

    def test_bare_union_matches_type_list(self):
        for v, want in (("2026-12-10", "2026-12-10"), ("2026", 2026), ("1.5", 1.5), ("null", "null")):
            self.check("day", v, want)
            self.check("listed", v, want)
        self.check("nullable", "2026", 2026)
        self.check("nullable", "null", None)

    def test_constrained_branch_stays_json(self):
        self.check("constrained", "2026", 2026)
        self.check("constrained", '"2026-12-10"', "2026-12-10")


class TextOrAnotherType(unittest.TestCase):
    """(Lapilli) A parameter that takes text or another bare type keeps the JSON value the text spells exactly, else the text;
    every parser that reads raw text says the same, in one piece and streamed."""
    CASES = {
        "integer": {"5": 5, "-3": -3, "0": 0, "9007199254740992": 2 ** 53, "9007199254740993": ..., "007": ..., "3.10": ...,
                    "5.0": ..., "1e3": ..., "2026-12-14": ..., "5 apples": ..., "-": ..., "": ..., '"5"': ..., "true": ...,
                    '{"a": 1}': ..., "null": ...},
        "number": {"2.5": 2.5, "5": 5, "3.10": ..., "1e5": ..., "NaN": ..., "-Infinity": ..., "1.2.3": ...},
        "boolean": {"true": True, "false": False, "True": ..., "truth": ..., "t": ..., "5": ..., "true\nstory": ...},
        "object": {'{"a": 1,"b":[true]}': {"a": 1, "b": [True]}, "{}": {}, '{"a": 1': ..., "{a}": ..., "[1]": ..., "{ text }": ...},
        "array": {'["a", "b"]': ["a", "b"], "[1 ,2]": [1, 2], "[1": ..., '{"a": 1}': ..., "[see] below": ...}}

    def parsers(self, tool):
        from serve.models.ernie55 import Ernie55Parser
        from serve.models.hy4flash import Hy4Flash, OFFICIAL_SUFFIX, Tags
        t = Tags(OFFICIAL_SUFFIX)
        yield (lambda: OutputParser(thinking=False, tools=[tool], stream_tools=True),
               "<tool_call>\n<function=f>\n<parameter=v>\n%s\n</parameter>\n</function>\n</tool_call>")
        yield (lambda: Hy4Flash().parser(False, [tool], True),
               f"{t.calls}{t.call}f{t.key}v{t.key_end}{t.value}%s{t.value_end}{t.call_end}{t.calls_end}")
        yield (lambda: Ernie55Parser(False, [tool], True),
               '<ernie:tool_call>\n<invoke name="f"><parameter name="v">%s</parameter></invoke>\n</ernie:tool_call>')

    def read(self, parser, text, step):
        p = parser()
        events = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish()
        pieces = [e.text for e in events if e.kind == "tool_args"]
        args = [e.call.arguments for e in events if e.kind == "tool_call"]
        self.assertEqual([json.loads("".join(pieces))], args)
        return args[0]["v"], pieces

    def test_the_value_keeps_its_type_when_nothing_is_lost(self):
        for kind, values in self.CASES.items():
            for schema in ({"type": [kind, "string"]}, {"anyOf": [{"type": kind, "title": "K"}, {"type": "string"}]},
                           {"oneOf": [{"type": "string"}, {"type": kind}, {"type": "null"}]}):
                tool = {"name": "f", "parameters": {"type": "object", "properties": {"v": schema}}}
                for parser, form in self.parsers(tool):
                    for text, want in {**values, "null": None if "oneOf" in schema else ..., "plain words": ...}.items():
                        want = text if want is ... else want
                        for step in (1, 3, 1000):
                            got = self.read(parser, form % text, step)[0]
                            self.assertEqual((got, type(got)), (want, type(want)), (schema, form[:8], text, step))

    def test_text_streams_as_soon_as_it_can_only_be_text(self):
        tool = {"name": "f", "parameters": {"type": "object", "properties": {"v": {"type": ["object", "number", "string"]}}}}
        for parser, form in self.parsers(tool):
            for text in ("a long answer, word by word", "12 apples and 13 pears", "[not a list here]"):
                _, pieces = self.read(parser, form % text, 1)
                self.assertGreater(len(pieces), 12, (form[:8], text))

    def test_an_enum_or_plain_text_is_text(self):
        for schema in ({"type": ["string", "integer"], "enum": ["5", "10"]}, {"type": "string"}, {"type": ["string", "null"]}):
            tool = {"name": "f", "parameters": {"type": "object", "properties": {"v": schema}}}
            for parser, form in self.parsers(tool):
                self.assertEqual(self.read(parser, form % "5", 1)[0], "5")


class References(unittest.TestCase):
    """(Lapilli) A type given by a local $ref, as Python's MCP servers write an enum or a named type, is the type it names, as in
    the tool-call grammar."""
    DEFS = {"Id": {"type": "string"}, "Version": {"type": "string", "enum": ["3.9", "3.10"], "title": "Version"},
            "Opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "Count": {"type": "integer"}, "a/b~c": {"type": "string"},
            "Again": {"$ref": "#/$defs/Id"}, "Round": {"$ref": "#/$defs/Round"}, "Only": {"const": "3.10"}}

    def ref(self, name):
        return {"$ref": "#/$defs/" + name}

    def check(self, schema, value, want):
        for params in ({"properties": {"v": schema}}, {"properties": {}, "oneOf": [{"type": "object", "properties": {"v": schema}}]}):
            tool = {"name": "f", "parameters": {"type": "object", **params, "$defs": self.DEFS}}
            for parser, form in TextOrAnotherType.parsers(self, tool):
                for step in (1, 1000):
                    got = TextOrAnotherType.read(self, parser, form % value, step)[0]
                    self.assertEqual((got, type(got)), (want, type(want)), (schema, value, form[:8], step))

    def test_a_reference_is_the_type_it_names(self):
        for name in ("Id", "Version", "Again", "a~1b~0c", "Opt"):
            self.check(self.ref(name), "3.10", "3.10")
            self.check({**self.ref(name), "description": "d"}, "12345", "12345")
        self.check(self.ref("Opt"), "null", None)
        self.check(self.ref("Count"), "5", 5)

    def test_the_branches_of_a_union_too(self):
        self.check({"anyOf": [self.ref("Id"), {"type": "null"}]}, "3.10", "3.10")
        self.check({"anyOf": [self.ref("Id"), {"type": "null"}]}, "null", None)
        self.check({"allOf": [self.ref("Id")]}, "true", "true")
        self.check({"anyOf": [self.ref("Count"), self.ref("Id")]}, "5", 5)
        self.check({"anyOf": [self.ref("Count"), self.ref("Id")]}, "3.10", "3.10")

    def test_choices_behind_a_reference_are_quoted(self):     # in a union the grammar writes them as JSON (string_choice_union)
        self.check({"anyOf": [self.ref("Version"), {"type": "null"}]}, '"3.10"', "3.10")
        self.check({"anyOf": [self.ref("Version"), self.ref("Only")]}, '"3.10"', "3.10")

    def test_one_that_names_nothing_is_untyped(self):
        for name in ("Absent", "Round", "Id/type/x"):
            self.check(self.ref(name), "words", "words")
            self.check(self.ref(name), "[1]", [1])


UNION = {"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                 "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                   "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}}


class UnionParameters(unittest.TestCase):
    """Parameters sent as a oneOf union are typed by the variant that declares them."""

    def test_each_variant_types_its_parameters(self):
        body = ("<function=automation>\n<parameter=mode>\ncreate\n</parameter>\n"
                "<parameter=name>\n123\n</parameter>\n<parameter=every>\n8\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "create", "name": "123", "every": 8})
        body = ("<function=automation>\n<parameter=mode>\nview\n</parameter>\n"
                "<parameter=id>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "view", "id": "42"})

    def test_streamed(self):
        text = ("<tool_call>\n<function=automation>\n<parameter=name>\n123\n</parameter>\n"
                "<parameter=every>\n8\n</parameter>\n</function>\n</tool_call>")
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[UNION], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"name": "123", "every": 8}, step)


class RepeatedNonStringParameters(unittest.TestCase):
    """A repeated non-string <parameter=X> closes at the first </parameter> instead of merging into a string (#523)."""

    SCHEMA = {"name": "Edit", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "old_string": {"type": "string"},
        "new_string": {"type": "string"}, "replace_all": {"type": "boolean"},
        "count": {"type": "integer"}}}}

    def test_repeated_boolean_and_integer(self):
        body = ("<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
                "<parameter=old_string>\nx\n</parameter>\n<parameter=new_string>\ny\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=count>\n3\n</parameter>\n"
                "<parameter=count>\n3\n</parameter>\n</function>")
        args = parse_tool_call(body, self.SCHEMA).arguments
        self.assertEqual(args, {"file_path": "/tmp/a.v", "old_string": "x", "new_string": "y",
                                "replace_all": False, "count": 3})
        self.assertIs(args["replace_all"], False)

    def test_streamed_repeated_boolean(self):
        text = ("<tool_call>\n<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>")
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            parsed = json.loads(streamed)
            self.assertEqual(parsed, {"file_path": "/tmp/a.v", "replace_all": False}, step)
            self.assertIs(parsed["replace_all"], False, step)

    def test_string_param_still_keeps_reopened_tag(self):
        body = ("<function=Edit>\n<parameter=new_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n"
                "</function>")
        args = parse_tool_call(body, self.SCHEMA).arguments
        self.assertEqual(args["new_string"], "a\n</parameter>\n<parameter=new_string>\nb")


if __name__ == "__main__":
    unittest.main()
