R"json([
  {"parameters": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object",
     "properties": {"content": {"type": "string"}, "done": {"type": "boolean"}}, "required": ["content", "done"]}}},
     "required": ["todos"]},
   "calls": [
     {"text": "{todos:[]}", "arguments": {"todos": []}},
     {"text": "{todos:[{\"content\":\"read it\",\"done\":false}]}", "arguments": {"todos": [{"content": "read it", "done": false}]}},
     {"text": "{todos:[ {\"done\": true, \"content\": \"a, b: c} ] \\\"d\\\" \\\\ \\u00e9\\n\"}, {\"content\":\"\",\"done\":false\n}]}",
      "arguments": {"todos": [{"done": true, "content": "a, b: c} ] \"d\" \\ é\n"}, {"content": "", "done": false}]}}]},
  {"parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}},
     "opts": {"type": "object", "properties": {"i": {"type": "boolean"}, "a:b": {"type": "array", "items": {"type": "number"}},
     "o": {"type": "object"}}}, "mode": {"enum": ["fast", "slow"]}, "n": {"type": "integer"}}, "required": ["pattern"]},
   "calls": [
     {"text": "{pattern:<|\"|>x<|\"|>}", "arguments": {"pattern": "x"}},
     {"text": "{n:-5,opts:{\"i\":true,\"a:b\":[1,2.5,-3e2],\"o\":{\"k\":null,\"l\":{}}},paths:[\"src\",\"a b\"],pattern:<|\"|>\"x\"<|\"|>}",
      "arguments": {"n": -5, "opts": {"i": true, "a:b": [1, 2.5, -300.0], "o": {"k": null, "l": {}}}, "paths": ["src", "a b"], "pattern": "\"x\""}},
     {"text": "{mode:<|\"|>fast<|\"|>,paths:[\n  \"src\"\n],pattern:<|\"|><|\"|>}", "arguments": {"mode": "fast", "paths": ["src"], "pattern": ""}}]},
  {"parameters": {"type": "object", "properties": {"msg": {"anyOf": [{"type": "string"}, {"type": "object",
     "properties": {"t": {"type": "string"}}, "required": ["t"]}]}, "opt": {"type": ["string", "null"]}}, "required": ["msg"]},
   "calls": [
     {"text": "{msg:<|\"|>{\"t\":1}<|\"|>}", "arguments": {"msg": "{\"t\":1}"}},
     {"text": "{msg:{\"t\":\"hi\"},opt:null}", "arguments": {"msg": {"t": "hi"}, "opt": null}}]},
  {"parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "array"}}, "additionalProperties": true},
   "calls": [
     {"text": "{}", "arguments": {}},
     {"text": "{c:<|\"|>z<|\"|>}", "arguments": {"c": "z"}},
     {"text": "{a:<|\"|>x<|\"|>,c:<|\"|>y<|\"|>}", "arguments": {"a": "x", "c": "y"}},
     {"text": "{a:<|\"|>x<|\"|>,b:[\"1\",2],c:<|\"|>y<|\"|>,d:<|\"|>z<|\"|>}", "arguments": {"a": "x", "b": ["1", 2], "c": "y", "d": "z"}}]},
  {"parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": {"type": "array",
     "items": {"type": "string"}}},
   "calls": [
     {"text": "{a:<|\"|>x<|\"|>,c:[\"y\"],d:[]}", "arguments": {"a": "x", "c": ["y"], "d": []}}]}
])json"
