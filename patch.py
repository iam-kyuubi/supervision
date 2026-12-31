p = "vsrc/tests/tool_parsers/utils.py"
s = open(p).read()
s = s.replace('''def split_string_into_token_deltas(tokenizer: TokenizerLike, text: str) -> list[str]:
''', '''def split_string_into_token_deltas(tokenizer: TokenizerLike, text: str) -> list[str]:
    import os
    _c = os.environ.get("FUZZ_CHUNK")
    if _c == "whole":
        return [text]
    if _c:
        n = int(_c)
        return [text[i : i + n] for i in range(0, len(text), n)]
''', 1)
s = s.replace("assert_one_tool_per_delta: bool = True,\n) -> tuple", "assert_one_tool_per_delta: bool = not __import__('os').environ.get('FUZZ_CHUNK'),\n) -> tuple", 1)
s = s.replace("assert_one_tool_per_delta: bool = True,\n) -> StreamingToolReconstructor", "assert_one_tool_per_delta: bool = not __import__('os').environ.get('FUZZ_CHUNK'),\n) -> StreamingToolReconstructor", 1)
open(p, "w").write(s)
print(s.count("FUZZ_CHUNK"))
