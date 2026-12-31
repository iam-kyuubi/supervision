cd vsrc
T=tests/tool_parsers/test_gigachat3_tool_parser.py
run() { echo "--- $1 mode=${2:-base}"; FUZZ_CHUNK=$2 python -m pytest $T -q -p no:cacheprovider --tb=short -rf 2>&1 | grep -E "^FAILED|passed|failed|Error" | sed 's/ - .*//'; }
for m in "" t2 t3 t8 whole; do run original "$m"; done
cp ../gigachat_fixed.py vllm/tool_parsers/gigachat3_tool_parser.py
for m in "" t2 t3 t8 whole; do run fixed "$m"; done
echo "--- fixed: full tool_parsers suite (default 1 token)"
python -m pytest tests/tool_parsers -q -p no:cacheprovider --tb=short -rf 2>&1 | grep -E "^FAILED|passed|failed" | sed 's/ - .*//'
