cd vsrc
pip install -q ruff
T=tests/tool_parsers/test_gigachat3_tool_parser.py
cp ../test_gc.py $T
echo "--- original"; python -m pytest $T -q -p no:cacheprovider --tb=line -k single_delta 2>&1 | tail -6
cp ../gigachat_fixed.py vllm/tool_parsers/gigachat3_tool_parser.py
echo "--- fixed"; python -m pytest $T -q -p no:cacheprovider --tb=short 2>&1 | tail -6
echo "--- ruff"; ruff check $T vllm/tool_parsers/gigachat3_tool_parser.py; ruff format --diff $T vllm/tool_parsers/gigachat3_tool_parser.py
