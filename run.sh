cd vsrc
run() { FUZZ_CHUNK=$1 python -m pytest tests/tool_parsers -q -p no:cacheprovider -k "stream" --tb=no -rf 2>&1 | grep -E "^FAILED|passed|failed" | sed 's/ - .*//' | sort > /tmp/res_${1:-base}.txt; tail -1 /tmp/res_${1:-base}.txt; }
run ""
for c in 1 2 5 whole; do run $c; echo "=== NEW FAILURES chunk=$c"; comm -13 <(grep FAILED /tmp/res_base.txt) <(grep FAILED /tmp/res_$c.txt); done
echo "=== BASE FAILURES"; grep FAILED /tmp/res_base.txt | head -40
