cd vsrc
run() { FUZZ_CHUNK=$1 python -m pytest tests/tool_parsers -q -p no:cacheprovider -k "stream" --tb=no -rf > /tmp/raw_${1:-base}.txt 2>&1; tail -5 /tmp/raw_${1:-base}.txt; cat /tmp/raw_${1:-base}.txt | grep -E "^FAILED|passed|failed" | sed 's/ - .*//' | sort > /tmp/res_${1:-base}.txt; tail -1 /tmp/res_${1:-base}.txt; }
run ""
for c in 1 2 5 whole; do run $c; echo "=== NEW FAILURES chunk=$c"; comm -13 <(grep FAILED /tmp/res_base.txt) <(grep FAILED /tmp/res_$c.txt); done
echo "=== BASE FAILURES"; grep FAILED /tmp/res_base.txt | head -40

echo "=== RAW BASE HEAD"; head -60 /tmp/raw_base.txt
