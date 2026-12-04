#!/bin/bash
# Lane R: host-RAM watchdog (hormoz rule, decision 7 amended): kills every process of one session of ours if
# MemAvailable drops under <min_GB> (default 6). Exits when the session has no process left.
#   bash repro/mem_watchdog.sh <session_id> <log_file> [min_GB]
SID=$1; LOG=$2; MIN=${3:-6}
echo "$(date -Is) watchdog on session $SID, min ${MIN} GB" >> "$LOG"
others() { ps -o pid=,ppid= -s "$SID" | awk -v me=$$ '$1!=me && $2!=me' | grep -q .; }  # any process of the session but this watchdog and its own pipes
while others; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$MIN" ]; then
    echo "$(date -Is) MemAvailable ${avail} GB < ${MIN}: killing session $SID: $(ps -o pid=,rss=,args= -s $SID | cut -c1-120 | tr '\n' ';')" >> "$LOG"
    pkill -KILL -s "$SID"; break
  fi
  sleep 5
done
echo "$(date -Is) watchdog end" >> "$LOG"
