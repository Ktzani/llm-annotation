#!/bin/bash
# =============================================================
# scripts/runpod_auto_stop.sh — stops the pod (Stop, not Terminate) when the queue empties
#
# Stops only when the API responds and no job is running or queued (GET /queue/ → "active":0).
# API or Redis down: waits and does not stop (never kills a training run by mistake).
#
# Usage (on the pod, after enqueuing the jobs):
#   tmux new-session -d -s watch "bash /workspace/llm-annotation/scripts/runpod_auto_stop.sh 2>&1 | tee -a /workspace/auto_stop_$RUNPOD_POD_ID.log; exec bash"
#   API=localhost:8000  INTERVALO=300  (optional)
# =============================================================

# Everything inside main: bash reads the whole function before running it, so a git pull
# that changes this file does not break the running watcher
main() {
    local api="${API:-localhost:8000}" intervalo="${INTERVALO:-300}" fila ativos

    while true; do
        fila=$(curl -s "$api/queue/")
        ativos=$(echo "$fila" | grep -o '"active":[0-9]*' | cut -d: -f2)
        echo "$(date '+%F %T') jobs_ativos=${ativos:-sem resposta} worker_vivo=$(echo "$fila" | grep -o '"worker_alive":[a-z]*' | cut -d: -f2)"
        [ "$ativos" = "0" ] && break
        sleep "$intervalo"
    done

    echo "Fila vazia. Parando o pod em 2 min (Ctrl+C para abortar)"
    sleep 120
    runpodctl stop pod "$RUNPOD_POD_ID" || echo "$(date '+%F %T') FALHOU ao parar o pod (pod continua ligado)"
}

main "$@"
exit
