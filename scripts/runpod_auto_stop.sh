#!/bin/bash
# =============================================================
# scripts/runpod_auto_stop.sh — para o pod (Stop, não Terminate) quando a fila esvaziar
#
# Para só quando a API responde e não há job rodando nem na fila (GET /queue/ → "active":0).
# API ou Redis fora do ar: espera e não para (nunca derruba um treino por engano).
#
# Uso (no pod, depois de enfileirar os jobs):
#   tmux new-session -d -s watch "bash /workspace/llm-annotation/scripts/runpod_auto_stop.sh 2>&1 | tee -a /workspace/auto_stop_$RUNPOD_POD_ID.log; exec bash"
#   API=localhost:8000  INTERVALO=300  (opcionais)
# =============================================================

# Tudo dentro de main: o bash lê a função inteira antes de rodar, então um git pull
# que altere este arquivo não quebra o vigia em execução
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
