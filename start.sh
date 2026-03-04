#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# start.sh — Sign Language Translator startup script
#
# Usage:
#   ./start.sh              → start the web server (assumes already set up)
#   ./start.sh --setup      → full first-time setup then start
#   ./start.sh --webcam     → launch standalone webcam test (no server)
#   ./start.sh --train      → re-extract landmarks + retrain model only
#   ./start.sh --download   → re-download dataset only
#   ./start.sh --stop       → stop a running server on port 8000
#   ./start.sh --help       → show this help
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
LOG_DIR="${SCRIPT_DIR}/logs"
LOG_FILE="${LOG_DIR}/server.log"
PID_FILE="${LOG_DIR}/server.pid"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# ── Colors ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*" >&2; }
banner()  { echo -e "\n${BOLD}$*${RESET}\n"; }

# ── Helpers ───────────────────────────────────────────────────────────────────

check_python() {
    if ! command -v "$PYTHON" &>/dev/null; then
        error "Python not found. Set PYTHON= to your interpreter path."
        exit 1
    fi
    PY_VER=$("$PYTHON" -c "import sys; print('%d.%d' % sys.version_info[:2])")
    info "Python $PY_VER at $(command -v $PYTHON)"
}

check_deps() {
    local missing=()
    for pkg in mediapipe cv2 fastapi uvicorn sklearn pyttsx3; do
        "$PYTHON" -c "import $pkg" 2>/dev/null || missing+=("$pkg")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        warn "Missing packages: ${missing[*]}"
        warn "Run:  pip install -r requirements.txt   (or ./start.sh --setup)"
        return 1
    fi
    success "All required packages are installed."
}

check_model() {
    if [[ ! -f "${SCRIPT_DIR}/models/rf_classifier.pkl" ]]; then
        warn "No trained model found."
        warn "Run:  ./start.sh --setup   (or ./start.sh --train)"
        return 1
    fi
    success "Trained model found."
    # Print accuracy from metadata if available
    local meta="${SCRIPT_DIR}/models/model_metadata.json"
    if [[ -f "$meta" ]]; then
        ACC=$("$PYTHON" -c "import json; d=json.load(open('$meta')); print(f\"{d.get('model_type','?')} | test_acc={d.get('test_accuracy','?')} | {d.get('n_labels','?')} labels\")" 2>/dev/null || true)
        [[ -n "$ACC" ]] && info "  $ACC"
    fi
}

is_port_free() {
    ! lsof -i TCP:"$PORT" -sTCP:LISTEN -t &>/dev/null
}

start_server() {
    mkdir -p "$LOG_DIR"

    if ! is_port_free; then
        warn "Port $PORT is already in use."
        EXISTING_PID=$(lsof -i TCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | head -1)
        warn "PID $EXISTING_PID is occupying port $PORT."
        read -rp "Kill it and continue? [y/N] " answer
        if [[ "${answer,,}" == "y" ]]; then
            kill "$EXISTING_PID" && sleep 1
            success "Killed PID $EXISTING_PID."
        else
            error "Aborted."
            exit 1
        fi
    fi

    banner "Starting Sign Language Translator server…"
    info "  Host:    $HOST"
    info "  Port:    $PORT"
    info "  Log:     $LOG_FILE"
    info "  URL:     http://localhost:$PORT"

    # Launch uvicorn in background, capturing its PID
    cd "$SCRIPT_DIR"
    nohup "$PYTHON" -m uvicorn app.main:app \
        --host "$HOST" \
        --port "$PORT" \
        --reload \
        >> "$LOG_FILE" 2>&1 &
    SERVER_PID=$!
    echo "$SERVER_PID" > "$PID_FILE"

    # Wait up to 8 seconds for the server to accept connections
    info "Waiting for server to come up…"
    for i in $(seq 1 16); do
        sleep 0.5
        if ! is_port_free; then
            success "Server is up! (PID $SERVER_PID)"
            echo ""
            echo -e "  ${BOLD}Open in browser:${RESET}  http://localhost:${PORT}"
            echo -e "  ${BOLD}API docs:${RESET}         http://localhost:${PORT}/docs"
            echo -e "  ${BOLD}Stop server:${RESET}      ./start.sh --stop"
            echo -e "  ${BOLD}Live logs:${RESET}        tail -f ${LOG_FILE}"
            echo ""

            # Try to open the browser on macOS
            if command -v open &>/dev/null; then
                sleep 1
                open "http://localhost:${PORT}" &>/dev/null &
            fi
            return 0
        fi
    done

    error "Server did not come up within 8 seconds."
    error "Check logs: tail -f $LOG_FILE"
    exit 1
}

stop_server() {
    if [[ -f "$PID_FILE" ]]; then
        PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            kill "$PID"
            rm -f "$PID_FILE"
            success "Server (PID $PID) stopped."
        else
            warn "PID $PID is not running. Cleaning up stale PID file."
            rm -f "$PID_FILE"
        fi
    else
        # Fall back to lsof
        PIDS=$(lsof -i TCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null || true)
        if [[ -n "$PIDS" ]]; then
            echo "$PIDS" | xargs kill
            success "Stopped process(es) on port $PORT."
        else
            warn "No server running on port $PORT."
        fi
    fi
}

run_setup() {
    banner "Sign Language Translator — First-Time Setup"
    check_python
    cd "$SCRIPT_DIR"
    "$PYTHON" setup.py
}

run_train() {
    banner "Re-training model…"
    check_python
    cd "$SCRIPT_DIR"
    info "Step 1/2: Extracting MediaPipe landmarks…"
    "$PYTHON" scripts/extract_landmarks.py
    info "Step 2/2: Training classifier…"
    "$PYTHON" scripts/train_model.py
    success "Training complete."
}

run_download() {
    banner "Downloading dataset…"
    check_python
    cd "$SCRIPT_DIR"
    "$PYTHON" scripts/download_dataset.py
}

run_webcam() {
    banner "Launching standalone webcam test…"
    check_python
    check_model || { error "Train a model first."; exit 1; }
    cd "$SCRIPT_DIR"
    "$PYTHON" scripts/test_webcam.py
}

show_help() {
    echo ""
    echo -e "${BOLD}Sign Language Translator — start.sh${RESET}"
    echo ""
    echo "  ./start.sh              Start the web server"
    echo "  ./start.sh --setup      First-time setup (download + train + start)"
    echo "  ./start.sh --webcam     Standalone real-time webcam test"
    echo "  ./start.sh --train      Re-extract landmarks and retrain model"
    echo "  ./start.sh --download   Re-download the ASL dataset"
    echo "  ./start.sh --stop       Stop a running server on port \$PORT"
    echo "  ./start.sh --help       Show this help"
    echo ""
    echo "Environment variables:"
    echo "  PYTHON=python3          Python interpreter to use"
    echo "  HOST=0.0.0.0            Server bind address"
    echo "  PORT=8000               Server port"
    echo ""
}

# ── Main ─────────────────────────────────────────────────────────────────────

MODE="${1:-}"

case "$MODE" in
    --setup)
        run_setup
        echo ""
        start_server
        ;;
    --webcam)
        run_webcam
        ;;
    --train)
        run_train
        ;;
    --download)
        run_download
        ;;
    --stop)
        stop_server
        ;;
    --help|-h)
        show_help
        ;;
    "")
        check_python
        check_deps   || true   # warn but don't abort
        check_model  || true   # warn but don't abort
        start_server
        ;;
    *)
        error "Unknown option: $MODE"
        show_help
        exit 1
        ;;
esac
