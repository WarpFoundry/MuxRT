# Shared by the sequential capture and replay checks.
panel_hash() {
    case "$1" in
        --holdout) echo bb7f26fce63974983ec17eb6ef5766e9a6eeb20397d606745037a2386e188c66 ;;
        --development) awk '$2=="questions.json"{print $1}' "$2/panels.sha256" ;;
        *) return 2 ;;
    esac
}
