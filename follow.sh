#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${AS2_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$py" ]]; then
    echo "请先运行 bash scripts/setup.sh cu128 或 bash scripts/setup.sh cpu。" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENVINO_TELEMETRY_OPTOUT=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=False
case "${1:-}" in
    --preview|--live|--check|--bench|--replay|--simulate)
        bash scripts/build_linkage.sh || echo '点云加速模块编译失败，使用原有 SciPy 聚类。' >&2 ;;
esac
case "${1:-}" in
    --model-check)
        "$py" scripts/weights.py --check-only
        exec "$py" scripts/check_models.py ;;
    --maps) exec "$py" app/inventory60.py ;;
    --export-media) shift; exec "$py" app/media66.py "$@" ;;
    --replay|--simulate) exec "$py" app/run50.py "$@" ;;
    --timing-test) exec "$py" app/bench62.py ;;
    --bench) shift; exec "$py" app/bench59.py "$@" ;;
    --box-test) exec "$py" app/check_box56.py ;;
    --check|--sdk-check)
        work="$(mktemp -d)"
        trap 'rm -rf -- "$work"' EXIT
        export HOME="$work" PYTHONDONTWRITEBYTECODE=1
        if [[ "$1" == --sdk-check ]]; then
            for child in core/rx43.py app/sport56.py; do
                "$py" -I -S "$child" check --interface lo --domain 0 --out "$work"
            done
            exit 0
        fi
        for suite in test_reverse63 tests62 tests61 tests60 tests59 tests58 tests57 tests50 tests63 tests65 tests66 test_media66 verify_strict32; do
            "$py" "app/$suite.py"
        done
        export PYTHONPATH="$PWD"
        (cd core && "$py" -m unittest tests35 tests45 tests47 tests17)
        ;;
    --preview|--live|--reverse-test)
        if command -v pgrep >/dev/null && pgrep -u "$(id -u)" -f '(^|/|[[:space:]])(as2_(r[0-9_]+|rgb|box21)|app|core)/(run|preview49|preview50|sport[0-9]+|reverse63|box)[.]py([[:space:]]|$)' >/dev/null; then
            echo "请先退出其他 AS2 程序。" >&2
            exit 2
        fi
        if [[ "$1" == --reverse-test ]]; then
            shift
            exec "$py" -I -S -u app/reverse63.py "$@"
        fi
        exec "$py" app/preview50.py "$@" ;;
    --help|-h) echo '离线  --check  --model-check  --sdk-check  --simulate  --replay 报告.zip  --maps  --bench  --timing-test  --box-test'
               echo '本机录制  --live 或 --preview 追加 --record-media --shot-every 3   离线导出  --export-media 实验目录'
               echo '连接设备  --preview  --live  --reverse-test --live。请先阅读 README.md。' ;;
    *) echo '请运行 bash follow.sh --help 查看可用模式。' >&2; exit 2 ;;

esac
