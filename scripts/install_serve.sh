#!/usr/bin/env bash
# 档案 #75/#94/#95/#116/#117/#120/#125：shell仅exec固定Python入口，不吞相位退出码或用heredoc管道。
# 默认编译安装后直接启动正式服务。--qualify-current-fia b|c 单独验证目标卡后退出。
# --variant candidate 使用tools/serving_variants.py统一预设：组合decode、current-only、MTP精简、混合分流及整段prefill。
# --rear-cards 本次使用物理卡4,5,6,7和端口7878；默认配置不变。
# --enable-prefix-caching 本次开启前缀缓存；stable默认关闭，token预算仍为16384。
set -euo pipefail
TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1
exec "${OSCAR_PYTHON:-python3}" -m tools.install_serve "$@"
