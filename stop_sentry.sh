#!/bin/bash
# 关闭正在运行的 sentry_xbh 进程
# 用法: ./stop_sentry.sh
# 逻辑: 先 SIGINT（等价 Ctrl+C，走 tools::Exiter 优雅退出），
#       等待 3 秒仍未退出则 SIGKILL 强杀

TARGET="sentry_xbh"
PATTERN="build/sentry_xbh"
TIMEOUT=3

# 按进程名精确匹配，同时兼容 ./build/sentry_xbh 的启动方式
find_pids() {
    { pgrep -x "$TARGET" 2>/dev/null; pgrep -f "$PATTERN" 2>/dev/null; } \
        | sort -u | grep -vx "$$"
}

PIDS=$(find_pids)

if [ -z "$PIDS" ]; then
    echo "[stop_sentry] 未检测到 $TARGET 正在运行"
    exit 0
fi

echo "[stop_sentry] 检测到 $TARGET 正在运行，PID: $(echo $PIDS)"
echo "[stop_sentry] 发送 SIGINT (Ctrl+C)，等待优雅退出 ..."
kill -INT $PIDS 2>/dev/null

for _ in $(seq 1 $((TIMEOUT * 10))); do
    [ -z "$(find_pids)" ] && break
    sleep 0.1
done

PIDS=$(find_pids)
if [ -n "$PIDS" ]; then
    echo "[stop_sentry] ${TIMEOUT}s 内未退出，发送 SIGKILL，PID: $(echo $PIDS)"
    kill -9 $PIDS 2>/dev/null
    sleep 0.5
fi

PIDS=$(find_pids)
if [ -n "$PIDS" ]; then
    echo "[stop_sentry] 关闭失败，仍存在 PID: $(echo $PIDS)" >&2
    exit 1
fi

echo "[stop_sentry] 已关闭 $TARGET（若由 sentry.sh 的 while 循环启动，2 秒后会自动重启）"
exit 0
