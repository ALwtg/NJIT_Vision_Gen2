#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""断电原因排查记录器：温度 / 功耗 / 供电 / 负载 全量采样

背景
----
本机（hero，i7-13620H，6P+4E/16 线程）在跑 build/sentry_xbh 时曾多次整机突然断电：
last -x 里没有任何正常 shutdown 记录、内核日志在断电瞬间被直接截断、没有 Oops/MCE，
属于 EC / 供电侧直接切电。要确定到底是「过热保护」「功耗/电流超限」还是「适配器/电池
供电异常」，必须在断电前把现场数据持续写盘。

本脚本就是那个黑匣子，按周期记录：

* 温度：所有 hwmon（coretemp 每核/封装、nvme、acpitz）、thermal_zone、
  以及 coretemp 的 max/crit/emergency 阈值
* 功耗：RAPL（package-0 / core / uncore / dram / psys）能量差分算成功率，
  曲线突然抬升就是断电前兆
* 供电：电池电压/电流/功率/容量/健康、适配器是否在线（拔电瞬间最关键）
* 频率与温度墙：每核 scaling_cur/max/min_freq、thermal_throttle 计数、
  intel_pstate 的 no_turbo / max_perf_pct（降频会直接暴露）
* 负载：loadavg、每核利用率、内存/PSI 压力、Top-N 进程 CPU、磁盘 IO
* 外围：GPU（nvidia-smi 或 i915/amdgpu sysfs）、风扇转速、/dev/video* 节点
  及占用它们的进程、视觉程序（sentry_xbh 等）的存活状态

设计
----
1. 仅依赖 Python 标准库（/sys、/proc），云端 Ubuntu 开箱即用；nvidia-smi 缺失不影响。
2. 每条记录 write + flush + fsync，断电最多丢一个采样周期。
3. 三档采样：快档（温度/频率/RAPL/供电，默认 0.2s）、慢档（负载/进程/GPU/磁盘，
   默认 1s）、超慢档（相机节点占用者/进程存活，默认 5s）。
4. 关键状态变化额外写 type=event 记录（掉电、电池状态变化、温度越过
   85/90/95/100/105 度、降频、节流计数增加、视觉进程消失等），便于 grep。
5. 启动时自动检查上一次日志是否「没有收尾」，并打印上次断电前现场摘要。
6. RAPL 的 energy_uj 是 0400 root，普通用户读不到功耗，建议用 sudo 运行；
   若机器没有电池/适配器节点（台式机/迷你主机），供电电压电流本就无从读取。

用法
----
    ./shutdown_log.py                        # 0.2s 采样，日志写到 ../logs/
    ./shutdown_log.py -i 0.1                 # 更密
    ./shutdown_log.py -i 0.5 --slow 2        # 更省 IO
    ./shutdown_log.py --duration 600         # 只跑 10 分钟
    ./shutdown_log.py --once                 # 采一次就退出（自检）
    tail -f ../logs/shutdown_latest.jsonl    # 实时观察

断电重启后排查
--------------
    ls -t ../logs/shutdown_*.jsonl | head -1     # 断电前那个文件
    tail -3 "$(ls -t ../logs/shutdown_*.jsonl | head -1)"   # 现场最后时刻
    grep '"type":"event"' <上面那个文件>         # 关键事件

0.2s 采样约产生 4~8 KB/s（约 20 MB/小时），超过 --max-log-mb 自动切分。
"""

import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def rd(path):
    """读取文本文件，失败返回 None。"""
    try:
        with open(path, "r", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def rdn(path):
    """读取数值，失败返回 None；非数值原样返回字符串。"""
    v = rd(path)
    if v is None or v == "":
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def read_uptime():
    v = rd("/proc/uptime")
    if not v:
        return None
    try:
        return round(float(v.split()[0]), 2)
    except (ValueError, IndexError):
        return None


# --------------------------------------------------------------------------
# 温度 / 风扇 / 电压电流：hwmon
# --------------------------------------------------------------------------

class Hwmon:
    """把所有 /sys/class/hwmon 下的传感器统一成扁平 dict。"""

    SENSOR_PREFIXES = ("temp", "fan", "in", "curr", "power", "energy", "humidity")

    def __init__(self):
        self.dirs = []
        for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            name = rd(os.path.join(hw, "name")) or "unknown"
            self.dirs.append((hw, name))
        self._labels = {}
        self.thresholds = {}  # 阈值只需采一次，meta 里会带上
        self.sample()         # 预热：填好 label 与阈值

    def _label(self, path):
        # path 形如 .../temp1_input -> 读 .../temp1_label
        base = path[: -len("_input")]
        lp = base + "_label"
        if lp not in self._labels:
            self._labels[lp] = rd(lp)
        return self._labels[lp]

    @staticmethod
    def _convert(prefix, raw):
        if not isinstance(raw, (int, float)):
            return raw
        if prefix == "temp":
            return round(raw / 1000.0, 1)          # 毫摄氏度 -> 摄氏度
        if prefix == "fan":
            return int(raw)                        # rpm
        if prefix == "in":
            return round(raw / 1000.0, 3)          # mV -> V
        if prefix == "curr":
            return round(raw / 1000.0, 3)          # mA -> A
        if prefix in ("power",):
            return round(raw / 1e6, 3)             # uW -> W
        if prefix == "energy":
            return round(raw / 1e6, 3)             # uWh -> Wh
        return raw

    def sample(self, hw=None):
        """返回 {名字: 值}；hw 不为 None 时只采该块（慢档分块用）。"""
        out = {}
        dirs = [(hw, dict(self.dirs).get(hw, os.path.basename(hw)))] if hw else self.dirs
        for path, name in dirs:
            try:
                entries = os.listdir(path)
            except OSError:
                continue
            idx = os.path.basename(path)
            for fn in entries:
                prefix = None
                for p in self.SENSOR_PREFIXES:
                    if fn.startswith(p) and fn.endswith("_input"):
                        prefix = p
                        break
                if prefix is None:
                    continue
                val = rdn(os.path.join(path, fn))
                if val is None:
                    continue
                key = "%s(%s):%s" % (name, idx, self._label(os.path.join(path, fn)) or fn[:-6])
                out[key] = self._convert(prefix, val)
                if prefix == "temp" and key not in self.thresholds:
                    th = {}
                    for suf in ("_max", "_crit", "_emergency"):
                        tv = rdn(os.path.join(path, fn[: -len("_input")] + suf))
                        if tv is not None:
                            th[suf] = self._convert("temp", tv)
                    self.thresholds[key] = th
        return out


# --------------------------------------------------------------------------
# RAPL 功耗
# --------------------------------------------------------------------------

class Rapl:
    def __init__(self):
        self.zones = {}   # name -> (energy_path, max_range)
        self.prev = {}    # name -> (energy, mono)
        # 注意：不能用 glob(..., recursive=True)——sysfs 里的 subsystem 符号链接
        # 会构成环，递归遍历会走不完。这里按已知的两级目录结构显式枚举。
        cands = glob.glob("/sys/class/powercap/intel-rapl*/energy_uj")
        cands += glob.glob("/sys/devices/virtual/powercap/intel-rapl/*/*/energy_uj")
        seen = set()
        for p in sorted(cands):
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            d = os.path.dirname(p)
            name = rd(os.path.join(d, "name")) or os.path.basename(d)
            maxr = rdn(os.path.join(d, "max_energy_range_uj"))
            self.zones[name] = (p, maxr)
        # energy_uj 默认 0400 root，普通用户读不到，功耗会全为空
        self.no_perm = [n for n, (p, _) in self.zones.items() if not os.access(p, os.R_OK)]

    def sample(self, mono):
        out = {}
        for name, (path, maxr) in self.zones.items():
            e = rdn(path)
            if not isinstance(e, (int, float)):
                continue
            prev = self.prev.get(name)
            if prev is not None and mono > prev[1]:
                de = e - prev[0]
                if de < 0 and isinstance(maxr, (int, float)) and maxr > 0:
                    de += maxr  # 计数器回绕
                if de >= 0:
                    out[name + "_W"] = round(de / 1e6 / (mono - prev[1]), 2)
            self.prev[name] = (e, mono)
        return out


# --------------------------------------------------------------------------
# CPU 频率 / 节流计数
# --------------------------------------------------------------------------

class FreqReader:
    def __init__(self, ncpu):
        self.cur = []
        self.maxp = []
        self.minp = []
        for c in range(ncpu):
            b = "/sys/devices/system/cpu/cpu%d/cpufreq" % c
            if os.path.isdir(b):
                self.cur.append(os.path.join(b, "scaling_cur_freq"))
                self.maxp.append(os.path.join(b, "scaling_max_freq"))
                self.minp.append(os.path.join(b, "scaling_min_freq"))
            else:
                self.cur.append(None)
                self.maxp.append(None)
                self.minp.append(None)

    @staticmethod
    def _mhz(path):
        if not path:
            return None
        v = rdn(path)
        if isinstance(v, (int, float)):
            return int(round(v / 1000.0))
        return None

    def detail(self):
        return {
            "cur": [self._mhz(p) for p in self.cur],
            "max": [self._mhz(p) for p in self.maxp],
            "min": [self._mhz(p) for p in self.minp],
        }

    def summary(self):
        cur = [self._mhz(p) for p in self.cur]
        mx = [self._mhz(p) for p in self.maxp]
        vals = [v for v in cur if v]
        if not vals:
            return None, None
        return {
            "avg": int(sum(vals) / len(vals)),
            "max": max(vals),
            "min": min(vals),
            "ncpu": len(vals),
        }, mx


class ThrottleReader:
    """coretemp 每核节流计数，增加即说明撞了温度/功耗墙。"""

    def __init__(self, ncpu):
        self.paths = []
        for c in range(ncpu):
            b = "/sys/devices/system/cpu/cpu%d/thermal_throttle" % c
            if os.path.isdir(b):
                self.paths.append({
                    "cpu": c,
                    "core": os.path.join(b, "core_throttle_count"),
                    "pkg": os.path.join(b, "package_throttle_count"),
                    "pkg_ms": os.path.join(b, "package_throttle_total_time_ms"),
                })

    def sample(self):
        out = {"core": 0, "pkg": 0, "pkg_ms": 0}
        for p in self.paths:
            for k, f in (("core", "core"), ("pkg", "pkg"), ("pkg_ms", "pkg_ms")):
                v = rdn(p[f])
                if isinstance(v, (int, float)):
                    out[k] += int(v)
        return out


# --------------------------------------------------------------------------
# 供电：电池 / 适配器
# --------------------------------------------------------------------------

class PowerSupply:
    VOLT = ("voltage_now", "voltage_min_design", "voltage_max_design",
            "input_voltage_limit", "voltage_now_avg")
    CURR = ("current_now", "input_current_limit", "current_now_avg")
    POW = ("power_now", "power_now_avg")
    ENERGY = ("energy_now", "energy_full", "energy_full_design")
    CHARGE = ("charge_now", "charge_full", "charge_full_design")

    def __init__(self):
        self.dirs = [(d, os.path.basename(d)) for d in sorted(glob.glob("/sys/class/power_supply/*"))]

    @staticmethod
    def _conv(attr, raw):
        if not isinstance(raw, (int, float)):
            return raw
        if attr in PowerSupply.VOLT:
            return round(raw / 1e6, 3)
        if attr in PowerSupply.CURR:
            return round(raw / 1e6, 3)
        if attr in PowerSupply.POW:
            return round(raw / 1e6, 3)
        if attr in PowerSupply.ENERGY:
            return round(raw / 1e6, 3)
        if attr in PowerSupply.CHARGE:
            return round(raw / 1e6, 4)
        if attr == "temp":
            return round(raw / 10.0, 1)
        return raw

    def sample(self):
        out = {}
        for path, name in self.dirs:
            try:
                entries = os.listdir(path)
            except OSError:
                continue
            for fn in entries:
                if fn == "uevent" or fn.endswith(("_alarm",)):
                    continue
                fp = os.path.join(path, fn)
                if not os.path.isfile(fp):
                    continue
                val = rdn(fp)
                if val is None:
                    continue
                out["%s:%s" % (name, fn)] = self._conv(fn, val)
        return out


# --------------------------------------------------------------------------
# 负载：/proc 解析
# --------------------------------------------------------------------------

def is_partition(name):
    """跳过 /proc/diskstats 里的分区，避免日志里重复一堆 p1/p2。"""
    if name.startswith("nvme"):
        return "p" in name.split("n", 1)[-1]
    if name.startswith("mmcblk"):
        return "p" in name
    return name[-1:].isdigit()


def read_cpu_stat():
    total = None
    per = {}
    data = rd("/proc/stat")
    if not data:
        return None, {}
    for line in data.splitlines():
        if not line.startswith("cpu"):
            continue
        f = line.split()
        try:
            vals = [int(x) for x in f[1:]]
        except ValueError:
            continue
        if not vals:
            continue
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        tot = sum(vals)
        if f[0] == "cpu":
            total = (tot, idle)
        else:
            per[f[0]] = (tot, idle)
    return total, per


def util_from(prev, cur):
    if not prev or not cur:
        return None
    dt = cur[0] - prev[0]
    di = cur[1] - prev[1]
    if dt <= 0:
        return None
    return round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)


class ProcSampler:
    def __init__(self, ncpu):
        self.ncpu = ncpu
        self.prev = {}
        self.prev_total = None

    def sample(self, top_n):
        total, _ = read_cpu_stat()
        procs = {}
        try:
            entries = os.listdir("/proc")
        except OSError:
            entries = []
        for e in entries:
            if not e.isdigit():
                continue
            pid = int(e)
            try:
                with open("/proc/%d/stat" % pid, "rb") as f:
                    b = f.read().decode("utf-8", "replace")
            except OSError:
                continue
            l = b.find("(")
            r = b.rfind(")")
            if l < 0 or r < 0:
                continue
            comm = b[l + 1:r]
            parts = b[r + 2:].split()
            if len(parts) < 22:
                continue
            try:
                jif = int(parts[11]) + int(parts[12])
                threads = int(parts[17])
                rss = int(parts[21]) * 4096
            except ValueError:
                continue
            procs[pid] = (comm, jif, threads, rss)

        dtj = None
        if total and self.prev_total:
            dtj = total[0] - self.prev_total[0]
        self.prev_total = total

        rows = []
        for pid, (comm, jif, threads, rss) in procs.items():
            p = self.prev.get(pid)
            cpu = None
            if p and dtj and dtj > 0:
                cpu = round((jif - p) / float(dtj) * 100.0 * self.ncpu, 1)
            rows.append({"pid": pid, "name": comm, "cpu": cpu, "thr": threads,
                         "rss_mb": round(rss / 1048576.0, 1)})
        self.prev = {pid: v[1] for pid, v in procs.items()}
        rows.sort(key=lambda x: (x["cpu"] is None, -(x["cpu"] or 0)))
        return rows[:top_n], len(procs)


def collect_mem():
    out = {}
    data = rd("/proc/meminfo") or ""
    want = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Dirty", "Writeback",
            "SwapTotal", "SwapFree")
    for line in data.splitlines():
        k, _, rest = line.partition(":")
        if k in want:
            try:
                out[k] = int(rest.split()[0])
            except (ValueError, IndexError):
                pass
    return out


def collect_pressure():
    out = {}
    for name in ("cpu", "io", "memory"):
        data = rd("/proc/pressure/" + name)
        if not data:
            continue
        for line in data.splitlines():
            f = line.split()
            if not f:
                continue
            d = {}
            for kv in f[1:]:
                k, _, v = kv.partition("=")
                try:
                    d[k] = float(v)
                except ValueError:
                    pass
            out["%s.%s" % (name, f[0])] = d
    return out


class DiskSampler:
    def __init__(self):
        self.prev = {}

    def sample(self, mono):
        out = {}
        data = rd("/proc/diskstats")
        if not data:
            return out
        for line in data.splitlines():
            f = line.split()
            if len(f) < 14:
                continue
            name = f[2]
            if not (name.startswith(("nvme", "sd", "vd", "mmcblk", "xvd"))):
                continue
            if is_partition(name):
                continue
            try:
                rs = int(f[5]) * 512
                ws = int(f[9]) * 512
            except ValueError:
                continue
            p = self.prev.get(name)
            if p and mono > p[2]:
                dt = mono - p[2]
                out[name] = {
                    "rd_MBps": round((rs - p[0]) / 1048576.0 / dt, 2),
                    "wr_MBps": round((ws - p[1]) / 1048576.0 / dt, 2),
                }
            self.prev[name] = (rs, ws, mono)
        return out


# --------------------------------------------------------------------------
# GPU / 相机节点
# --------------------------------------------------------------------------

def collect_gpu():
    out = {}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            p = subprocess.run(
                [smi, "--query-gpu=name,temperature.gpu,utilization.gpu,power.draw,power.limit,"
                      "clocks.gr,clocks.mem,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=1.2)
            if p.returncode == 0 and p.stdout.strip():
                parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
                keys = ("name", "temp_C", "util_pct", "power_W", "power_limit_W",
                        "clock_core_MHz", "clock_mem_MHz", "mem_used_MB")
                out["nvidia"] = dict(zip(keys, parts))
        except (OSError, subprocess.SubprocessError):
            pass

    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        for base in (card, os.path.join(card, "device")):
            for key in ("gt_cur_freq_mhz", "gt_act_freq_mhz", "gt_max_freq_mhz",
                        "gpu_busy_percent", "power1_average", "temp1_input",
                        "mem_info_vram_used"):
                fp = os.path.join(base, key)
                if os.path.exists(fp):
                    v = rdn(fp)
                    if v is not None:
                        out["%s/%s" % (os.path.basename(card), key)] = v
    return out


def collect_video_nodes():
    return sorted(os.path.basename(p) for p in glob.glob("/dev/video*"))


def collect_video_users():
    users = []
    try:
        pids = [e for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return users
    for e in pids:
        fdir = "/proc/%s/fd" % e
        try:
            fds = os.listdir(fdir)
        except OSError:
            continue
        found = set()
        for fd in fds:
            try:
                target = os.readlink("%s/%s" % (fdir, fd))
            except OSError:
                continue
            if target.startswith("/dev/video"):
                found.add(os.path.basename(target))
        if found:
            users.append({
                "pid": int(e),
                "name": rd("/proc/%s/comm" % e) or "?",
                "devices": sorted(found),
            })
    return users


VISION_NAMES = ("sentry_xbh", "sentry", "sentry_debug", "sentry_multithread",
                "hero", "infantry", "sentry_thread")


def collect_vision_procs():
    out = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for e in entries:
        if not e.isdigit():
            continue
        comm = rd("/proc/%s/comm" % e)
        if not comm or comm not in VISION_NAMES:
            continue
        stat = rd("/proc/%s/stat" % e) or ""
        start = None
        r = stat.rfind(")")
        if r > 0:
            parts = stat[r + 2:].split()
            if len(parts) > 19:
                try:
                    start = int(parts[19])
                except ValueError:
                    start = None
        out.append({"pid": int(e), "name": comm, "start_ticks": start})
    return out


# --------------------------------------------------------------------------
# 日志写入（每条 fsync）
# --------------------------------------------------------------------------

class Writer:
    def __init__(self, log_dir, max_bytes):
        self.log_dir = log_dir
        self.max_bytes = max_bytes
        os.makedirs(log_dir, exist_ok=True)
        self.f = None
        self.path = None
        self.size = 0
        self._open_new()

    def _open_new(self):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.log_dir, "shutdown_%s.jsonl" % stamp)
        path = base
        i = 1
        while os.path.exists(path):
            path = "%s_%d.jsonl" % (base[:-6], i)
            i += 1
        self.path = path
        self.f = open(path, "a", encoding="utf-8")
        self.size = 0
        try:
            dfd = os.open(self.log_dir, os.O_RDONLY)
            os.fsync(dfd)
            os.close(dfd)
        except OSError:
            pass
        link = os.path.join(self.log_dir, "shutdown_latest.jsonl")
        try:
            if os.path.islink(link) or os.path.exists(link):
                os.unlink(link)
            os.symlink(os.path.basename(path), link)
        except OSError:
            pass

    def write(self, obj):
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        try:
            self.f.write(line + "\n")
            self.f.flush()
            os.fsync(self.f.fileno())          # 断电最多丢一个采样周期
        except OSError as exc:
            sys.stderr.write("写日志失败: %s\n" % exc)
            return
        self.size += len(line.encode("utf-8")) + 1
        if self.max_bytes and self.size >= self.max_bytes:
            self.close()
            self._open_new()

    def close(self):
        if self.f:
            try:
                self.f.flush()
                os.fsync(self.f.fileno())
                self.f.close()
            except OSError:
                pass
            self.f = None


def tail_lines(path, n, chunk=16384):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - chunk))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = [l for l in data.splitlines() if l.strip()]
    return lines[-n:]


def previous_run(log_dir, boot_id):
    """找出上一次没有正常收尾的日志，返回末尾记录。"""
    files = [p for p in sorted(glob.glob(os.path.join(log_dir, "shutdown_*.jsonl")))
             if not os.path.islink(p)]
    for path in reversed(files):
        lines = tail_lines(path, 2)
        if not lines:
            continue
        try:
            last = json.loads(lines[-1])
        except ValueError:
            last = {"raw": lines[-1][:400]}
        abnormal = last.get("type") != "session_end"
        return {"file": path, "last": last, "abnormal": abnormal}
    return None


# --------------------------------------------------------------------------
# 采集主逻辑
# --------------------------------------------------------------------------

class Sampler:
    def __init__(self, top_n=8):
        self.ncpu = os.cpu_count() or 1
        self.top_n = top_n
        self.hwmon = Hwmon()
        self.rapl = Rapl()
        self.psu = PowerSupply()
        self.freq = FreqReader(self.ncpu)
        self.throttle = ThrottleReader(self.ncpu)
        self.proc = ProcSampler(self.ncpu)
        self.disk = DiskSampler()
        self.prev_cpu = read_cpu_stat()
        self.prev_slow_cpu = None
        self.prev_throttle = None
        self.prev_psu = {}
        self.prev_vision = set()
        self.prev_temp_bucket = None
        self.prev_maxperf = None
        self.prev_no_turbo = None
        self.n = 0

    # ---------------- meta ----------------

    def meta(self, log_dir):
        cpuinfo = rd("/proc/cpuinfo") or ""
        model = None
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
        osrel = {}
        for line in (rd("/etc/os-release") or "").splitlines():
            k, _, v = line.partition("=")
            if k in ("PRETTY_NAME", "VERSION_ID"):
                osrel[k] = v.strip().strip('"')
        try:
            free = shutil.disk_usage(log_dir)
            disk = {"total_GB": round(free.total / 1e9, 1), "free_GB": round(free.free / 1e9, 1)}
        except OSError:
            disk = {}
        return {
            "type": "meta",
            "ts": round(time.time(), 3),
            "host": socket.gethostname(),
            "boot_id": rd("/proc/sys/kernel/random/boot_id"),
            "uptime_s": read_uptime(),
            "kernel": os.uname().release,
            "os": osrel,
            "cpu_model": model,
            "ncpu": self.ncpu,
            "is_root": os.geteuid() == 0,
            "cmdline": rd("/proc/cmdline"),
            "log_dir": os.path.abspath(log_dir),
            "log_dir_disk": disk,
            "hwmon": [name for _, name in self.hwmon.dirs],
            "hwmon_thresholds": self.hwmon.thresholds,
            "thermal_zones": self._thermal_inventory(),
            "power_supply": [name for _, name in self.psu.dirs],
            "rapl_zones": sorted(self.rapl.zones),
            "rapl_no_perm": self.rapl.no_perm,
            "throttle_cores": len(self.throttle.paths),
            "pstate": self._pstate(),
            "governor": self._governor(),
            "tools": {
                "nvidia-smi": shutil.which("nvidia-smi"),
                "sensors": shutil.which("sensors"),
                "upower": shutil.which("upower"),
                "cpupower": shutil.which("cpupower"),
            },
            "video_nodes": collect_video_nodes(),
            "python": sys.version.split()[0],
        }

    def _thermal_inventory(self):
        out = {}
        for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            t = rd(os.path.join(z, "type"))
            if t:
                out[os.path.basename(z)] = t
        return out

    @staticmethod
    def _thermal():
        out = {}
        for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            t = rd(os.path.join(z, "type")) or os.path.basename(z)
            v = rdn(os.path.join(z, "temp"))
            if isinstance(v, (int, float)):
                out[t] = round(v / 1000.0, 1)
        return out

    @staticmethod
    def _pstate():
        base = "/sys/devices/system/cpu/intel_pstate"
        out = {}
        for k in ("no_turbo", "turbo_pct", "max_perf_pct", "min_perf_pct", "status",
                  "num_pstates", "hwp_dynamic_boost"):
            v = rdn(os.path.join(base, k))
            if v is not None:
                out[k] = v
        return out

    @staticmethod
    def _governor():
        v = rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        return v

    # ---------------- 快档 ----------------

    def sample_fast(self):
        mono = time.monotonic()
        self.n += 1
        total, _ = read_cpu_stat()
        rec = {
            "type": "s",
            "n": self.n,
            "t": round(time.time(), 3),
            "mono": round(mono, 3),
            "up": read_uptime(),
            "cpu_pct": util_from(self.prev_cpu[0], total),
            "hw": self.hwmon.sample(),
            "rapl": self.rapl.sample(mono),
            "psu": self.psu.sample(),
            "thz": self._thermal(),
        }
        self.prev_cpu = (total, None)
        freq_sum, freq_max = self.freq.summary()
        if freq_sum:
            rec["freq"] = freq_sum
            if freq_max:
                cap = [v for v in freq_max if v]
                if cap:
                    rec["freq"]["max_cap"] = max(cap)
        return rec

    # ---------------- 慢档 ----------------

    def sample_slow(self):
        mono = time.monotonic()
        total, per = read_cpu_stat()
        rec = {"type": "slow", "n": self.n, "t": round(time.time(), 3), "mono": round(mono, 3)}
        if self.prev_slow_cpu:
            prev_total, prev_per = self.prev_slow_cpu
            if total:
                rec["cpu_pct"] = util_from(prev_total, total)
            pu = {}
            for k, v in per.items():
                if k in prev_per:
                    u = util_from(prev_per[k], v)
                    if u is not None:
                        pu[k] = u
            if pu:
                rec["per_cpu_pct"] = pu
        self.prev_slow_cpu = (total, per) if total else None

        rec["load"] = [float(x) for x in (rd("/proc/loadavg") or "0 0 0").split()[:3]]
        rec["mem"] = collect_mem()
        rec["psi"] = collect_pressure()
        rec["freq_detail"] = self.freq.detail()
        rec["throttle"] = self.throttle.sample()
        rec["pstate"] = self._pstate()
        rec["governor"] = self._governor()
        top, npids = self.proc.sample(self.top_n)
        rec["procs"] = top
        rec["npids"] = npids
        rec["gpu"] = collect_gpu()
        rec["disk"] = self.disk.sample(mono)
        rec["video_nodes"] = collect_video_nodes()
        return rec

    # ---------------- 超慢档 ----------------

    def sample_very_slow(self):
        return {
            "type": "vslow",
            "n": self.n,
            "t": round(time.time(), 3),
            "vision_procs": collect_vision_procs(),
            "video_users": collect_video_users(),
        }

    # ---------------- 事件检测 ----------------

    def check_events(self, fast=None, slow=None, vslow=None):
        """返回本轮需要额外落盘的事件；三个入参分别是快/慢/超慢档记录。"""
        events = []
        fast = fast or {}
        slow = slow or {}
        vslow = vslow or {}

        # 1) 供电：适配器在线状态 / 电池状态 / 容量跳变
        psu = fast.get("psu") or {}
        for k in list(psu):
            if not (k.endswith(":online") or k.endswith(":status") or k.endswith(":capacity")):
                continue
            old = self.prev_psu.get(k)
            new = psu[k]
            if old is not None and old != new:
                if k.endswith(":capacity") and isinstance(old, (int, float)) \
                        and isinstance(new, (int, float)) and abs(new - old) < 2:
                    continue
                events.append({"event": "psu_change", "key": k, "from": old, "to": new})
            self.prev_psu[k] = new

        # 2) 高温分级（85/90/95/100/105 度，越级即记录）
        tvals = [v for k, v in (fast.get("hw") or {}).items() if "temp" in k.lower()]
        tvals += [v for v in (fast.get("thz") or {}).values()]
        tvals = [v for v in tvals if isinstance(v, (int, float))]
        if tvals:
            peak = max(tvals)
            bucket = 0
            for th in (85, 90, 95, 100, 105):
                if peak >= th:
                    bucket = th
            if self.prev_temp_bucket is not None and bucket != self.prev_temp_bucket:
                events.append({"event": "temp_level", "peak_C": peak,
                               "from": self.prev_temp_bucket, "to": bucket})
            self.prev_temp_bucket = bucket

        # 3) 降频 / 关睿频（pstate 只在慢档采）
        pst = slow.get("pstate") or {}
        for key, attr in (("max_perf_pct", "prev_maxperf"), ("no_turbo", "prev_no_turbo")):
            if key not in pst:
                continue
            old = getattr(self, attr)
            new = pst[key]
            if old is not None and old != new:
                events.append({"event": "pstate_change", "key": key, "from": old, "to": new})
            setattr(self, attr, new)

        # 4) 温度/功耗墙节流计数增加
        thr = slow.get("throttle")
        if isinstance(thr, dict):
            if self.prev_throttle:
                d = {k: thr.get(k, 0) - self.prev_throttle.get(k, 0) for k in thr}
                if any(v > 0 for v in d.values()):
                    events.append({"event": "throttle", "delta": d, "total": thr})
            self.prev_throttle = dict(thr)

        # 5) 视觉进程存活变化（崩溃/被杀/重启）
        procs = vslow.get("vision_procs")
        if procs is not None:
            cur = set((p["name"], p["pid"]) for p in procs)
            for name, pid in sorted(self.prev_vision - cur):
                events.append({"event": "vision_exit", "name": name, "pid": pid})
            for name, pid in sorted(cur - self.prev_vision):
                events.append({"event": "vision_start", "name": name, "pid": pid})
            self.prev_vision = cur
        return events


# --------------------------------------------------------------------------
# 摘要打印
# --------------------------------------------------------------------------

def peak_temp(rec):
    vals = [v for k, v in (rec.get("hw") or {}).items() if "temp" in k.lower() or "°C" in k]
    vals += list((rec.get("thz") or {}).values())
    vals = [v for v in vals if isinstance(v, (int, float))]
    return max(vals) if vals else None


def pkg_temp(rec):
    hw = rec.get("hw") or {}
    for k, v in hw.items():
        if "Package" in k or "package" in k:
            if isinstance(v, (int, float)):
                return v
    for k, v in (rec.get("thz") or {}).items():
        if "pkg" in k.lower():
            return v
    return None


def pkg_power(rec):
    rapl = rec.get("rapl") or {}
    for k, v in rapl.items():
        if k.lower().startswith(("package", "psys")):
            return v
    return None


def summary_line(rec, slow):
    ts = time.strftime("%H:%M:%S", time.localtime(rec.get("t", time.time())))
    parts = ["[%s]" % ts]
    p = pkg_temp(rec)
    if p is not None:
        parts.append("pkg=%.0fC" % p)
    pk = peak_temp(rec)
    if pk is not None:
        parts.append("peak=%.0fC" % pk)
    w = pkg_power(rec)
    if w is not None:
        parts.append("pkgpwr=%.1fW" % w)
    psu = rec.get("psu") or {}
    for k, v in psu.items():
        if k.endswith(":online"):
            parts.append("AC=%s" % v)
        elif k.endswith(":capacity"):
            parts.append("bat=%s%%" % v)
        elif k.endswith(":voltage_now") and "BAT" in k:
            parts.append("V=%.2f" % v)
    f = rec.get("freq") or {}
    if f.get("max"):
        parts.append("freq=%d/%dMHz" % (f.get("avg", 0), f.get("max", 0)))
    if slow:
        if "cpu_pct" in slow:
            parts.append("cpu=%.0f%%" % slow["cpu_pct"])
        d = slow.get("disk") or {}
        for name, io in d.items():
            parts.append("%s_w=%.1fMB/s" % (name, io.get("wr_MBps", 0)))
        top = slow.get("procs") or []
        if top and top[0].get("cpu"):
            parts.append("top=%s(%.0f%%)" % (top[0]["name"], top[0]["cpu"]))
    return " ".join(parts)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def default_log_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "logs"))


def main():
    ap = argparse.ArgumentParser(
        description="断电原因排查记录器（温度/功耗/供电/负载 全量采样）")
    ap.add_argument("-i", "--interval", type=float, default=0.2,
                    help="快档采样间隔秒，默认 0.2")
    ap.add_argument("--slow", type=float, default=1.0, help="慢档间隔秒，默认 1.0")
    ap.add_argument("--vslow", type=float, default=5.0, help="超慢档间隔秒，默认 5.0")
    ap.add_argument("--log-dir", default=default_log_dir(), help="日志目录，默认 ../logs")
    ap.add_argument("--max-log-mb", type=float, default=256.0,
                    help="单个日志文件上限 MB，超过自动切分，默认 256")
    ap.add_argument("--top-n", type=int, default=8, help="记录 CPU 占用前 N 个进程，默认 8")
    ap.add_argument("--duration", type=float, default=0, help="运行时长秒，0 表示一直跑")
    ap.add_argument("--once", action="store_true", help="只采一次并打印到屏幕，不写文件")
    ap.add_argument("--quiet", action="store_true", help="不打印屏幕摘要")
    args = ap.parse_args()

    interval = max(0.02, args.interval)
    sampler = Sampler(top_n=args.top_n)
    boot_id = rd("/proc/sys/kernel/random/boot_id") or "unknown"

    if args.once:
        fast = sampler.sample_fast()
        slow = sampler.sample_slow()
        vslow = sampler.sample_very_slow()
        print(json.dumps({"meta": sampler.meta(args.log_dir), "fast": fast,
                          "slow": slow, "vslow": vslow},
                         ensure_ascii=False, indent=2))
        return 0

    writer = Writer(args.log_dir, int(args.max_log_mb * 1024 * 1024))

    # 上一次是不是异常中断（断电/崩溃）
    prev = previous_run(os.path.dirname(writer.path), boot_id)
    print("[shutdown_log] 日志: %s" % writer.path)
    print("[shutdown_log] 采样: 快 %.2fs / 慢 %.1fs / 超慢 %.1fs，每条 fsync"
          % (interval, args.slow, args.vslow))
    if sampler.rapl.no_perm:
        print("[shutdown_log] !!! RAPL 功耗需要 root（energy_uj 权限 0400），当前读不到: %s"
              % ",".join(sampler.rapl.no_perm))
        print("[shutdown_log]     想看功耗请用: sudo python3 %s" % os.path.abspath(__file__))
    if not sampler.psu.dirs:
        print("[shutdown_log] 注意: 未检测到电池/适配器节点，供电电压电流无法从 sysfs 采集")
    if prev and prev["abnormal"]:
        last = prev["last"]
        print("[shutdown_log] !!! 上一次记录没有正常收尾，可能发生过断电/崩溃")
        print("[shutdown_log]     文件: %s" % prev["file"])
        print("[shutdown_log]     末尾: %s" % json.dumps(last, ensure_ascii=False)[:500])

    writer.write(sampler.meta(args.log_dir))
    writer.write({"type": "session_start", "ts": round(time.time(), 3),
                  "boot_id": boot_id, "pid": os.getpid(),
                  "interval": interval, "argv": sys.argv})

    stop = {"flag": False}
    start_mono = time.monotonic()
    next_slow = start_mono
    next_vslow = start_mono
    last_mono = start_mono

    try:
        while not stop["flag"]:
            loop_mono = time.monotonic()

            # 采样抖动/卡顿检测：说明系统在断电前出现过卡死
            gap = loop_mono - last_mono
            if gap > max(1.0, interval * 5):
                writer.write({"type": "event", "event": "loop_gap", "n": sampler.n,
                              "t": round(time.time(), 3), "gap_s": round(gap, 3)})
            last_mono = loop_mono

            fast = sampler.sample_fast()
            slow = None
            if loop_mono >= next_slow:
                slow = sampler.sample_slow()
                next_slow = loop_mono + args.slow
            vslow = None
            if loop_mono >= next_vslow:
                vslow = sampler.sample_very_slow()
                next_vslow = loop_mono + args.vslow

            for ev in sampler.check_events(fast, slow, vslow):
                ev.update({"type": "event", "t": fast["t"], "n": fast["n"]})
                writer.write(ev)

            writer.write(fast)
            if slow is not None:
                writer.write(slow)
            if vslow is not None:
                writer.write(vslow)

            if not args.quiet and (slow is not None or sampler.n == 1):
                print(summary_line(fast, slow), flush=True)

            if args.duration > 0 and (time.monotonic() - start_mono) >= args.duration:
                break

            elapsed = time.monotonic() - loop_mono
            sleep = interval - elapsed
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        print("\n[shutdown_log] 收到 Ctrl+C，收尾中 ...")
    finally:
        writer.write({"type": "session_end", "ts": round(time.time(), 3),
                      "boot_id": boot_id, "samples": sampler.n,
                      "reason": "interrupted"})
        writer.close()
        print("[shutdown_log] 已退出，日志: %s" % writer.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
