const GuildenSternVersion* = "10.0.0-alpha"

#  Guildenstern
#
#  Modular multithreading HTTP/1.1 + WebSocket upstream server framework
#
#  (c) Copyright 2020-2026 Olli Niinivaara
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
#  The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#  
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#

import posix, times
import std/[os, atomics, math, monotimes, typedthreads, locks, logging, strutils, syncio, parsecfg, tables, cpuinfo, nativesockets]
import stagelane, stagelane/net
import stagelane/exec  # SharedChan (S3: shutdown broadcast)
import memorypool

export logging.Level

proc listenTcpReuse*(port: int, host = "0.0.0.0", backlog = 128,
                     reusePort = false): TcpListener =
  ## like stagelane/net.listenTcp but with optional SO_REUSEPORT (2.1:
  ## several worker threads bind the same port, kernel spreads connections)
  let fd = posix.socket(posix.AF_INET, posix.SOCK_STREAM, posix.IPPROTO_TCP)
  if fd == osInvalidSocket: raiseOSError(osLastError())
  fd.setSockOptInt(SOL_SOCKET, SO_REUSEADDR, 1)
  when not defined(windows):
    if reusePort:
      const SO_REUSEPORT = 15
      fd.setSockOptInt(SOL_SOCKET, SO_REUSEPORT, 1)
  var sa: Sockaddr_in
  sa.sin_family = TSa_Family(posix.AF_INET)
  sa.sin_port = posix.htons(port.uint16)
  sa.sin_addr.s_addr = posix.inet_addr(host.cstring)
  if bindSocket(fd, cast[ptr SockAddr](addr sa), sizeof(sa).SockLen) < 0:
    raiseOSError(osLastError())
  if posix.listen(fd, cint(backlog)) < 0: raiseOSError(osLastError())
  TcpListener(fd: fd)

const
  shutdownPollMs* = 20            ## waitForShutdown poll interval while reaping workers
  StallFlagInUse* = 0x01'u8       ## slot belongs to a live connection
  StallFlagActive* = 0x02'u8      ## a transfer is in progress (first byte seen / send started)
  StallFlagKillPending* = 0x04'u8 ## ticker already shut this fd down; skip on rescan

type
  HttpObj* {.inheritable.} = object
    server*: BaseServer
    fd*: SocketHandle
    responsecode*: int
    slot*: int
    headerEnd*: int
    contentlen*: int
    methodStart*: int
    methodLen*: int
    pathStart*: int
    pathLen*: int
    bodyReceived*: int ## body bytes consumed so far via readBodySpan; internal, reset per request
    responseStarted*: bool   ## header sent; internal, reset per request
    responseFinalized*: bool ## finish chunk sent; internal, reset per request
    closeRequested*: bool    ## handler called close(http): close after the
                             ## current response; internal, reset per request
    resHeaderLen*: int ## bytes of rendered response-header prefix
                       ## (setResponseHeaders); 0 = render status line in finishReply
    stallSlot*: int ## index into the owning worker's stallreg; -1 = not registered
    worker*: Worker ## owning worker (2.1) — set at session start; nil = legacy single worker

  Http* = ptr HttpObj

  #RequestReaderCallback* = proc(http: Http): int {.nimcall.}
  #RequestReceiver* = iterator(http: Http): Span
  RequestReceiver* =  proc(http: Http) {.nimcall.}

  ## guildenstern-style pluggable logging: set logCallback to redirect (file,
  ## syslog, structured logger); nil gets the default colored stdout sink.
  LogCallback* = proc(loglevel: Level, source: string, message: string) {.gcsafe, nimcall, raises: [].}

  StallEntry* = object
    fd*: int32
    lastActivity*: int64 ## ms; last recv/send (for WS: last frame/pong)
    requestStart*: int64 ## ms; first byte of the in-flight request; 0 when passive
    flags*: uint8

  StallRegistry* = object
    ## Flat fixed array + tombstones + free-list (stack). No compaction: a slot's
    ## index is stable for the life of its connection, so HttpObj.stallSlot needs
    ## no back-pointer maintenance. Scan cost is O(maxslots) per tick — trivial
    ## at tick rates (2s) even with 64k WS sockets.
    slots*: ptr UncheckedArray[StallEntry]
    maxslots*: int
    freeStack*: ptr UncheckedArray[int32] ## indices of free slots
    freeCount*: int
    activeCount*: int                   ## number of active (in-flight) fds (single-writer)

  ServerConfig* {.inheritable.} = object
    ## Shareable tuning knobs, passed BY VALUE to every start*/init* proc.
    ## Inheritable so derived servers can hang their own knobs off it:
    ##   FileServerConfig* = object of ServerConfig
    ##     maxFileSize* = 10_000_000
    ## A derived config value passed to a base-typed param slices to the
    ## base part (verified), so initStreamServer(srv, port, cfg) accepts any
    ## ServerConfig descendant unchanged.
    ## Each server COPIES the config into its own BaseServerObj at start —
    ## from then on every server owns a mutable per-server copy (no shared
    ## live state, no cross-thread races), so the same config object can be
    ## reused for many servers and configs can be swapped by passing a
    ## different object. Values <= 0 mean "use the default" (see
    ## normalizeConfig, applied in initStreamServer).
    ## Sizing rationale (production model: HTTP behind a Caddy proxy, ~50 MB
    ## reserved per server): one slot must hold a non-malicious request header
    ## block (16 KiB is generous — browsers/curl stay well under 8 KiB; oversize
    ## headers are rejected by readHeader), and pool memory is reserved up
    ## front: 3200 slots x 16 KiB = exactly 50 MiB per server.
    memoryPoolSize* = 3200      ## number of fixed slots in the memory pool
    memorySlotSizeKb* = 16      ## KiB per slot (request header must fit in one);
                                ## bytes = memorySlotSizeKb * 1024 at the use sites
    port* = 0                   ## 0 = use the port argument of the start proc;
                                ## > 0 = override it (config file wins)
    reaperTickMs* = 4000        ## stall-reaper tick per server (default = the
                                ## compile-time tickintervalms): the loop that
                                ## enforces stallTimeoutMs/requestTimeoutSec/
                                ## idleTimeoutMin and the ws scans
    loglevel* = lvlInfo         ## minimum level passed to the log callback
    maxSockets* = 10000         ## per-server stall registry capacity (fixed array)
    memoryWaitTimeoutMs* = 5000 ## max wait for a free memory slot before 429+close
    max429PerHour* = 100        ## escalation: more 429 rejections per hour than this -> one lvlError per window
    stallTimeoutMs* = 5000      ## active fd: max time without any byte before kill
    requestTimeoutSec* = 30     ## active fd: max total time for one request, in SECONDS (catches dribblers)
    idleTimeoutMin*: float = 60 ## passive fd: max idle before kill, in MINUTES (opportunistic, on ticks).
                                ## Generous default: behind a reverse proxy the proxy owns client-facing
                                ## timeouts; this sweep is only the backstop for dead upstream legs
                                ## (an idle conn holds no pool slot, only fd + registry entry)
    reusePort* = false          ## SO_REUSEPORT on the listener (Linux): lets several
                                ## workers/processes share one port; kernel spreads conns
    threadCount* = 0            ## list-2 multithreaded worker count; 0 = default
                                ## logical cores / 2 (min 1), resolved at runtime in
                                ## normalizeConfig (field defaults are compile-time,
                                ## so countProcessors() cannot be called here)
    sndBufBytes* = 0            ## cap SO_SNDBUF on accepted sockets (pacing: keep backlog
                                ## in the app queue, not the kernel); 0 = kernel default
    memoryWaitReplyCode* = 429  ## status sent when the memory-slot wait times out
                                ## (streamserver: 429; wsserver overrides to 503)

  BaseServerObj* {.inheritable.} = object
    name*: string
    port*: int
    config*: ServerConfig       ## the server's OWN COPY of the ServerConfig,
                                ## made in initStreamServer; mutable per server
                                ## from the owning thread
    logCallback*: LogCallback
    reject429count*: int        ## 429s in the current 1h window (runtime state, server thread only)
    rejectWindowStart*: int64   ## ms timestamp of the current 1h window
    errBurstCount*: int          ## handler exceptions in the current 10 s burst window (heuristic, racy ok)
    errBurstWindowStart*: int64  ## ms timestamp of the current burst window
    listener*: TcpListener
    thread*: Thread[Worker]   ## legacy alias = workers[0].thread (2.1)
    memorypool*: ptr MemoryPool
    requestReceiver*: RequestReceiver
    slotSem*: Semaphore         ## S1: shared gate for free memory slots
                                ## (permits == free slots; replaces freeWaitq)
    shutdownCh*: SharedChan[int]  ## S3: requestShutdown pushes one token per
                                ## worker; watchers recv() and cancel their scope
    handler*: FlowFn[proc (http: Http)]  ## S5: request handler as a flowFn VALUE
                                ## (stagelane v0.3) — no direct-symbol splicing needed
    sessionProc*: FlowFn[proc (w: Worker, s: TcpStream)]
                                ## per-server session dispatch: acceptFlow spawns this
                                ## (streamserver sets sessionFlow; wsserver wsSessionFlow)
    tickExtra*: proc (w: Worker) {.nimcall, gcsafe.}
                                ## extra per-tick work in stallReaperLoop; nil = none
    extraLoop*: FlowFn[proc (w: Worker)]
                                ## extra scope child spawned by workerThread; nil = none
    scope*: Scope
    doShutdown: proc()
    stallreg*: ptr StallRegistry ## per-server(=per-thread) registry of open sockets
    workers*: seq[Worker]        ## 2.1: worker threads, each with own listener/scope/registry;
                                 ## workers[0] aliases the legacy single fields above

  BaseServer* = ptr BaseServerObj

  WorkerCtx* = object
    ## 2.1: per-worker state. Each worker thread owns its listener (SO_REUSEPORT,
    ## same port), its stagelane scope (its own io_uring loop) and its stall
    ## registry. The memory pool AND its slot semaphore stay SHARED (the pool's
    ## Treiber stack is lock-free/thread-safe; the semaphore's WaitQueue wakes
    ## cross-thread under -d:flowThreads). A connection never leaves its worker.
    srv*: BaseServer
    id*: int
    listener*: TcpListener
    scope*: Scope
    stallreg*: ptr StallRegistry
    thread*: Thread[Worker]
  Worker* = ptr WorkerCtx

proc parseLevel(s: string): Level =
  case toLowerAscii(s.strip())
  of "all", "trace": lvlAll
  of "debug": lvlDebug
  of "info": lvlInfo
  of "notice": lvlNotice
  of "warn", "warning": lvlWarn
  of "error": lvlError
  of "fatal": lvlFatal
  of "none", "off": lvlNone
  else: raise newException(ValueError, "unknown loglevel '" & s & "'")

proc loadServerConfig*(path: string): ServerConfig =
  ## Read a ServerConfig from an INI-style file (std/parsecfg, no new deps):
  ##   # comment
  ##   stallTimeoutMs = 10000
  ##   loglevel = debug
  ## Keys are the ServerConfig field names, case-insensitive; values <= 0 keep
  ## the "use default" leniency via normalizeConfig at server start. Unknown
  ## keys and unparseable values raise ValueError — typos must fail loudly.
  ##   let cfg = loadServerConfig("/etc/myserver.cfg")
  ##   let srv = startStreamServer(8080, handler, config = cfg)
  result = ServerConfig()
  var c: Config
  try:
    c = loadConfig(path)
  except IOError as e:
    raise newException(ValueError, "cannot open config file '" & path & "': " & e.msg)
  except CatchableError as e:
    raise newException(ValueError, "config parse error in " & path & ": " & e.msg)
  # top-level keys live under the "" section; [section] headers are ignored
  if c.hasKey(""):
    for key, value in c[""].pairs:
      try:
        case toLowerAscii(key)
        of "port": result.port = parseInt(value)
        of "reapertickms": result.reaperTickMs = parseInt(value)
        of "memorypoolsize": result.memoryPoolSize = parseInt(value)
        of "memoryslotsizekb": result.memorySlotSizeKb = parseInt(value)
        of "loglevel": result.loglevel = parseLevel(value)
        of "maxsockets": result.maxSockets = parseInt(value)
        of "memorywaittimeoutms": result.memoryWaitTimeoutMs = parseInt(value)
        of "max429perhour": result.max429PerHour = parseInt(value)
        of "stalltimeoutms": result.stallTimeoutMs = parseInt(value)
        of "requesttimeoutsec": result.requestTimeoutSec = parseInt(value)
        of "idletimeoutmin": result.idleTimeoutMin = parseFloat(value)
        of "reuseport": result.reusePort = parseBool(value)
        of "threadcount": result.threadCount = parseInt(value)
        else:
          raise newException(ValueError, "unknown config key '" & key & "' in " & path)
      except ValueError as ve:
        raise newException(ValueError, "bad value for '" & key & "' in " & path & ": " & ve.msg)

proc saveServerConfig*(path: string, cfg: ServerConfig) =
  ## Write a ServerConfig as an INI-style file that loadServerConfig reads back
  ## (round-trips: save -> load yields the same values). Keys are the field
  ## names, lowercase, top-level (no [section]). loglevel is written without
  ## the "lvl" prefix so parseLevel accepts it.
  ##   saveServerConfig("/tmp/my.cfg", cfg)
  var f: File
  if not open(f, path, fmWrite):
    raise newException(ValueError, "cannot open config file '" & path & "' for writing")
  try:
    f.writeLine("# stern ServerConfig — load with loadServerConfig(\"" & path & "\")")
    f.writeLine("port = " & $cfg.port)
    f.writeLine("reaperTickMs = " & $cfg.reaperTickMs)
    f.writeLine("memoryPoolSize = " & $cfg.memoryPoolSize)
    f.writeLine("memorySlotSizeKb = " & $cfg.memorySlotSizeKb)
    f.writeLine("loglevel = " & ($cfg.loglevel)[3 ..^ 1].toLowerAscii)
    f.writeLine("maxSockets = " & $cfg.maxSockets)
    f.writeLine("memoryWaitTimeoutMs = " & $cfg.memoryWaitTimeoutMs)
    f.writeLine("max429PerHour = " & $cfg.max429PerHour)
    f.writeLine("stallTimeoutMs = " & $cfg.stallTimeoutMs)
    f.writeLine("requestTimeoutSec = " & $cfg.requestTimeoutSec)
    f.writeLine("idleTimeoutMin = " & $cfg.idleTimeoutMin)
    f.writeLine("reusePort = " & $cfg.reusePort)
    f.writeLine("threadCount = " & $cfg.threadCount)
  finally:
    close(f)

# ---------------------------------------------------------------------------
# Logging (guildenstern-style, improved): pluggable LogCallback on the server
# object; nil gets the default colored stdout sink. The log templates filter
# by level BEFORE the message expression is evaluated (lazy), and the default
# source prefix carries server name + thread id so concurrent servers/threads
# stay attributable. Improvements over guildenstern: timestamp on every line,
# a lock making sink lines atomic across threads, flush after every line (piped
# stdout is block-buffered — this survives crashes), and LogColors has 9
# entries (one per Level; guildenstern's 8-entry table was off-by-one at
# lvlNone).

const LogColors* = ["\e[90m", "\e[36m", "\e[32m", "\e[34m", "\e[33m", "\e[31m", "\e[35m", "\e[35m", "\e[37m"]

const lvlTRACE* = lvlAll   ## like guildenstern: trace = lvlAll (most verbose)


proc initConfig*(cfg: var ServerConfig) =
  ## Values <= 0 mean "use the default" — same leniency the old per-field
  ## fixups in initStreamServer had. Called on the caller's copy; the server
  ## never sees the caller's object, only the normalized values.
  if cfg.memoryPoolSize <= 0: cfg.memoryPoolSize = 3200
  if cfg.memorySlotSizeKb <= 0: cfg.memorySlotSizeKb = 16
  when defined(release):
    # a request header must fit in one slot: 8 KB header + 8 KB extra = 16 KB
    # minimum. Debug/test builds may use smaller slots (slot_wrap_test).
    doAssert cfg.memorySlotSizeKb >= 16,
      "memorySlotSizeKb must be >= 16 (8 KB header + 8 KB extra), got " & $cfg.memorySlotSizeKb
  if cfg.maxSockets <= 0: cfg.maxSockets = 10000
  if cfg.memoryWaitTimeoutMs <= 0: cfg.memoryWaitTimeoutMs = 5000
  if cfg.max429PerHour <= 0: cfg.max429PerHour = 100
  if cfg.stallTimeoutMs <= 0: cfg.stallTimeoutMs = 5000
  if cfg.requestTimeoutSec <= 0: cfg.requestTimeoutSec = 30
  if cfg.idleTimeoutMin <= 0: cfg.idleTimeoutMin = 60
  if cfg.threadCount <= 0: cfg.threadCount = max(1, countProcessors() div 2)
  if cfg.reaperTickMs <= 0: cfg.reaperTickMs = 4000
  # 2.1a: more than one worker means several listeners on the same port —
  # that only works with SO_REUSEPORT, so force it on (explicit false would
  # make worker 2+ fail to bind with EADDRINUSE).
  if cfg.threadCount > 1: cfg.reusePort = true
  # combined-value sanity: irrational combos must fail to start in BOTH debug
  # and release (raise, not assert)
  if cfg.port < 0 or cfg.port > 65535:
    raise newException(ValueError, "port must be 0 (use start-proc arg) or 1..65535, got " & $cfg.port)
  if cfg.reaperTickMs > cfg.stallTimeoutMs or cfg.reaperTickMs > cfg.requestTimeoutSec * 1000:
    raise newException(ValueError, "reaperTickMs (" & $cfg.reaperTickMs & ") must be <= stallTimeoutMs (" &
      $cfg.stallTimeoutMs & ") and requestTimeoutSec (" & $cfg.requestTimeoutSec & "s = " &
      $(cfg.requestTimeoutSec * 1000) & "ms) — else the reaper granularity silently exceeds the deadlines it enforces")
  if cfg.memoryWaitTimeoutMs > cfg.stallTimeoutMs:
    raise newException(ValueError, "memoryWaitTimeoutMs (" & $cfg.memoryWaitTimeoutMs &
      ") must be <= stallTimeoutMs (" & $cfg.stallTimeoutMs & ") — else a slot-waiting conn is reaped mid-wait")


proc snippet*(data: string, max = 48): string =
  ## printable, single-line, truncated preview for log lines
  result = newStringOfCap(min(data.len, max) + 3)
  for c in data:
    if result.len >= max: result.add "..."; return
    result.add if c in {' '..'~'}: c else: '.'

proc spanSnippet*(p: ptr UncheckedArray[char], n: int, max = 48): string =
  ## snippet() for a raw span buffer
  result = newStringOfCap(min(n, max) + 3)
  for i in 0 ..< n:
    if result.len >= max: result.add "..."; return
    let c = p[i]
    result.add if c in {' '..'~'}: c else: '.'

var logSinkLock*: Lock ## makes default-sink lines atomic across server threads
initLock(logSinkLock)

proc defaultLogSink*(level: Level, source: string, message: string) {.gcsafe, nimcall.} =
  var msg = message
  if unlikely(not isNil(getCurrentException())):
    msg.add ": " & getCurrentExceptionMsg()
  elif msg.len > 200:
    msg = msg[0 .. 49] & " ... (" & $(msg.len - 100) & " chars omitted) ... " & msg[msg.len - 50 ..< msg.len]
  msg = msg.replace("\n", "\\n ")
  let line = LogColors[level.int] & $level & "\e[0m " &
             now().format("HH:mm:ss'.'fff") & " " & source & " " & msg
  try:
    withLock(logSinkLock):        # one line, one writer — no interleaved lines
      stdout.writeLine(line)
      flushFile(stdout)           # survive a crash even when piped
  except IOError, OSError: discard   # logging must never take the server down

proc initLog*(server: BaseServer, loglevel: Level = lvlInfo) =
  ## Called by initStreamServer. Install your own logCallback after this (but
  ## before start) to redirect logging; set loglevel to filter.
  server.config.loglevel = loglevel
  if isNil(server.logCallback):
    server.logCallback = defaultLogSink

template log*(server: BaseServer, level: Level, message: string) =
  ## Level-filtered logging; `message` is only evaluated when the level passes
  ## the filter. Source is auto-prefixed with server name + thread id.
  if int(level) >= int(server.config.loglevel):
    if not isNil(server.logCallback):
      server.logCallback(level, server.name, message)

template log*(server: BaseServer, level: Level, source: string, message: string) =
  ## Same, with an explicit source.
  if int(level) >= int(server.config.loglevel):
    if not isNil(server.logCallback):
      server.logCallback(level, source, message)

template logFd*(server: BaseServer, level: Level, fd: int, message: string) =
  ## log() with the standard source prefix plus the connection fd, so
  ## interleaved flows on different sockets stay correlatable.
  if int(level) >= int(server.config.loglevel):
    if not isNil(server.logCallback):
      server.logCallback(level, server.name & " fd=" & $fd, message)

# ---------------------------------------------------------------------------
# Stall registry: per-thread fixed array of open sockets with deadlines.
# Single-writer (the server's own thread); the per-server reaper flow on that
# thread's loop scans it every tickintervalms. Kills are
# posix.shutdown(fd) — thread-safe; only the owning thread ever close()s the fd.
# ---------------------------------------------------------------------------

proc nowMs*(): int64 {.inline.} = getMonoTime().ticks div 1_000_000

## Reaper period per server loop (process-wide; every server thread reads this
## same const). Compile-time only — override at build time, NOT at runtime:
##   nim c -d:tickintervalms=500 ...
## Default 4000 ms: <= smallest default deadline (stall/memoryWait = 5000 ms) / 2
## would be 2500, but 4000 is the proven value in benchmarks/tests; keep kills
## comfortably inside the deadlines they enforce.
const tickintervalms* {.intdefine.} = 4000

proc newStallRegistry*(maxslots: int): ptr StallRegistry =
  result = createShared(StallRegistry)
  result.slots = cast[ptr UncheckedArray[StallEntry]](
    allocShared0(sizeof(StallEntry) * maxslots))
  result.freeStack = cast[ptr UncheckedArray[int32]](
    allocShared0(sizeof(int32) * maxslots))
  result.maxslots = maxslots
  result.freeCount = maxslots
  for i in 0 ..< maxslots: result.freeStack[i] = int32(maxslots - 1 - i)
  result.activeCount = 0

proc stallRegister*(server: BaseServer, http: Http, fd: int): bool =
  ## Called at session start (owning thread). false = registry full -> refuse.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or reg.freeCount <= 0: return false
  dec reg.freeCount
  let i = int(reg.freeStack[reg.freeCount])
  reg.slots[i] = StallEntry(fd: int32(fd), lastActivity: nowMs(),
                            requestStart: 0, flags: StallFlagInUse)
  http.stallSlot = i
  result = true

proc stallUnregister*(server: BaseServer, http: Http) =
  ## Called at session end (owning thread). Tombstone + return slot to free-list;
  ## no data is moved, so other entries' slot indices stay valid.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  let i = http.stallSlot
  if (reg.slots[i].flags and StallFlagInUse) == 0: return
  if (reg.slots[i].flags and StallFlagActive) != 0: dec reg.activeCount
  reg.slots[i].flags = 0
  reg.freeStack[reg.freeCount] = int32(i)
  inc reg.freeCount
  http.stallSlot = -1

proc stallTouch*(server: BaseServer, http: Http) {.inline.} =
  ## Per recv/send: refresh lastActivity. O(1) via the stored slot index.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg != nil and http.stallSlot >= 0 and http.stallSlot < reg.maxslots and
     (reg.slots[http.stallSlot].flags and StallFlagInUse) != 0:
    reg.slots[http.stallSlot].lastActivity = nowMs()

proc stallMarkActive*(server: BaseServer, http: Http) =
  ## First byte received / send started: flag active (plain counter — the
  ## registry is single-writer, the owning thread's reaper reads it).
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  var e = addr reg.slots[http.stallSlot]
  if (e.flags and StallFlagInUse) == 0 or (e.flags and StallFlagActive) != 0: return
  let now = nowMs()
  e.flags = e.flags or StallFlagActive
  e.lastActivity = now
  if e.requestStart == 0: e.requestStart = now
  inc reg.activeCount

proc stallMarkPassive*(server: BaseServer, http: Http) =
  ## Last byte received / everything sent: clear the active flag.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  var e = addr reg.slots[http.stallSlot]
  if (e.flags and StallFlagActive) == 0: return
  e.flags = e.flags and not StallFlagActive
  e.lastActivity = nowMs()
  dec reg.activeCount

proc stallScan*(w: Worker) =
  ## Runs in the owning worker's thread from its reaper flow (every
  ## tickintervalms). Kills stalled active fds (stall/request deadlines) and,
  ## opportunistically, long-idle passive fds. Kill = shutdown(); the owning
  ## session wakes and closes.
  let server = w.srv
  let reg = w.stallreg
  if reg == nil: return
  let now = nowMs()
  for i in 0 ..< reg.maxslots:
    var e = addr reg.slots[i]
    let fl = e.flags
    if (fl and StallFlagInUse) == 0 or (fl and StallFlagKillPending) != 0: continue
    let active = (fl and StallFlagActive) != 0
    let idleMs = round(server.config.idleTimeoutMin * 60_000).int
    let requestMs = server.config.requestTimeoutSec * 1000
    let stall = if active: server.config.stallTimeoutMs else: idleMs
    if now - e.lastActivity > stall or
       (active and requestMs > 0 and now - e.requestStart > requestMs):
      let cause =
        if active and requestMs > 0 and now - e.requestStart > requestMs:
          "request timeout (" & $requestMs & "ms)"
        elif active: "stall timeout — no bytes for " & $server.config.stallTimeoutMs & "ms"
        else: "idle timeout (" & $idleMs & "ms)"
      server.log(lvlNotice, "closing fd=" & $e.fd & ": " & cause)
      e.flags = fl or StallFlagKillPending
      discard posix.shutdown(SocketHandle(e.fd), SHUT_RDWR)

proc `$`*(s: Span): string =
  ## copy a span view into an owned string — do this before the next read
  ## overwrites the underlying buffer (e.g. before the next readBodySpan call)
  if s.len <= 0 or s.p == nil: return ""
  result = newString(s.len)
  copyMem(addr result[0], s.p, s.len)

proc `==`*(s: Span, t: string): bool =
  ## copy-free compare (stagehttp httpmessage equivalent)
  s.len == t.len and (s.len == 0 or equalMem(s.p, unsafeAddr t[0], s.len))

proc startsWith*(s: Span, prefix: string): bool =
  ## copy-free prefix compare on any span (path, header value, ...)
  s.len >= prefix.len and (prefix.len == 0 or equalMem(s.p, unsafeAddr prefix[0], prefix.len))

proc contains*(s: Span, sub: string): bool =
  ## copy-free substring search
  if sub.len == 0: return true
  if s.len < sub.len: return false
  var i = 0
  while i + sub.len <= s.len:
    if equalMem(addr s.p[i], unsafeAddr sub[0], sub.len): return true
    inc i
  false

iterator splitSpan*(s: Span, delim: char): Span =
  ## Zero-copy split of a span on `delim`, yielding views with surrounding
  ## whitespace trimmed — for list-style header values (e.g. "a, b, c"):
  ##   for part in splitSpan(getHeaderData(http, "Accept"), ','): ...
  ## Views share the underlying buffer: same lifetime rule as getHeaderData.
  var i = 0
  while i < s.len:
    var j = i
    while j < s.len and s.p[j] != delim: inc j
    var a = i
    var b = j
    while a < b and (s.p[a] == ' ' or s.p[a] == '\t'): inc a
    while b > a and (s.p[b - 1] == ' ' or s.p[b - 1] == '\t'): dec b
    if b > a:
      yield Span(p: cast[ptr UncheckedArray[char]](cast[uint](s.p) + a.uint), len: b - a)
    i = j + 1

proc hexVal(c: char): int {.inline.} =
  case c
  of '0'..'9': ord(c) - 48
  of 'a'..'f': ord(c) - 87
  of 'A'..'F': ord(c) - 55
  else: -1

proc urlDecode*(s: Span): string =
  ## percent-decode (and '+' -> ' '), stagehttp's urlDecode equivalent
  result = newStringOfCap(s.len)
  var i = 0
  while i < s.len:
    let c = s.p[i]
    if c == '+': result.add ' '; inc i
    elif c == '%' and i + 2 < s.len:
      let h1 = hexVal(s.p[i + 1])
      let h2 = hexVal(s.p[i + 2])
      if h1 >= 0 and h2 >= 0:
        result.add char(h1 * 16 + h2)
        i += 3
      else:
        result.add c; inc i
    else:
      result.add c; inc i

## Grace period for in-flight requests at shutdown (process-wide). Compile-time
## only like tickintervalms: nim c -d:shutdownwaittime=5000 ...
const shutdownwaittime* {.intdefine.} = 3000

var
  servers*: seq[BaseServer]
  shuttingdown*: Atomic[bool]
  workersAlive*: Atomic[int]   ## running worker threads (inc at spawn, dec at exit)

proc isShuttingDown*(): bool {.inline.} = shuttingdown.load(moRelaxed)

proc shutdownNote(msg: string, level = lvlNotice) {.gcsafe.} =
  {.gcsafe.}:
    if servers.len > 0:
      for s in servers: s.log(level, msg)
    else: echo msg

proc waitForShutdown*() =
  ## END-USER API (2.1): block until every worker of every server has exited,
  ## bounded by shutdownwaittime (the same hard backstop shutdown() uses) —
  ## no thread handles needed. Pairs with requestShutdown(): worker loops only
  ## exit once isShuttingDown() is set, so calling this on a running server
  ## without requestShutdown() waits the full grace period first. Typical main:
  ##   let srv = startStreamServer(8080, handler)
  ##   waitForShutdown()          # returns after requestShutdown() (e.g. /stop
  ##                              # or SIGINT -> shutdown())
  ## Logs "goodbye" when all workers are done, "stuck thread(s)" on timeout —
  ## the single wait/epilogue shared by both shutdown routes.
  ## TESTS/internal code may instead join individual threads at fine granularity
  ## (joinThread(srv.thread) = worker 0, joinThread(srv.workers[i].thread)).
  while not isShuttingDown(): sleep(shutdownPollMs)   # wait for the shutdown request itself
  let deadline = nowMs() + shutdownwaittime
  while workersAlive.load(moRelaxed) > 0 and nowMs() < deadline:
    sleep(shutdownPollMs)                   # bounded reap, same bound as shutdown()
  if workersAlive.load(moRelaxed) == 0:
    for s in servers:
      for w in s.workers:
        # worker 0's thread lives in the legacy s.thread handle (startServerFlows
        # creates it there); w.thread is only set for workers 1..n — joining a
        # default-constructed Thread returns immediately, which with threadCount=1
        # made the process exit before worker 0 ever bound its listener.
        if w.id == 0: joinThread(s.thread)
        else: joinThread(w.thread)
    shutdownNote("goodbye", lvlInfo)
  else:
    shutdownNote($workersAlive.load(moRelaxed) & " stuck thread(s) after " &
      $shutdownwaittime & "ms grace.", lvlError)

proc c_exit(status: cint) {.importc: "_exit", header: "<unistd.h>", noreturn.}

proc requestShutdown*() =
  ## Non-blocking shutdown request: set the flag and shut every server's
  ## listener down. The accept loop stops taking new connections and the
  ## shutdown-watcher flow cancels the server scope, so parked sessions get
  ## CancelledError and unwind through their finally (slot release,
  ## closeLinger). Safe to call from inside a request handler (unlike
  ## shutdown(), which sleeps and exits and would deadlock the calling session).
  shuttingdown.store(true, moRelaxed)
  for s in servers:
    s.log(lvlInfo, "shutting down listeners (port " & $s.port & ")")
    for w in s.workers:   # 2.1: every worker owns a listener on the same port
      if w.listener != nil and w.listener.fd.int > 0:
        discard posix.shutdown(w.listener.fd, SHUT_RDWR)  # wake parked accept()
      var tok = 1          # S3: wake the worker's shutdown watcher immediately
      discard s.shutdownCh.tryPush(tok)
    if s.listener != nil and s.listener.fd.int > 0:
      discard posix.shutdown(s.listener.fd, SHUT_RDWR)  # wake parked accept()
    if s.doShutdown != nil: s.doShutdown()

proc shutdown*() =
  ## Signal-path shutdown (SIGINT/SIGTERM): initiate + wait + exit — the waiting
  ## and logging live in waitForShutdown(), shared with the requestShutdown()
  ## route, so both paths behave identically. Worst-case shutdown time is
  ## shutdownwaittime, always.
  {.gcsafe.}:
    if shuttingdown.load(moRelaxed):
      shutdownNote("Executing hard shutdown!")
      c_exit(0)
    shutdownNote("Executing graceful shutdown...", lvlInfo)
    requestShutdown()
    waitForShutdown()
    c_exit(0)

{.hint[XDeclaredButNotUsed]:off.}
onSignal(SIGTERM): shutdown()
onSignal(SIGINT): shutdown()
{.hint[XDeclaredButNotUsed]:on.}


