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
import stagelane/exec  # SharedChan
import memorypool

export logging.Level

proc listenTcpSingle*(port: int, host = "0.0.0.0", backlog = 128): TcpListener =
  ## One blocking listener per server, owned by the acceptor thread. No
  ## SO_REUSEPORT: multi-worker servers share this single listening socket.
  let fd = posix.socket(posix.AF_INET, posix.SOCK_STREAM, posix.IPPROTO_TCP)
  if fd == osInvalidSocket: raiseOSError(osLastError())
  fd.setSockOptInt(SOL_SOCKET, SO_REUSEADDR, 1)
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
  StallFlagKillPending* = 0x04'u8 ## reaper already shut this fd down; skip on rescan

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
    worker*: Worker ## owning worker thread (nil only in test/constructed objects)

  Http* = ptr HttpObj

  #RequestReaderCallback* = proc(http: Http): int {.nimcall.}
  #RequestReceiver* = iterator(http: Http): Span
  RequestReceiver* =  proc(http: Http) {.nimcall.}

  ## Diagnostic log sink; nil uses the default colored stdout sink.
  LogCallback* = proc(loglevel: Level, source: string, message: string) {.gcsafe, nimcall, raises: [].}

  FailureKind* = enum
    fkPeerGone          ## peer reset/EOF/pipe closed: lvlDebug, not a handler failure
    fkClientProtocol    ## malformed/oversized client input: lvlDebug
    fkHandlerBug        ## reply()/replyFile() API misuse: already logged at raise site
    fkHandlerError      ## application handler exception: lvlError, feeds burst guard
    fkServerIo          ## non-peer internal I/O failure: lvlError
    fkCancelled         ## shutdown cancellation: lvlDebug
    fkResourceReject    ## planned 429/413/503 rejection: one policy log line
    fkErrorBurst        ## handler-error burst transition: one line per window

  StallEntry* = object
    fd*: int32
    lastIoMs*: int64 ## ms; last recv/send (or accept for a passive connection)
    requestStartMs*: int64 ## ms; first byte of the in-flight request; 0 = no request active
    transferActive*: bool ## currently receiving a request/body or sending a response
    flags*: uint8

  StallRegistry* = object
    ## Fixed slot array + free-list; slot indices stay stable for the lifetime
    ## of a connection (O(maxslots) scan per reaper tick).
    slots*: ptr UncheckedArray[StallEntry]
    maxslots*: int
    freeStack*: ptr UncheckedArray[int32] ## indices of free slots
    freeCount*: int

  ServerConfig* {.inheritable.} = object
    ## Tuning knobs, passed by value to start/init procs; inheritable for
    ## derived configs. Each server copies and normalizes its own config in
    ## initStreamServer. Numeric values <= 0 mean "use the default" (port 0
    ## means use the start-proc port). Pool memory is fixed upfront:
    ## memoryPoolSize * memorySlotSizeKb (default 3200 * 16 KiB ≈ 50 MiB).
    memoryPoolSize* = 3200      ## number of fixed slots in the memory pool
    memorySlotSizeKb* = 16      ## KiB per slot (request header must fit in one);
                                ## bytes = memorySlotSizeKb * 1024 at the use sites
    port* = 0                   ## 0 = use the port argument of the start proc;
                                ## > 0 = override it (config file wins)
    host*: string = "0.0.0.0"    ## IPv4 bind address for listeners (e.g. "127.0.0.1"); serializable
    name*: string = ""           ## server identity; serializable; empty = derive from start/port
    logCallback*: LogCallback = nil  ## runtime-only logging sink; nil = defaultLogSink; NOT serialized
    loadedConfigPaths*: seq[string]  ## runtime-only: applied config files in order; NOT serialized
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
    threadCount* = 0            ## list-2 multithreaded worker count; 0 = default
                                ## logical cores / 2 (min 1), resolved at runtime in
                                ## normalizeConfig (field defaults are compile-time,
                                ## so countProcessors() cannot be called here)
    sndBufKb* = -1              ## SO_SNDBUF cap in KiB; <0 = server default
                                ## (streamserver 0/kernel default, wsserver 64),
                                ## 0 = explicitly kernel default, >0 = cap
    memoryWaitReplyCode* = 429  ## status sent when the memory-slot wait times out
                                ## (streamserver: 429; wsserver overrides to 503)

  BaseServerObj* {.inheritable.} = object
    name*: string
    port*: int
    config*: ServerConfig       ## the server's OWN COPY of the ServerConfig,
                                ## made in initStreamServer; mutable per server
                                ## from the owning thread
    reject429count*: int        ## 429s in the current 1h window (runtime state, server thread only)
    rejectWindowStart*: int64   ## ms timestamp of the current 1h window
    errBurstCount*: int          ## handler exceptions in the current 10 s burst window (heuristic, racy ok)
    errBurstWindowStart*: int64  ## ms timestamp of the current burst window
    listener*: TcpListener
    thread*: Thread[Worker]   ## alias = workers[0].thread
    acceptorThread*: Thread[BaseServer]  ## single listener acceptor thread
    memorypool*: ptr MemoryPool
    requestReceiver*: RequestReceiver
    slotSem*: Semaphore         ## shared gate for free memory slots (permits == free slots)
    shutdownCh*: SharedChan[int]  ## requestShutdown pushes one token per worker;
                                ## watchers cancel their scope
    handler*: FlowFn[proc (http: Http)]  ## request handler as a FlowFn value
    sessionProc*: FlowFn[proc (w: Worker, s: TcpStream)]
                                ## per-server session dispatch (streamserver: sessionFlow;
                                ## wsserver: wsSessionFlow)
    tickExtra*: proc (w: Worker) {.nimcall, gcsafe.}
                                ## extra per-tick work in stallReaperLoop; nil = none
    extraLoop*: FlowFn[proc (w: Worker)]
                                ## extra scope child spawned by workerThread; nil = none
    scope*: Scope
    doShutdown: proc()
    stallreg*: ptr StallRegistry ## per-server(=per-thread) registry of open sockets
    workers*: seq[Worker]        ## worker threads (own listener/scope/registry);
                                 ## workers[0] aliases the server-level fields above

  BaseServer* = ptr BaseServerObj

  WorkerCtx* = object
    ## Per-worker state: dispatch queue, scope/io_uring loop and stall registry.
    ## Memory pool, slot semaphore and the single listener live on the server;
    ## a connection never leaves its worker.
    srv*: BaseServer
    id*: int
    dispatchCh*: SharedChan[int]  ## accepted fds handed to this worker
    scope*: Scope
    stallreg*: ptr StallRegistry
    thread*: Thread[Worker]
  Worker* = ptr WorkerCtx

proc resetForRequest*(http: Http) =
  ## Reset all per-request state before reading the next request on a
  ## keep-alive connection. Connection-lifetime fields (server, worker, fd,
  ## stallSlot) are intentionally left untouched.
  http.responsecode = 200
  http.slot = -1
  http.headerEnd = 0
  http.contentlen = 0
  http.methodStart = 0
  http.methodLen = 0
  http.pathStart = 0
  http.pathLen = 0
  http.bodyReceived = 0
  http.responseStarted = false
  http.responseFinalized = false
  http.closeRequested = false
  http.resHeaderLen = 0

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

proc applyServerConfig*(cfg: var ServerConfig, path: string) =
  ## Overlay one INI-style config file onto `cfg` (std/parsecfg, no new deps):
  ## top-level keys (no [section]) are ServerConfig field names, case-insensitive.
  ## Values in later files override earlier/default values; absent keys leave
  ## `cfg` untouched. On success `path` is appended to `cfg.loadedConfigPaths`
  ## in application order. Unknown keys, unparseable values and missing files
  ## raise ValueError naming the offending file — typos must fail loudly.
  ## Runtime-only fields (`logCallback`, `loadedConfigPaths`) are NOT file keys.
  var c: Config
  try:
    c = loadConfig(path)
  except IOError as e:
    raise newException(ValueError, "cannot open config file '" & path & "': " & e.msg)
  except CatchableError as e:
    raise newException(ValueError, "config parse error in " & path & ": " & e.msg)
  var next = cfg
  if c.hasKey(""):
    for key, value in c[""].pairs:
      try:
        case toLowerAscii(key)
        of "port": next.port = parseInt(value)
        of "host": next.host = value
        of "name": next.name = value
        of "reapertickms": next.reaperTickMs = parseInt(value)
        of "memorypoolsize": next.memoryPoolSize = parseInt(value)
        of "memoryslotsizekb": next.memorySlotSizeKb = parseInt(value)
        of "loglevel": next.loglevel = parseLevel(value)
        of "maxsockets": next.maxSockets = parseInt(value)
        of "memorywaittimeoutms": next.memoryWaitTimeoutMs = parseInt(value)
        of "max429perhour": next.max429PerHour = parseInt(value)
        of "stalltimeoutms": next.stallTimeoutMs = parseInt(value)
        of "requesttimeoutsec": next.requestTimeoutSec = parseInt(value)
        of "idletimeoutmin": next.idleTimeoutMin = parseFloat(value)
        of "threadcount": next.threadCount = parseInt(value)
        of "sndbufkb": next.sndBufKb = parseInt(value)
        of "memorywaitreplycode": next.memoryWaitReplyCode = parseInt(value)
        else:
          raise newException(ValueError, "unknown config key '" & key & "' in " & path)
      except ValueError as ve:
        if ve.msg.startsWith("unknown config key"):
          raise
        raise newException(ValueError, "bad value for '" & key & "' in " & path & ": " & ve.msg)
  next.loadedConfigPaths.add path
  cfg = next

proc loadServerConfig*(paths: openArray[string]): ServerConfig =
  ## Start from ServerConfig() defaults and apply each config file in order;
  ## later files override earlier values. All applied paths are recorded in
  ## `loadedConfigPaths` (and logged at lvlInfo when a server starts).
  result = ServerConfig()
  for path in paths:
    applyServerConfig(result, path)

proc loadServerConfig*(path: string): ServerConfig =
  ## Single-file convenience overload for `loadServerConfig([path])`.
  loadServerConfig([path])

proc configPathsFromCommandLine*(args: openArray[string]): seq[string] =
  ## Extract repeated `--config PATH` / `--config=PATH` arguments in order;
  ## unrelated args are ignored so an app can parse its own flags. Missing a
  ## value after `--config` or an empty `--config=` raises ValueError.
  var i = 0
  while i < args.len:
    let a = args[i]
    if a == "--config":
      if i + 1 >= args.len:
        raise newException(ValueError, "--config requires a path argument")
      result.add args[i + 1]
      i += 2
    elif a.startsWith("--config="):
      let p = a[9 .. ^1]
      if p.len == 0:
        raise newException(ValueError, "--config= requires a path argument")
      result.add p
      inc i
    else:
      inc i

proc configPathsFromCommandLine*(): seq[string] =
  configPathsFromCommandLine(commandLineParams())

proc loadServerConfigFromCommandLine*(args: openArray[string]): ServerConfig =
  loadServerConfig(configPathsFromCommandLine(args))

proc loadServerConfigFromCommandLine*(): ServerConfig =
  loadServerConfigFromCommandLine(commandLineParams())

proc saveServerConfig*(path: string, cfg: ServerConfig) =
  ## Write a ServerConfig as an INI-style file that loadServerConfig reads back
  ## (round-trips config values: save -> load yields the same fields). Keys are
  ## the field names, lowercase, top-level (no [section]). Runtime-only
  ## `logCallback` and `loadedConfigPaths` are intentionally not serialized.
  ##   saveServerConfig("/tmp/my.cfg", cfg)
  var f: File
  if not open(f, path, fmWrite):
    raise newException(ValueError, "cannot open config file '" & path & "' for writing")
  try:
    f.writeLine("# stern ServerConfig — load with loadServerConfig(\"" & path & "\")")
    f.writeLine("port = " & $cfg.port)
    f.writeLine("host = " & cfg.host)
    f.writeLine("name = " & cfg.name)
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
    f.writeLine("threadCount = " & $cfg.threadCount)
    f.writeLine("sndBufKb = " & $cfg.sndBufKb)
    f.writeLine("memoryWaitReplyCode = " & $cfg.memoryWaitReplyCode)
  finally:
    close(f)

# ---------------------------------------------------------------------------
# Logging: pluggable LogCallback; nil uses the default colored stdout sink.
# Levels are filtered before message evaluation; source is the server name,
# and logFd appends `fd=<n>`. The default sink is timestamped, locked across
# threads and flushed per line.

const LogColors* = ["\e[90m", "\e[36m", "\e[32m", "\e[34m", "\e[33m", "\e[31m", "\e[35m", "\e[35m", "\e[37m"]

const lvlTRACE* = lvlAll   ## most verbose level


proc applySndBufKb*(fd: SocketHandle, sndBufKb: int) =
  ## Apply the resolved sndBufKb cap (0 = leave kernel default).
  if sndBufKb > 0:
    var sndbuf = cint(sndBufKb * 1024)
    discard setsockopt(fd, SOL_SOCKET, SO_SNDBUF, addr sndbuf, SockLen(sizeof(sndbuf)))

proc initConfig*(cfg: var ServerConfig) =
  ## Normalize defaults (values <= 0, except sndBufKb where <0 means
  ## unset/resolve-to-default and 0 means explicitly kernel default) and
  ## validate combined constraints on the caller's copy.
  if cfg.host.len == 0: cfg.host = "0.0.0.0"
  if cfg.memoryPoolSize <= 0: cfg.memoryPoolSize = 3200
  if cfg.memorySlotSizeKb <= 0: cfg.memorySlotSizeKb = 16
  when defined(release):
    # a request header must fit in one slot: 8 KB header + 8 KB extra = 16 KB
    # minimum.
    doAssert cfg.memorySlotSizeKb >= 16,
      "memorySlotSizeKb must be >= 16, got " & $cfg.memorySlotSizeKb
  if cfg.maxSockets <= 0: cfg.maxSockets = 10000
  if cfg.memoryWaitTimeoutMs <= 0: cfg.memoryWaitTimeoutMs = 5000
  if cfg.max429PerHour <= 0: cfg.max429PerHour = 100
  if cfg.stallTimeoutMs <= 0: cfg.stallTimeoutMs = 5000
  if cfg.requestTimeoutSec <= 0: cfg.requestTimeoutSec = 30
  if cfg.idleTimeoutMin <= 0: cfg.idleTimeoutMin = 60
  if cfg.threadCount <= 0: cfg.threadCount = max(1, countProcessors() div 2)
  if cfg.reaperTickMs <= 0: cfg.reaperTickMs = 4000
  if cfg.sndBufKb < 0: cfg.sndBufKb = 0
  if cfg.sndBufKb > high(cint) div 1024:
    raise newException(ValueError, "sndBufKb (" & $cfg.sndBufKb &
      ") is too large: sndBufKb * 1024 must fit in a cint")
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

proc initLog*(server: BaseServer) =
  ## Called by initStreamServer before workers spawn. Resolves a nil configured
  ## logCallback to the default stdout sink. The callback lives in
  ## `server.config.logCallback` (runtime-only field); post-start overrides set
  ## `server.config.logCallback`.
  if isNil(server.config.logCallback):
    server.config.logCallback = defaultLogSink

template log*(server: BaseServer, level: Level, message: string) =
  ## Level-filtered logging; `message` is only evaluated when the level passes
  ## the filter. Source is the server name.
  if int(level) >= int(server.config.loglevel):
    let cb = server.config.logCallback
    if not isNil(cb):
      cb(level, server.name, message)

template log*(server: BaseServer, level: Level, source: string, message: string) =
  ## Same, with an explicit source.
  if int(level) >= int(server.config.loglevel):
    let cb = server.config.logCallback
    if not isNil(cb):
      cb(level, source, message)

template logFd*(server: BaseServer, level: Level, fd: int, message: string) =
  ## log() with the server-name source plus ` fd=<n>`, so interleaved
  ## connections on different sockets stay correlatable.
  if int(level) >= int(server.config.loglevel):
    let cb = server.config.logCallback
    if not isNil(cb):
      cb(level, server.name & " fd=" & $fd, message)

proc failureLevel*(kind: FailureKind): Level =
  case kind
  of fkPeerGone, fkClientProtocol, fkCancelled: lvlDebug
  of fkHandlerBug, fkErrorBurst, fkResourceReject: lvlWarn
  of fkHandlerError, fkServerIo: lvlError

proc countsForHandlerBurst*(kind: FailureKind): bool =
  kind == fkHandlerError

template logFailure*(server: BaseServer, kind: FailureKind, fd: int, message: string) =
  ## One-place severity policy for classified failures.
  server.logFd(failureLevel(kind), fd, message)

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

proc stallRegister*(server: BaseServer, http: Http, fd: int): bool =
  ## Called at session start (owning thread). false = registry full -> refuse.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or reg.freeCount <= 0: return false
  dec reg.freeCount
  let i = int(reg.freeStack[reg.freeCount])
  reg.slots[i] = StallEntry(fd: int32(fd), lastIoMs: nowMs(), requestStartMs: 0,
                            transferActive: false, flags: StallFlagInUse)
  http.stallSlot = i
  result = true

proc stallUnregister*(server: BaseServer, http: Http) =
  ## Called at session end (owning thread). Tombstone + return slot to free-list;
  ## no data is moved, so other entries' slot indices stay valid.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  let i = http.stallSlot
  if (reg.slots[i].flags and StallFlagInUse) == 0: return
  reg.slots[i].flags = 0
  reg.freeStack[reg.freeCount] = int32(i)
  inc reg.freeCount
  http.stallSlot = -1

proc stallTouch*(server: BaseServer, http: Http) {.inline.} =
  ## Per recv/send: refresh lastIoMs. O(1) via the stored slot index.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg != nil and http.stallSlot >= 0 and http.stallSlot < reg.maxslots and
     (reg.slots[http.stallSlot].flags and StallFlagInUse) != 0:
    reg.slots[http.stallSlot].lastIoMs = nowMs()

proc stallMarkActive*(server: BaseServer, http: Http) =
  ## First byte received / send started: mark a transfer in flight and start the
  ## request clock if this is the first transfer of a new request.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  var e = addr reg.slots[http.stallSlot]
  if (e.flags and StallFlagInUse) == 0: return
  let now = nowMs()
  e.lastIoMs = now
  if e.requestStartMs == 0: e.requestStartMs = now
  e.transferActive = true

proc stallMarkPassive*(server: BaseServer, http: Http) =
  ## A transfer finished (body fully received / current send batch done), but
  ## the HTTP request itself may still be running (handler, more reply chunks).
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  var e = addr reg.slots[http.stallSlot]
  if not e.transferActive: return
  e.transferActive = false
  e.lastIoMs = nowMs()

proc stallEndRequest*(server: BaseServer, http: Http) =
  ## Response finalized / request complete: clear both transfer state and the
  ## request clock so the next keep-alive request starts fresh.
  let reg = if http.worker != nil: http.worker.stallreg else: server.stallreg
  if reg == nil or http.stallSlot < 0 or http.stallSlot >= reg.maxslots: return
  var e = addr reg.slots[http.stallSlot]
  if (e.flags and StallFlagInUse) == 0: return
  e.transferActive = false
  e.requestStartMs = 0
  e.lastIoMs = nowMs()

proc stallScan*(w: Worker) =
  ## Runs in the owning worker's thread from its reaper flow (every
  ## reaperTickMs). Kills stalled transfers (stall/request deadlines) and
  ## long-idle connections. Kill = shutdown(); the owning session wakes and
  ## closes.
  let server = w.srv
  let reg = w.stallreg
  if reg == nil: return
  let now = nowMs()
  let idleMs = round(server.config.idleTimeoutMin * 60_000).int
  let requestMs = server.config.requestTimeoutSec * 1000
  let stallMs = server.config.stallTimeoutMs
  for i in 0 ..< reg.maxslots:
    var e = addr reg.slots[i]
    let fl = e.flags
    if (fl and StallFlagInUse) == 0 or (fl and StallFlagKillPending) != 0: continue
    var cause = ""
    if e.transferActive:
      if requestMs > 0 and e.requestStartMs != 0 and
         now - e.requestStartMs > requestMs:
        cause = "request timeout (" & $requestMs & "ms)"
      elif now - e.lastIoMs > stallMs:
        cause = "stall timeout — no bytes for " & $stallMs & "ms"
    elif now - e.lastIoMs > idleMs:
      cause = "idle timeout (" & $idleMs & "ms)"
    if cause.len > 0:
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
  ## copy-free compare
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
  ## percent-decode (and '+' -> ' ')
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
  ## Block until every worker of every server has exited, bounded by
  ## shutdownwaittime. Pairs with requestShutdown(); logs "goodbye" or
  ## "stuck thread(s)" on timeout.
  while not isShuttingDown(): sleep(shutdownPollMs)   # wait for the shutdown request itself
  let deadline = nowMs() + shutdownwaittime
  while workersAlive.load(moRelaxed) > 0 and nowMs() < deadline:
    sleep(shutdownPollMs)                   # bounded reap, same bound as shutdown()
  if workersAlive.load(moRelaxed) == 0:
    for s in servers:
      for w in s.workers:
        # worker 0's thread handle is s.thread; w.thread is set only for 1..n.
        if w.id == 0: joinThread(s.thread)
        else: joinThread(w.thread)
      joinThread(s.acceptorThread)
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
  ## closeLinger). Safe to call from inside a request handler (unlike the
  ## internal signal-path shutdown, which waits and hard-exits the process).
  shuttingdown.store(true, moRelaxed)
  for s in servers:
    s.log(lvlInfo, "shutting down listeners (port " & $s.port & ")")
    if s.listener != nil and s.listener.fd.int > 0:
      discard posix.shutdown(s.listener.fd, SHUT_RDWR)  # wake parked acceptor accept()
    for w in s.workers:
      var tok = 1          # wake the worker's shutdown watcher
      discard s.shutdownCh.tryPush(tok)
      if w.dispatchCh != nil: close(w.dispatchCh)  # wake parked dispatchLoop
    if s.doShutdown != nil: s.doShutdown()

proc shutdown() =
  ## Internal signal-path shutdown (SIGINT/SIGTERM), not exported: initiate +
  ## wait + exit — the waiting and logging live in waitForShutdown(), shared
  ## with the requestShutdown() route, so both paths behave identically.
  ## Worst-case shutdown time is shutdownwaittime, always.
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


