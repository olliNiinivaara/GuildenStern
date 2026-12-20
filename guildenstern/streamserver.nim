import std/[os, posix, nativesockets, atomics, typedthreads]
from std/strutils import contains
import viscera/stagelane, viscera/stagelane/[net, uring, exec]
import viscera/stern, viscera/memorypool, viscera/socketer
export stagelane, stern, socketer
import viscera/formdata ; export formdata
import viscera/fileserve ; export fileserve
export Span

const shutdownChCap* = 64           ## tokens buffered per server shutdown channel

const listenBacklog* = 4096        ## listen(2) backlog for worker sockets
const rejectWindowMs* = 3_600_000  ## rolling 1 h window for the 429-escalation counter
const errBurstWindowMs* = 10_000   ## 10 s window for the handler-error burst guard
const errBurstMax* = 50            ## handler exceptions per window before 429+close

proc drainUnread(s: TcpStream, maxDrain: int) =
  ## Bounded, non-parking drain of unread request bytes (error paths only) —
  ## same trick as closeLinger: MSG_DONTWAIT recv up to maxDrain, then stop.
  var scratch: array[drainScratchSize, char]
  var drained = 0
  while drained < maxDrain:
    let r = posix.recv(s.fd, addr scratch[0], scratch.len.cint, MSG_DONTWAIT)
    if r <= 0: break
    drained += r

proc stallReaperLoop(w: Worker) {.flow.} =
  ## Per-worker stall sweep on the worker's own loop: every reaperTickMs kill
  ## fds past their deadlines (stallScan -> shutdown(fd)). Scope child so
  ## shutdown cancels it.
  while not isShuttingDown():
    delay(w.srv.config.reaperTickMs)   # per-server tick (config knob)
    stallScan(w)
    if w.srv.tickExtra != nil: w.srv.tickExtra(w)

proc shutdownWatcherLoop(w: Worker) {.flow.} =
  ## Shutdown watcher: requestShutdown pushes one token per worker; recv wakes
  ## immediately, then cancel the worker scope so parked sessions unwind through
  ## their finally blocks.
  let server = w.srv
  server.log(lvlTRACE, "shutdownWatcherLoop: entered (worker " & $w.id & ")")
  try:
    discard server.shutdownCh.recv()
  except SharedChanClosed:
    discard   # channel closed during teardown: fall through and cancel anyway
  if not isShuttingDown(): return   # spurious wake backstop
  server.log(lvlTRACE, "shutdownWatcherLoop: shutdown seen — cancelling scope (worker " & $w.id & ")")
  w.scope.cancel()
  server.log(lvlTRACE, "shutdownWatcherLoop: done (worker " & $w.id & ")")

proc acquireSlotWait*(w: Worker, http: Http) {.flow.} =
  ## Gate on the shared slot semaphore (permits == free pool slots). Bounded by
  ## memoryWaitTimeoutMs via startTimeout on the same queue; on timeout reply
  ## memoryWaitReplyCode (+close) and return; on shutdown return silently.
  let srv = w.srv
  let sem = srv.slotSem
  var deadline = 0'i64
  var noticed = false
  while true:
    if isShuttingDown(): return
    if sem.permits > 0:
      dec sem.permits
      return
    if deadline == 0:   # lazy: only read the clock when actually waiting
      deadline = nowMs() + srv.config.memoryWaitTimeoutMs
    if not noticed:
      srv.logFd(lvlNotice, int(http.fd), "memory pool exhausted — waiting up to " &
                $srv.config.memoryWaitTimeoutMs & "ms for a free slot")
      noticed = true
    let remaining = deadline - nowMs()
    if remaining <= 0:
      let code = srv.config.memoryWaitReplyCode
      srv.logFd(lvlWarn, int(http.fd), "memory wait timed out after " & $srv.config.memoryWaitTimeoutMs &
                "ms — replying " & $code & " and closing")
      socketer.replyRaw(http, code, "too many requests: out of memory slots\n")
      # escalation: > max429perhour rejections within a rolling 1h window -> one lvlError
      let now = nowMs()
      if now - srv.rejectWindowStart >= rejectWindowMs:
        srv.rejectWindowStart = now
        srv.reject429count = 0
      inc srv.reject429count
      if srv.reject429count == srv.config.max429PerHour + 1:
        srv.log(lvlError, $code & " rate exceeded: " & $srv.reject429count & " memory rejections in the last hour (limit " &
                $srv.config.max429PerHour & ") — server is over capacity")
      return
    let epoch = epochOf(sem.q)
    if sem.permits > 0: continue
    let flag = startTimeout(remaining, sem.q)   # timer fires notifyAll(sem.q)
    try:
      srv.logFd(lvlTRACE, int(http.fd), "parking on slotSem (up to " & $remaining & "ms)")
      parkSince(sem.q, epoch)
    finally:
      cancel(flag.timer)
    srv.logFd(lvlTRACE, int(http.fd), "woke from slotSem wait")

proc sessionFlow*(w: Worker, s: TcpStream) {.flow.} =
  ## One client connection, owned by worker `w` for its whole life.
  let srv = w.srv
  srv.logFd(lvlDebug, int(s.fd), "session start (worker " & $w.id & ")")
  var http: HttpObj
  http.server = srv
  http.worker = w
  http.fd = s.fd
  http.stallSlot = -1
  if not stallRegister(srv, addr http, int(s.fd)):
    srv.logFd(lvlWarn, int(s.fd), "stall registry full — refusing connection")
    s.close()   # registry full (maxsockets) — refuse the connection
    return
  try:
    while true:
      try:
        if isShuttingDown(): break
        srv.logFd(lvlTRACE, int(s.fd), "acquiring slot")
        resetForRequest(addr http)
        acquireSlotWait(w, addr http)
        http.slot = acquireSlot(srv.memorypool)
        if http.slot == -1:
          srv.slotSem.release()   # sem/pool drift guard: hand the permit back
          if not srv.memorypool.hasMemory():
            break   # acquireSlotWait timed out and sent 429 — close
          continue
        srv.logFd(lvlTRACE, int(s.fd), "acquired slot " & $http.slot)
        if isShuttingDown(): break
        if not socketer.readHeader(addr http):
          srv.logFd(lvlDebug, int(s.fd), "peer closed before a full header — closing")
          break
        if isShuttingDown(): break
        srv.logFd(lvlTRACE, int(s.fd), "calling request handler")
        srv.handler.call(addr http)
        if http.closeRequested:
          srv.logFd(lvlDebug, int(s.fd), "closing: close() requested by handler")
          break
        if http.bodyReceived < http.contentlen:
          # body not fully consumed — close the connection. An error code means
          # the reply deliberately skipped it (Connection: close already sent):
          # expected, debug only. Otherwise the handler broke out of its read
          # loop early and keep-alive would misparse leftover bytes: notice.
          if http.responsecode >= 400:
            srv.logFd(lvlDebug, int(s.fd), "closing: body skipped by error reply (Connection: close), " &
                      $http.bodyReceived & "/" & $http.contentlen & " bytes unread")
          else:
            srv.logFd(lvlInfo, int(s.fd), "closing: incomplete body " & $http.bodyReceived & "/" &
                      $http.contentlen & " bytes — leftover bytes would misparse on keep-alive")
          break
        if not http.responseFinalized:
          socketer.finishReply(addr http)   # auto finish chunk (or bare empty response)
        srv.logFd(lvlDebug, int(s.fd), "request handled: body " & $http.bodyReceived & "/" & $http.contentlen &
                " bytes, responseFinalized=" & $http.responseFinalized)
        releaseSlot(srv.memorypool, http.slot)
        srv.slotSem.release()     # a freed slot may unblock a parked session now
        srv.logFd(lvlTRACE, int(s.fd), "released slot " & $http.slot)
        http.slot = -1
      except HandlerBug:
        # reply()/replyFile() before the body was fully read — already logged
        # at lvlWarn at the raise site; drain and close WITHOUT logging again
        if not isBodyComplete(addr http):
          drainUnread(s, maxDrainBytes)
        break
      except Exception as e:
        # bounded, non-parking drain of any unread body: a half-read request
        # must not stall the worker on a huge body or poison keep-alive
        if not isBodyComplete(addr http):
          drainUnread(s, maxDrainBytes)
        # burst guard: too many handler exceptions in a short window ->
        # 429 + close, so a retry-looping client can't exhaust the server
        let now = nowMs()
        if now - srv.errBurstWindowStart >= errBurstWindowMs:
          srv.errBurstWindowStart = now
          srv.errBurstCount = 0
        inc srv.errBurstCount
        if srv.errBurstCount > errBurstMax:
          srv.logFd(lvlWarn, int(s.fd), "handler error burst — 429 + close: " & e.msg)
          socketer.replyRaw(addr http, 429, "too many errors\n")
          break
        if e is CancelledError or e.msg.contains("cancelled"): srv.logFd(lvlDebug, int(s.fd), "exception: " & e.msg)
        else: srv.logFd(lvlError, int(s.fd), "exception: " & e.msg)
        break
      finally:
        if http.slot >= 0:
          releaseSlot(srv.memorypool, http.slot)
          srv.slotSem.release()
          http.slot = -1
  finally:
    srv.logFd(lvlDebug, int(s.fd), "session end")
    stallUnregister(srv, addr http)
    socketer.closeLinger(s)   # avoid RST eating an in-flight response


proc acceptFlow*(w: Worker) {.flow.} =
  ## Accept loop on this worker's pre-bound listener (spawnWorkers bound all
  ## listeners synchronously before starting threads).
  let server = w.srv
  server.log(lvlDebug, "worker " & $w.id & " listening on port " & $server.port & " fd=" & $int(w.listener.fd))
  while true:
    if isShuttingDown():
      server.log(lvlTRACE, "accept loop: shutdown seen — exiting (worker " & $w.id & ")")
      break
    var client: TcpStream
    try:
      # multishot ring accept: park until the listener's accept CQE delivers an fd
      let cfd = ringAccept(int(w.listener.fd))
      if cfd < 0: raiseOSError(OSErrorCode(-cfd))
      client = TcpStream(fd: cfd.SocketHandle)
      setBlocking(cfd.SocketHandle, true)  # ring ops need BLOCKING sockets
      server.log(lvlDebug, "accepted fd=" & $cfd & " on listener fd=" & $int(w.listener.fd) & " (worker " & $w.id & ")")
    except Exception as e:
      if isShuttingDown():
        server.log(lvlTRACE, "accept loop: woke by shutdown — exiting (worker " & $w.id & ")")
        break
      server.log(lvlWarn, "accept error on port " & $server.port & ": " & e.msg)
      continue
    if isShuttingDown():
      server.log(lvlTRACE, "accept loop: shutdown after accept — closing client fd=" & $int(client.fd) & " and exiting")
      client.close()
      break
    var one = 1.cint
    discard setsockopt(client.fd, cint(posix.IPPROTO_TCP), posix.TCP_NODELAY,
                       addr one, SockLen(sizeof(one)))
    # pacing: cap the kernel send buffer so backlog stays in the app queue,
    # not in the socket (0 = kernel default; resolved by initConfig)
    applySndBufKb(client.fd, server.config.sndBufKb)
    # scope.go (not bare go): the session becomes a child of w.scope, so
    # shutdownWatcherLoop's scope.cancel() on shutdown reaches parked sessions.
    # sessionProc is the per-server dispatch (stream: sessionFlow; ws: wsSessionFlow)
    discard w.scope.go server.sessionProc.call(w, client)


proc workerThread*(w: Worker) {.thread, nimcall.} =
  ## Worker thread: own uring ring + scope; accept loop is a scope child so
  ## shutdown's scope.cancel() reaches a parked accept.
  let server = w.srv
  server.log(lvlTRACE, "worker thread " & $w.id & ": entered")
  try:
    {.gcsafe.}:
      discard ringEnable()  # this thread's scheduler ring (stagelane/uring)
      discard w.scope.go shutdownWatcherLoop(w)
      discard w.scope.go stallReaperLoop(w)
      if not isNil(server.extraLoop): discard w.scope.go server.extraLoop.call(w)
      # accept loop is a SCOPE CHILD: scope.cancel() reaches a parked accept
      # (shutdown() on the listen fd does not reliably complete multishot accept).
      discard w.scope.go acceptFlow(w)
      # pump the scheduler until all children (accept, reaper, sessions) have
      # run their finally blocks (slot release, closeLinger, session end)
      run joinQuiet(w.scope)
      server.log(lvlTRACE, "worker thread " & $w.id & ": scope drained")
  except CancelledError: server.log(lvlInfo, "worker thread " & $w.id & " stopped (scope cancelled)")
  except Exception as e: server.log(lvlError, "worker thread " & $w.id & " error: " & e.msg)
  server.log(lvlTRACE, "worker thread " & $w.id & ": exiting")
  workersAlive.atomicDec   # lets shutdown() report clean exit vs stuck threads

proc initStreamServer*(result: BaseServer, port: int,
                       config: ServerConfig = ServerConfig()) =
  ## Base-class initialization. Derived servers call this from their init proc
  ## with a cast. `config` is copied and stored as the server's own normalized
  ## copy; the caller's object is never shared live.
  signal(SIGPIPE, SIG_IGN)
  var cfg = config
  initConfig(cfg)
  result.config = cfg           # createShared zeroes memory: assign explicitly
  result.port = if cfg.port > 0: cfg.port else: port   # config port overrides the start proc's arg
  if cfg.name.len > 0: result.name = cfg.name
  initLog(result)
  for p in result.config.loadedConfigPaths:
    result.log(lvlInfo, "config: " & p)
  result.memorypool = newMemoryPool(cfg.memoryPoolSize, cfg.memorySlotSizeKb * 1024)
  assert result.memorypool.hasMemory()
  result.slotSem = newSemaphore(result.config.memoryPoolSize)
  result.shutdownCh = newSharedChan[int](shutdownChCap)
  result.scope = newScope()
  servers.add(result)

  result.stallreg = newStallRegistry(result.config.maxSockets)
  # --

proc spawnWorkers*(server: BaseServer, defaultNamePrefix = "server-") =
  ## Bind threadCount listeners synchronously on the caller thread (fail-loud:
  ## busy port raises before any worker starts), then spawn one worker per
  ## listener. SO_REUSEPORT is internal, only for >1 worker on one server.
  ## port == 0: worker 0 binds port 0, its getsockname port becomes server.port,
  ## and remaining workers bind that same port. Fixed port with >1 worker runs a
  ## plain non-SO_REUSEPORT probe first so an existing listener raises instead of
  ## a second server silently joining the reuseport group (simultaneous-start
  ## race still possible). Worker 0 aliases the server-level fields.
  let n = server.config.threadCount
  let useReusePort = n > 1
  if useReusePort and server.port != 0:
    var probe: TcpListener
    try:
      probe = listenTcpReuse(server.port, host = server.config.host,
                             backlog = listenBacklog, reusePort = false)
    except CatchableError as e:
      var idx = -1
      for i, s in servers:
        if s == server: idx = i; break
      if idx >= 0: servers.delete(idx)
      raise newException(OSError,
        "port " & $server.port & " on host " & server.config.host &
        " is occupied or cannot be bound (sharing a port between servers via " &
        "SO_REUSEPORT is not supported): " & e.msg)
    probe.close()
  var newWorkers: seq[Worker] = @[]
  try:
    for i in 0 ..< n:
      var w = createShared(WorkerCtx)
      w.srv = server
      w.id = i
      w.listener = listenTcpReuse(server.port, host = server.config.host,
                                  backlog = listenBacklog, reusePort = useReusePort)
      if w.id == 0:
        server.port = localPort(w.listener)
        if server.name.len == 0:
          server.name = defaultNamePrefix & $server.port
      newWorkers.add w
  except CatchableError:
    for w in newWorkers:
      if w.listener != nil: w.listener.close()
    var idx = -1
    for i, s in servers:
      if s == server: idx = i; break
    if idx >= 0: servers.delete(idx)
    raise
  for w in newWorkers:
    if w.id == 0:
      w.scope = server.scope            # reuse server-level objects for worker 0
      w.stallreg = server.stallreg
      server.listener = w.listener
    else:
      w.scope = newScope()
      w.stallreg = newStallRegistry(server.config.maxSockets)
    server.workers.add w
  for w in newWorkers:
    workersAlive.atomicInc
    if w.id == 0: createThread(server.thread, workerThread, w)   # server.thread IS workers[0].thread
    else: createThread(w.thread, workerThread, w)

proc startServerFlows*(server: BaseServer, handler: FlowFn[proc (http: Http)]) =
  ## Store the FlowFn handler/session dispatch and spawn workers. Must be called
  ## after initStreamServer (the worker body touches scope/pool/fds).
  server.handler = handler
  server.sessionProc = flowFn(sessionFlow)
  spawnWorkers(server)

proc startStreamServer*(port: int, requestHandler: FlowFn[proc (http: Http)],
                        config: ServerConfig = ServerConfig()): BaseServer {.discardable.} =
  ## Public one-call start for the plain stream server — hides allocation,
  ## initStreamServer and the flow/thread generation (startServerFlows):
  ##   let server = startStreamServer(8080, flowFn(handleRequest))
  ##   var cfg = loadServerConfig(["/etc/stern/base.cfg", "/etc/stern/api.cfg"])
  ##   let server = startStreamServer(8081, flowFn(otherHandler), cfg)
  ##   waitForShutdown()   # end-user wait: all workers of all servers done
  ## Bound handler data (user-declared type, any name):
  ##   proc handle(data: MyData, http: Http) {.flow.} = ...
  ##   let srv = startStreamServer(8082, flowFn(handle, MyData(...)), cfg)
  ## `flowFn(handle, data)` boxes the leading arguments once at startup; the
  ## box is shared by all worker threads and lives as long as the server, so
  ## mutable data needs a ref object with user locking/atomics.
  ## `config` carries per-instance identity/tuning (name, port, threadCount,
  ## logCallback, ...) and is copied into the server at start; the same config
  ## object can be reused for many servers. If cfg.name is empty the server
  ## name defaults to "server-" & the actual bound port. If cfg.port > 0 it
  ## overrides `port`. A port of 0 asks the OS for an ephemeral port; read the
  ## actual port from `srv.port` after start.

  var server = createShared(BaseServerObj)
  let effectivePort = if config.port > 0: config.port else: port
  if config.name.len > 0:
    server.name = config.name
  elif effectivePort > 0:
    server.name = "server-" & $effectivePort
  # effectivePort == 0: name is set after bind in spawnWorkers from actual port
  initStreamServer(server, port, config)
  startServerFlows(server, requestHandler)
  server.log(lvlInfo, "on port " & $server.port & ", memory pool " &
             $server.config.memoryPoolSize & " * " & $server.config.memorySlotSizeKb & " KiB")
  server

{.push discardable.}
template startStreamServer*(port: int, requestHandler: untyped,
                            config: ServerConfig = ServerConfig()): BaseServer =
  ## Template overload: pass the handler by its bare name; flowFn is applied
  ## here. The proc overload accepts an explicit flowFn(handler, data) value.
  startStreamServer(port, flowFn(requestHandler), config)
{.pop.}

when isMainModule:
  import viscera/folderserver
  let port = if paramCount() >= 1: strutils.parseInt(paramStr(1)) else: 8080
  var cfg = ServerConfig()
  cfg.name = "folderserver"
  cfg.host = "127.0.0.1"   # internal file browser: loopback only
  let srv = startStreamServer(port, handleFolderRequest, cfg)
  echo "folderserver for ", getCurrentDir(), " on http://127.0.0.1:", srv.port, "/  (/stop shuts down)"
  waitForShutdown()

