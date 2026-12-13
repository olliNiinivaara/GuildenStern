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
  ## Per-WORKER stall sweep on the worker's own event loop: every
  ## tickintervalms, kill fds past their deadlines (stallScan -> shutdown(fd)).
  ## A child of w.scope, so shutdown's scope.cancel() stops it — no
  ## eventfd pokes, no global ticker thread. Cost: one timer wakeup + one
  ## O(maxslots) scan per tick per worker, hot path untouched.
  while not isShuttingDown():
    delay(w.srv.config.reaperTickMs)   # per-server tick (config knob)
    stallScan(w)
    if w.srv.tickExtra != nil: w.srv.tickExtra(w)

proc shutdownWatcherLoop(w: Worker) {.flow.} =
  ## S3: event-driven shutdown watcher — requestShutdown pushes one token per
  ## worker on the server's SharedChan, so this recv() wakes immediately
  ## (cross-thread, native) instead of polling every 250 ms. Then cancel the
  ## worker's scope so parked sessions get CancelledError and unwind through
  ## their finally (slot release, closeLinger, clean close of doShutdown hooks).
  ## The watcher is itself a scope child, so the cancel also stops it.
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
  ## S1: gate on the server's SHARED slot Semaphore (permits == free pool slots;
  ## the pool's Treiber stack is lock-free, so all workers share both). Bounded
  ## by config.memoryWaitTimeoutMs via startTimeout poking the SAME sem queue —
  ## the lost-wakeup-free parkSince(epoch) pattern, no per-worker queue.
  ## On timeout a bare 429 + Connection: close is sent (no slot needed) and the
  ## caller must close. On shutdown, just return (caller breaks).
  let srv = w.srv
  let sem = srv.slotSem
  let deadline = nowMs() + srv.config.memoryWaitTimeoutMs
  var noticed = false
  while true:
    if isShuttingDown(): return
    if sem.permits > 0:
      dec sem.permits
      return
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
  ## One client connection, owned by worker `w` for its whole life (2.1).
  ## When no free memory, park on the worker-local queue until someone frees one.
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
        srv.logFd(lvlDebug, int(s.fd), "acquiring slot")
        http.slot = -1
        http.bodyReceived = 0
        http.responseStarted = false
        http.responseFinalized = false
        http.closeRequested = false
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
        srv.logFd(lvlDebug, int(s.fd), "calling request handler")
        srv.handler.call(addr http)   # S5: handler is a FlowFn value on the server object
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
            srv.logFd(lvlNotice, int(s.fd), "closing: incomplete body " & $http.bodyReceived & "/" &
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
    srv.logFd(lvlTRACE, int(s.fd), "session end")
    stallUnregister(srv, addr http)
    socketer.closeLinger(s)   # avoid RST eating an in-flight response


proc acceptFlow*(w: Worker) {.flow.} =
  ## Accept loop on THIS WORKER's own listener (2.1: threadCount>1 forces
  ## reusePort, so all workers bind the same port and the kernel spreads
  ## connections). `go sessionFlow(...)` references the module-level flow proc
  ## directly — no template splicing needed since S5.
  let server = w.srv
  w.listener = listenTcpReuse(server.port, backlog = listenBacklog, reusePort = server.config.reusePort)
  if w.id == 0: server.listener = w.listener   # legacy alias for shutdown/logs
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
    # not in the socket (0 = kernel default)
    if server.config.sndBufBytes > 0:
      var sndbuf = cint(server.config.sndBufBytes)
      discard setsockopt(client.fd, SOL_SOCKET, SO_SNDBUF, addr sndbuf, SockLen(sizeof(sndbuf)))
    # scope.go (not bare go): the session becomes a child of w.scope, so
    # shutdownWatcherLoop's scope.cancel() on shutdown reaches parked sessions.
    # sessionProc is the per-server dispatch (stream: sessionFlow; ws: wsSessionFlow)
    discard w.scope.go server.sessionProc.call(w, client)


proc workerThread*(w: Worker) {.thread, nimcall.} =
  ## Worker thread: own uring ring + scope; accept loop is a scope child so
  ## shutdown's scope.cancel() reaches a parked multishot accept (2.5).
  let server = w.srv
  server.log(lvlTRACE, "worker thread " & $w.id & ": entered")
  try:
    {.gcsafe.}:
      discard ringEnable()  # this thread's scheduler ring (stagelane/uring)
      discard w.scope.go shutdownWatcherLoop(w)
      discard w.scope.go stallReaperLoop(w)
      if not isNil(server.extraLoop): discard w.scope.go server.extraLoop.call(w)
      # 2.5: the accept loop must be a SCOPE CHILD, not the root task — only
      # then does scope.cancel() (from the watcher on shutdown) reach a parked
      # multishot uringAccept; posix.shutdown() on the listen fd does not
      # reliably complete a pending multishot accept CQE.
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
  ## Base-class initialization. Derived servers (e.g. FileServer) call this
  ## from their own init proc with a cast:
  ##   initStreamServer(cast[BaseServer](srv), port, config)
  ## `config` is passed by value and stored as the server's OWN copy
  ## (result.config) — after this call the knobs are mutable per server from
  ## the owning thread; the caller's config object is never shared live.
  signal(SIGPIPE, SIG_IGN)
  var cfg = config
  initConfig(cfg)
  result.config = cfg           # createShared zeroes memory: assign explicitly
  result.port = if cfg.port > 0: cfg.port else: port   # config port overrides the start proc's arg
  initLog(result, cfg.loglevel)
  result.memorypool = newMemoryPool(cfg.memoryPoolSize, cfg.memorySlotSizeKb * 1024)
  assert result.memorypool.hasMemory()
  result.slotSem = newSemaphore(result.config.memoryPoolSize)
  result.shutdownCh = newSharedChan[int](shutdownChCap)
  result.scope = newScope()
  servers.add(result)

  # stalled-socket registry; scanned by stallReaperLoop on this server's loop
  result.stallreg = newStallRegistry(result.config.maxSockets)
  # --

proc spawnWorkers*(server: BaseServer) =
  ## 2.1: spawn config.threadCount workers; each binds its own SO_REUSEPORT
  ## listener on the same port (normalizeConfig forces reusePort when >1) and
  ## runs its own scope/ring. Worker 0 aliases the legacy server fields so
  ## joinThread(server.thread) / requestShutdown keep working unchanged.
  ## Shared by every server flavor (startServerFlows, startWsServerFlows, ...).
  let n = server.config.threadCount
  for i in 0 ..< n:
    var w = createShared(WorkerCtx)
    w.srv = server
    w.id = i
    if i == 0:
      w.scope = server.scope            # reuse the legacy objects for worker 0
      w.stallreg = server.stallreg
    else:
      w.scope = newScope()
      w.stallreg = newStallRegistry(server.config.maxSockets)
    server.workers.add w
    workersAlive.atomicInc
    if i == 0: createThread(server.thread, workerThread, w)   # server.thread IS workers[0].thread
    else: createThread(w.thread, workerThread, w)

proc startServerFlows*(server: BaseServer, handler: FlowFn[proc (http: Http)]) =
  ## Internal: called from each server's own start proc:
  ##   proc startFileServer*(...): ptr FileServerObj =
  ##     ... initFileServer(result, ...) ...
  ##     startServerFlows(cast[BaseServer](result), flowFn(fileHandler))
  ## S5 (stagelane v0.3): the handler arrives as a FlowFn VALUE (the one place
  ## the `flowFn(name)` macro is needed — it requires the handler NAME) and is
  ## stored on the server object; sessionFlow calls it via
  ## `srv.handler.call(addr http)` and suspension chains through the value
  ## (verified by tmp/flowfn_test.nim). No templates, no genSym'd procs.
  ## Must be called AFTER initStreamServer (the thread body touches scope/pool/fds).
  server.handler = handler
  server.sessionProc = flowFn(sessionFlow)
  spawnWorkers(server)

proc startStreamServer(port: int, requestHandler: FlowFn[proc (http: Http)],
                        serverName = "",
                        config: ServerConfig = ServerConfig()): BaseServer {.discardable.} =
  ## Public one-call start for the plain stream server — hides allocation,
  ## initStreamServer and the flow/thread generation (startServerFlows):
  ##   let server = startStreamServer(8080, flowFn(handleRequest))
  ##   let server = startStreamServer(8081, flowFn(otherHandler), "other",
  ##                                  ServerConfig())  # own config copy
  ##   waitForShutdown()   # end-user wait: all workers of all servers done
  ##                       # (tests may joinThread(srv.thread) / per-worker)
  ## `port` and `serverName` are per-instance identity and stay explicit; `config`
  ## holds all shareable tuning knobs and is copied into the server at start,
  ## so the same config object can be passed to many servers.
  ## `flowFn(handleRequest)` is the single macro in the whole chain — it must
  ## see the handler NAME; everything it returns is plain procs and values.
  var server = createShared(BaseServerObj)
  server.name = if serverName == "": "server-" & $port else: serverName
  initStreamServer(server, port, config)
  startServerFlows(server, requestHandler)
  server.log(lvlInfo, "on port " & $port & ", memory pool " &
             $config.memoryPoolSize & " * " & $config.memorySlotSizeKb & " KiB")
  server

{.push discardable.}
template startStreamServer*(port: int, requestHandler: untyped,
                            serverName = "",
                            config: ServerConfig = ServerConfig()): BaseServer =
  ## syntactic sugar: pass the handler by its BARE NAME, flowFn is applied here:
  ##   let server = startStreamServer(8080, handleRequest)
  ##   let server = startStreamServer(8081, otherHandler, "other", ServerConfig())
  ## (the proc overload above still accepts an explicit flowFn(...) value)
  startStreamServer(port, flowFn(requestHandler), serverName, config)
{.pop.}

when isMainModule:
  import std/strutils   # parseInt/paramStr for the CLI args only

  let fileRoot = getCurrentDir()   # serve the folder the binary was started from

  proc handleRequest(http: Http) {.flow.} =
    if isPath(http, "/stop"):
      foreachBodyPart(http, part): discard part.len   # drain so reply() is allowed
      reply(http, "stopping", final = true)
      requestShutdown()
      return
    if not isMethod(http, "GET"):
      foreachBodyPart(http, part): discard part.len
      http.responsecode = 405
      reply(http, "GET only — read-only file server\n", final = true)
      return
    if isPath(http, "/"):
      # small HTML page listing the files in fileRoot, each a clickable link
      foreachBodyPart(http, part): discard part.len
      var body = "<!doctype html><meta charset=\"utf-8\"><title>files</title>" &
                 "<h1>" & fileRoot & "</h1><ul>"
      for kind, p in walkDir(fileRoot):
        if kind == pcFile:
          let name = p.extractFilename
          let esc = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
          body.add "<li><a href=\"/" & esc & "\">" & esc & "</a></li>"
      body.add "</ul>"
      setResponseHeaders(http, [("Content-Type", "text/html; charset=utf-8")])
      reply(http, body, final = true)
      return
    # GET /name -> download fileRoot/name (Range/206, 404, 416)
    serveFileRequest(http, fileRoot)

  let port = if paramCount() >= 1: parseInt(paramStr(1)) else: 8080
  # optional 2nd arg: worker count (list 2); 0/omitted = config default (cores/2)
  var cfg = ServerConfig()
  if paramCount() >= 2: cfg.threadCount = parseInt(paramStr(2))
  echo "file server for ", fileRoot, " on http://127.0.0.1:", port, "/  (/stop shuts down)"
  discard startStreamServer(port, handleRequest, "fileserver", cfg)
  waitForShutdown()   # blocks until requestShutdown() (e.g. /stop or SIGINT)
