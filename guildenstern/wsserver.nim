import std/[os, posix, nativesockets, strutils, atomics, typedthreads, locks]
import viscera/stagelane, viscera/stagelane/[net, uring, exec]
import viscera/stern, viscera/memorypool, viscera/socketer, viscera/wsproto
import streamserver
export stagelane, stern, socketer, Span

const wsFrameHdrMax* = 14        ## max websocket frame header size (writer render buffer)
const handshakeBufSize* = 4096   ## recv buffer while reading the 101 response head
const handshakeMaxBytes* = 8192  ## cap on the handshake response head
const clientChCap* = 64          ## buffered client-mode connect requests per server

type
  WsLane* = enum
    lnUrgent    ## PONG/CLOSE — must not queue behind payload
    lnControl   ## request/reply-style messages (wsSend)
    lnStream    ## app stream chunks, strict FIFO

  WsMsgKind* = enum
    wmText, wmBinary, wmClose

  WsMessage* = object
    ## one delivery from wsRecv
    kind*: WsMsgKind
    data*: string   ## payload (wmText/wmBinary); close reason (wmClose)

  OutMsg* = object
    ## One queued outbound chunk; payload lives in a pool slot (shared on
    ## broadcast via per-slot atomic refcount).
    slot*: int
    opcode*: WsOpcode
    fin*: bool        ## false for all but the last chunk of a big message
    lane*: WsLane
    sent*: int        ## payload bytes already written (partial-send progress)
    coalesce*: bool   ## PONG: replaces queued coalescables on the same lane

  OutRing* = object
    ## fixed-capacity ring of OutMsg — preallocated per connection, never grows
    buf*: ptr UncheckedArray[OutMsg]
    cap*: int
    head*: int        ## index of oldest entry
    count*: int

  WsConnObj* {.inheritable.} = object of HttpObj
    ## A websocket connection. IS the HttpObj: pre-upgrade the socketer
    ## getters (getPath, getHeaderData, ...) work via cast[Http](ws).
    open*: bool            ## false once closed/EOF — the handler's loop guard
    isClient*: bool        ## client mode (connectWs): frames we send are masked
    wsState*: WsState      ## fragmentation/protocol state (wsproto)
    inAcc*: string         ## inbound bytes not yet parsed (pre-upgrade: none)
    lanes*: array[3, OutRing]  ## [lnUrgent, lnControl, lnStream] fixed rings
    outqLock*: Lock
    outqWake*: SharedChan[int]   ## cross-thread wake for the writer flow
    outqClosed*: bool
    writerDone*: SharedChan[int] ## writer flow signals exit here
    wireHdr*: array[wsFrameHdrMax, char]    ## per-conn header render buffer (writer only)
    connIdx*: int                 ## index in the server conn registry; -1 = not registered
    streamBusy*: Atomic[bool]
    streamIsBinary*: bool
    streamFirst*: bool             ## next chunk is the message's first frame
    streamQ*: WaitQueue            ## parked wsBeginStream waiters
    spaceQ*: WaitQueue             ## producers parked on a full lane (backpressure)
    fullSince*: int64              ## ms when a lane first became full; 0 = not full
    lastInbound*: int64            ## ms of last inbound frame (keepalive liveness)
    lastPing*: int64               ## ms of last keepalive PING we sent
    pingOutstanding*: bool         ## a ping awaits an inbound reply (any inbound clears it)
    closeCause*: WsCloseCause      ## why this conn closed
    closeDetail*: string           ## human-readable detail (e.g. close code)

  WsConn* = ptr WsConnObj

  WsServerConfig* = object of ServerConfig
    wsQueueLen* = 64             ## outbound ring capacity per lane
    wsSlowClientGraceSec* = 10   ## lane full this long (seconds) -> close that conn
    wsPingIntervalSec* = 32      ## keepalive ping on idle conns (0 = off);
                                 ## rounded to a multiple of the reaper tick
    # SO_SNDBUF cap is inherited as ServerConfig.sndBufKb; unset (<0) resolves
    # to 64 KiB for wsserver, 0 explicitly leaves the kernel default.

  WsCloseCause* = enum
    wcPeerClosed     ## clean close handshake or EOF from the peer
    wcServerClosed   ## the server side called wsClose (its own close code)
    wcProtocolError  ## close 1002/1007/1009 — protocol violation
    wcReceiveError   ## readers's receive failed — connection lost
    wcSendError      ## writer's send failed — connection lost
    wcSlowClient     ## dropped by the slow-client grace (queue full too long)
    wcNoPong         ## keepalive: no inbound traffic within 2 ping intervals
    wcRejected       ## upgrade rejected — plain HTTP reply, never a websocket
    wcRefused        ## refused before upgrade: pool/registry exhausted (503)
    wcHandlerError   ## handler raised an exception (logged once via logClose)

  WsClientReq* = object
    host*: string
    port*: int
    path*: string
    handler*: FlowFn[proc (ws: WsConn)]   ## called with the connected WsConn on success
    onErr*: proc(msg: string) {.gcsafe.}
      ## nil = log at lvlWarn instead. Called (non-flow) when the connect or
      ## handshake fails: connect refused/timeout, HTTP error status instead of
      ## 101, or Sec-WebSocket-Accept mismatch. `msg` says which and why.
      ## A CLOSURE, so it can be inlined into the connectWs call.

  WsConnRegistry* = object
    ## fixed-capacity registry of live connections (StallRegistry pattern —
    ## no seq growth, no per-broadcast allocation)
    slots*: ptr UncheckedArray[WsConn]
    freeStack*: ptr UncheckedArray[int32]
    freeCount*: int
    maxConns*: int
    lock*: Lock

  WsServerObj* = object of BaseServerObj
    wsHandler*: FlowFn[proc (ws: WsConn)]   ## handler as a FlowFn value
    wsconfig*: WsServerConfig               ## the server's OWN copy of the WS knobs
    conns*: WsConnRegistry                   ## all live conns (server + client mode)
    clientCh*: SharedChan[WsClientReq]      ## cross-thread client-launch requests

  WsServer* = ptr WsServerObj

# ---------------------------------------------------------------------------
# conn registry: fixed array + free-list + lock
# ---------------------------------------------------------------------------

proc registerConn(srv: WsServer, ws: WsConn): bool =
  withLock srv.conns.lock:
    if srv.conns.freeCount <= 0: return false
    dec srv.conns.freeCount
    let i = int(srv.conns.freeStack[srv.conns.freeCount])
    srv.conns.slots[i] = ws
    ws.connIdx = i
    result = true

proc unregisterConn(srv: WsServer, ws: WsConn) =
  withLock srv.conns.lock:
    let i = ws.connIdx
    if i < 0 or i >= srv.conns.maxConns or srv.conns.slots[i] != ws: return
    srv.conns.slots[i] = nil
    srv.conns.freeStack[srv.conns.freeCount] = int32(i)
    inc srv.conns.freeCount
    ws.connIdx = -1

proc logClose(srv: WsServer, ws: WsConn) =
  ## Single authoritative close event: one line per closed connection at a
  ## cause-appropriate level (normal lifecycle visible at default lvlInfo).
  let lvl = case ws.closeCause
    of wcPeerClosed, wcServerClosed: lvlInfo
    of wcRejected, wcSlowClient, wcNoPong, wcReceiveError, wcSendError: lvlNotice
    of wcRefused: lvlDebug   # acquireSlotWait already logged the policy rejection
    of wcProtocolError: lvlWarn
    of wcHandlerError: lvlError
  srv.logFd(lvl, int(ws.fd), "ws closed: cause=" & $ws.closeCause &
            (if ws.closeDetail.len > 0: " detail=" & ws.closeDetail else: ""))

# ---------------------------------------------------------------------------
# raw socket write (101 handshake has no status line via socketer's reply path)
# ---------------------------------------------------------------------------

proc sendAll*(fd: SocketHandle, data: ptr UncheckedArray[char], len: int) {.flow.} =
  var off = 0
  while off < len:
    let r = ringSend(int(fd), unsafeAddr data[off], len - off)
    if r >= 0: off += r
    elif r == -EINTR: continue
    else: raiseOSError(OSErrorCode(-r))

proc sendAll*(fd: SocketHandle, s: string) {.flow.} =
  if s.len > 0:
    sendAll(fd, cast[ptr UncheckedArray[char]](unsafeAddr s[0]), s.len)

# ---------------------------------------------------------------------------
# upgrade decision (called by the handler while the conn is still HTTP)
# ---------------------------------------------------------------------------

proc isUpgradeRequest*(ws: WsConn): bool =
  ## RFC 6455 §4.1 opening-handshake shape.
  let http = cast[Http](ws)
  if not isMethod(http, "GET"): return false
  let up = $getHeaderData(http, "Upgrade")
  if cmpIgnoreCase(up, "websocket") != 0: return false
  var hasUpgrade = false
  for part in splitSpan(getHeaderData(http, "Connection"), ','):
    if cmpIgnoreCase($part, "upgrade") == 0: hasUpgrade = true
  if not hasUpgrade: return false
  if $getHeaderData(http, "Sec-WebSocket-Key") == "": return false
  true

proc rejectUpgrade*(ws: WsConn, code: int, msg: string) {.flow.} =
  ## Plain HTTP error reply + close; the connection never becomes a websocket.
  ## The single report is logClose's wcRejected line in wsSessionFlow.finally.
  socketer.replyRaw(cast[Http](ws), code, msg & "\n")
  ws.open = false
  ws.closeCause = wcRejected
  ws.closeDetail = "HTTP " & $code & " " & msg

proc acceptUpgrade*(ws: WsConn) {.flow.} =
  ## Validate the upgrade headers and send 101. Raises on bad requests —
  ## the handler should call rejectUpgrade itself for app-level vetoes.
  let http = cast[Http](ws)
  let srv = cast[WsServer](http.server)
  if not isUpgradeRequest(ws):
    raise newException(ValueError, "not a websocket upgrade request")
  if $getHeaderData(http, "Sec-WebSocket-Version") != "13":
    rejectUpgrade(ws, 426, "unsupported websocket version")
    raise newException(ValueError, "websocket version mismatch")
  let key = $getHeaderData(http, "Sec-WebSocket-Key")
  sendAll(ws.fd, wsproto.wsHandshakeResponse(key))
  # bytes that arrived in the same TCP segment as the upgrade request (the
  # client's first frames) sit in the slot right after the header — keep them
  let pool = srv.memorypool
  let sp = pool.slots[http.slot]
  if http.slot >= 0 and sp.len > http.headerEnd and http.headerEnd >= 0:
    let n = sp.len - http.headerEnd
    ws.inAcc = newString(n)
    copyMem(addr ws.inAcc[0], addr sp.p[http.headerEnd], n)
  ws.open = true
  srv.logFd(lvlInfo, int(ws.fd), "websocket upgrade accepted (101)")

# ---------------------------------------------------------------------------
# outbound queue: fixed rings per lane + one writer flow per conn
# ---------------------------------------------------------------------------

proc initOutq(ws: WsConn, queueLen: int) =
  for i in 0 ..< 3:
    ws.lanes[i].buf = cast[ptr UncheckedArray[OutMsg]](allocShared0(sizeof(OutMsg) * queueLen))
    ws.lanes[i].cap = queueLen
    ws.lanes[i].head = 0
    ws.lanes[i].count = 0
  initLock(ws.outqLock)
  ws.outqWake = newSharedChan[int](1)
  ws.writerDone = newSharedChan[int](1)
  ws.outqClosed = false
  ws.streamBusy.store(false, moRelaxed)
  ws.streamIsBinary = false
  ws.streamFirst = true
  ws.streamQ = newWaitQueue()
  ws.spaceQ = newWaitQueue()
  ws.fullSince = 0
  ws.lastInbound = nowMs()
  ws.lastPing = 0
  ws.pingOutstanding = false
  ws.closeCause = wcPeerClosed
  ws.closeDetail = ""

proc ringPush(r: var OutRing, m: OutMsg): bool =
  if r.count >= r.cap: return false
  let i = (r.head + r.count) mod r.cap
  r.buf[i] = m
  inc r.count
  true

proc ringPop(r: var OutRing, m: var OutMsg): bool =
  if r.count == 0: return false
  m = r.buf[r.head]
  r.head = (r.head + 1) mod r.cap
  dec r.count
  true

proc pushOutMsg(ws: WsConn, m: OutMsg): bool =
  ## push one already-filled OutMsg (its slot already acquired) onto the lane
  ## ring; wakes the writer. Caller must release the slot ref on false.
  ## NON-FLOW, any thread. Lock order: registry lock -> outq lock, never reverse.
  let srv = cast[WsServer](ws.server)
  withLock ws.outqLock:
    if ws.outqClosed or not ws.open: return false
    let r = addr ws.lanes[ord(m.lane)]
    if m.coalesce:
      # drop queued coalescables on this lane (RFC 6455 5.5.3 for PONG)
      var kept = 0
      for k in 0 ..< r.count:
        let idx = (r.head + k) mod r.cap
        if r.buf[idx].coalesce:
          releaseSlotRef(srv.memorypool, r.buf[idx].slot)
        else:
          if kept != k: r.buf[(r.head + kept) mod r.cap] = r.buf[idx]
          inc kept
      r.count = kept
    if not ringPush(r[], m):
      ws.fullSince = nowMs()    # lane full — slow-client grace clock starts
      return false
  var tok = 1
  discard ws.outqWake.tryPush(tok)
  true

proc enqueueMsg*(ws: WsConn, lane: WsLane, op: WsOpcode, payload: string,
                 coalesce = false): bool =
  ## NON-FLOW, callable from ANY thread: copy payload into a pool slot and
  ## push an OutMsg onto the lane ring. Returns false when the ring is full
  ## or the pool is empty (caller decides: drop or park-and-retry).
  ## Never blocks. Large payloads are chunked into slot-sized continuation frames.
  if not ws.open or ws.outqClosed: return false
  let srv = cast[WsServer](ws.server)
  let chunkCap = srv.config.memorySlotSizeKb * 1024
  var off = 0
  var first = true
  while off < payload.len or (payload.len == 0 and first):
    let n = min(chunkCap, payload.len - off)
    let slot = acquireSlotRef(srv.memorypool)
    if slot == -1: return false    # pool exhausted — drop
    let sp = srv.memorypool.slots[slot]
    if n > 0: copyMem(sp.p, unsafeAddr payload[off], n)
    srv.memorypool.slots[slot].len = n
    let m = OutMsg(slot: slot, opcode: (if first: op else: opContinuation),
                   fin: off + n >= payload.len, lane: lane, sent: 0, coalesce: coalesce)
    if not pushOutMsg(ws, m):
      releaseSlotRef(srv.memorypool, slot)
      return false
    off += n
    first = false
    if payload.len == 0: break
  true

proc wsSendTo*(srv: WsServer, targets: openArray[WsConn], data: string,
               binary = false, exclude: WsConn = nil): int {.discardable.} =
  ## Send one message to an explicit target list (group multicast). The
  ## payload is copied ONCE into a pool slot per chunk; the same slot index
  ## is fanned out with shareSlot (refcount++), so N targets cost 1 copy.
  ## Closed/full rings are skipped per target (never park on one stalled
  ## receiver). Returns the number of conns enqueued.
  ## Caller must NOT hold srv.conns.lock (wsBroadcast does).
  let chunkCap = srv.config.memorySlotSizeKb * 1024
  let op = if binary: opBinary else: opText
  var delivered = 0
  var off = 0
  var first = true
  while off < data.len or (data.len == 0 and first):
    let n = min(chunkCap, data.len - off)
    let slot = acquireSlotRef(srv.memorypool)
    if slot == -1: break   # pool exhausted: deliver what we have so far
    let sp = srv.memorypool.slots[slot]
    if n > 0: copyMem(sp.p, unsafeAddr data[off], n)
    srv.memorypool.slots[slot].len = n
    let m = OutMsg(slot: slot, opcode: (if first: op else: opContinuation),
                   fin: off + n >= data.len, lane: lnControl, sent: 0, coalesce: false)
    var pushed = 0
    for c in targets:
      if c == nil or c == exclude: continue
      shareSlot(srv.memorypool, slot)            # this conn's writer will dec it
      if pushOutMsg(c, m): inc pushed
      else: releaseSlotRef(srv.memorypool, slot) # ring full/closed: skip this target only
    if pushed == 0: releaseSlotRef(srv.memorypool, slot)  # nobody took the acquire ref
    delivered += pushed
    off += n
    first = false
    if data.len == 0: break
  delivered

proc wsBroadcast*(srv: WsServer, data: string, binary = false,
                  exclude: WsConn = nil): int {.discardable.} =
  ## Send one message to ALL registered connections (registry snapshot under
  ## the registry lock, then wsSendTo). Lock order: registry lock -> outq lock.
  withLock srv.conns.lock:
    result = wsSendTo(srv, srv.conns.slots.toOpenArray(0, srv.conns.maxConns - 1),
                      data, binary, exclude)

proc wsWriterFlow(w: Worker, ws: WsConn) {.flow.} =
  ## THE single writer of this connection's fd — runs on the owning worker,
  ## so frames from any enqueueing thread can never interleave on the wire.
  let srv = cast[WsServer](ws.server)
  let fd = int(ws.fd)
  var parked = false
  try:
    while true:
      if isShuttingDown() and ws.outqClosed: break
      # pop by lane priority: urgent, control, stream
      var m: OutMsg
      var got = false
      withLock ws.outqLock:
        for li in 0 ..< 3:
          if ringPop(ws.lanes[li], m):
            got = true
            break
        if not got and ws.outqClosed: break
      if not got:
        if ws.outqClosed: break
        # park until enqueue wakes us (cross-thread) or shutdown
        parked = true
        try:
          discard ws.outqWake.recv()
        except SharedChanClosed:
          break
        parked = false
        continue
      # a pop freed a ring slot and (below) a pool slot — wake parked producers
      notifyAll(ws.spaceQ)
      withLock ws.outqLock:
        if ws.lanes[0].count < ws.lanes[0].cap and ws.lanes[1].count < ws.lanes[1].cap and
           ws.lanes[2].count < ws.lanes[2].cap:
          ws.fullSince = 0
      # render header into the per-conn wire buffer, send header + payload
      let sp = srv.memorypool.slots[m.slot]
      let mk = (if ws.isClient: newMaskKey() else: default(array[4, char]))
      let hdr = frameHeader(m.opcode, sp.len, fin = m.fin, masked = ws.isClient, maskKey = mk)
      if ws.isClient and sp.len > 0:
        # client→server frames must be masked; the slot is exclusively this
        # conn's (client conns are never broadcast-shared), so mask in place
        var ki: array[4, int]
        for i in 0 ..< 4: ki[i] = uint8(mk[i]).int
        unmaskBuf(sp.p, sp.len, ki)
      var sentHdr = 0
      var ok = true
      var failDetail = ""
      while sentHdr < hdr.len:
        let r = ringSend(fd, unsafeAddr hdr[sentHdr], hdr.len - sentHdr, 5000)
        if r >= 0: sentHdr += r
        elif r == -EINTR: continue
        else: ok = false; failDetail = ioErrorDetail(r); break
      if ok:
        while m.sent < sp.len:
          let r = ringSend(fd, addr sp.p[m.sent], sp.len - m.sent, 5000)
          if r > 0: m.sent += r
          elif r == -EINTR: continue
          else: ok = false; failDetail = ioErrorDetail(r); break
      releaseSlotRef(srv.memorypool, m.slot)   # refcount-- (shared slots: last writer frees)
      if not ok:
        srv.logFd(lvlDebug, fd, "writer: send failed — closing conn: " & failDetail)
        ws.open = false
        ws.closeCause = wcSendError
        ws.closeDetail = "send failed: " & failDetail
        withLock ws.outqLock: ws.outqClosed = true
        break
  except CancelledError:
    discard
  finally:
    # drain remaining queued slots so no pool slot leaks
    withLock ws.outqLock:
      for li in 0 ..< 3:
        var m: OutMsg
        while ringPop(ws.lanes[li], m):
          releaseSlotRef(srv.memorypool, m.slot)
      ws.outqClosed = true
    var tok = 1
    discard ws.writerDone.tryPush(tok)
    srv.logFd(lvlTRACE, fd, "writer flow exited")

proc wsSend*(ws: WsConn, data: string, binary = false): bool {.discardable.} =
  ## Send one data message — ANY thread may call; non-blocking enqueue onto
  ## the conn's outq (CONTROL lane); the owning worker's writer flow sends it.
  ## false = conn closed / ring full / pool empty (message dropped).
  enqueueMsg(ws, lnControl, if binary: opBinary else: opText, data)

proc wsClose*(ws: WsConn, code = 1000): bool {.discardable.} =
  ## CLOSE frame on the URGENT lane; marks the conn closed for enqueueing.
  ## Records its own cause (wcServerClosed) + code so the session's logClose
  ## reports it like any other close.
  result = enqueueMsg(ws, lnUrgent, opClose, closeFrameBody(code))
  ws.open = false
  ws.closeCause = wcServerClosed
  ws.closeDetail = "server wsClose " & $code

# ---------------------------------------------------------------------------
# streaming send: begin/chunk/end, one active stream per conn (FIN rule)
# ---------------------------------------------------------------------------

proc enqueueMsgAwait*(ws: WsConn, lane: WsLane, op: WsOpcode, payload: string,
                     coalesce = false, fin = true) {.flow.} =
  ## enqueue with backpressure: parks on the conn's spaceQ until the writer
  ## frees a ring slot / pool slot. Flow context only. Payloads larger than
  ## one slot are split into continuation pieces; `fin` applies to the last.
  if not ws.open or ws.outqClosed: return
  let srv = cast[WsServer](ws.server)
  let chunkCap = srv.config.memorySlotSizeKb * 1024
  var off = 0
  var first = true
  while off < payload.len or (payload.len == 0 and first):
    let n = min(chunkCap, payload.len - off)
    let slot = acquireSlotRef(srv.memorypool)
    if slot == -1:
      park(ws.spaceQ)          # pool exhausted — writer frees slots on send
      continue
    if n > 0: copyMem(srv.memorypool.slots[slot].p, unsafeAddr payload[off], n)
    srv.memorypool.slots[slot].len = n
    let m = OutMsg(slot: slot,
                   opcode: (if first: op else: opContinuation),
                   fin: fin and (off + n >= payload.len),
                   lane: lane, sent: 0, coalesce: coalesce)
    if pushOutMsg(ws, m):
      off += n
      first = false
      if payload.len == 0: return
      continue
    releaseSlotRef(srv.memorypool, slot)
    park(ws.spaceQ)            # ring full — retry after the writer drains
    # retry the SAME piece: off unchanged

proc wsBeginStream*(ws: WsConn, binary = false) {.flow.} =
  ## Acquire the connection's single stream lease (fragments of one message
  ## must not interleave with another's — RFC 6455 §5.4). Parks while another
  ## stream is active on this conn.
  var exp = false
  while not ws.streamBusy.compareExchange(exp, true):
    park(ws.streamQ)
  ws.streamIsBinary = binary
  ws.streamFirst = true

proc wsStreamChunk*(ws: WsConn, data: string) {.flow.} =
  ## One stream chunk: first chunk is a text/binary frame with FIN=0, later
  ## chunks continuation frames FIN=0. Parks on backpressure.
  let op = if ws.streamFirst: (if ws.streamIsBinary: opBinary else: opText)
           else: opContinuation
  ws.streamFirst = false
  enqueueMsgAwait(ws, lnStream, op, data, fin = false)

proc wsEndStream*(ws: WsConn, lastChunk = "") {.flow.} =
  ## Final chunk with FIN=1 (may be empty), then release the lease.
  let op = if ws.streamFirst: (if ws.streamIsBinary: opBinary else: opText)
           else: opContinuation
  enqueueMsgAwait(ws, lnStream, op, lastChunk, fin = true)
  ws.streamBusy.store(false, moRelease)
  notifyAll(ws.streamQ)

proc wsRecv*(ws: WsConn): WsMessage {.flow.} =
  ## Park until one complete data message arrives. Ping→pong and the close
  ## handshake are handled here; protocol violations close with 1002/1007/1009.
  let srv = cast[WsServer](ws.server)
  let maxMsg = srv.wsconfig.memorySlotSizeKb * 1024
  var buf: array[handshakeMaxBytes, char]
  while ws.open and not isShuttingDown():
    var pos = 0
    while pos < ws.inAcc.len:
      var f: WsFrame
      let (ps, consumed) = parseFrame(ws.inAcc, pos, f, maxPayload = maxMsg)
      if ps == psIncomplete: break
      if ps == psError:
        srv.logFd(lvlDebug, int(ws.fd), "wsRecv: frame parse error at pos=" & $pos)
        discard enqueueMsg(ws, lnUrgent, opClose, closeFrameBody(1002))
        ws.open = false
        ws.closeCause = wcProtocolError
        ws.closeDetail = "frame parse error"
        return WsMessage(kind: wmClose, data: "1002 protocol error")
      pos += consumed
      let a = handleFrame(ws.wsState, f, maxMessage = maxMsg,
                          maskedRequired = not ws.isClient)
      case a.kind
      of waNone: discard
      of waPong: discard enqueueMsg(ws, lnUrgent, opPong, a.payload, coalesce = true)
      of waMessage:
        if pos > 0 and pos < ws.inAcc.len: ws.inAcc = ws.inAcc[pos ..< ws.inAcc.len]
        elif pos >= ws.inAcc.len: ws.inAcc = ""
        stallTouch(ws.server, cast[Http](ws))
        return WsMessage(kind: if a.opcode == opText: wmText else: wmBinary, data: a.payload)
      of waClose:
        discard enqueueMsg(ws, lnUrgent, opClose, closeFrameBody(if a.closeCode == 0: 1000 else: a.closeCode))
        ws.open = false
        ws.closeCause = (if a.closeCode == 1002 or a.closeCode == 1007 or a.closeCode == 1009: wcProtocolError else: wcPeerClosed)
        ws.closeDetail = "close " & $a.closeCode
        if pos > 0 and pos < ws.inAcc.len: ws.inAcc = ws.inAcc[pos ..< ws.inAcc.len]
        elif pos >= ws.inAcc.len: ws.inAcc = ""
        return WsMessage(kind: wmClose, data: $a.closeCode)
    if pos > 0:
      if pos < ws.inAcc.len: ws.inAcc = ws.inAcc[pos ..< ws.inAcc.len]
      else: ws.inAcc = ""
    let r = ringRecv(int(ws.fd), addr buf[0], buf.len)
    if r == 0:
      ws.open = false
      ws.closeCause = wcPeerClosed
      ws.closeDetail = "eof"
      return WsMessage(kind: wmClose, data: "eof")
    if r < 0:
      if r == -EINTR: continue
      let detail = ioErrorDetail(r)
      ws.open = false
      ws.closeCause = wcReceiveError
      ws.closeDetail = "recv error: " & detail
      return WsMessage(kind: wmClose, data: "recv error: " & detail)
    var chunk = newString(r)
    copyMem(addr chunk[0], addr buf[0], r)
    ws.inAcc.add chunk
    ws.lastInbound = nowMs()
    ws.pingOutstanding = false
    stallTouch(ws.server, cast[Http](ws))
  if isShuttingDown():
    ws.closeCause = wcServerClosed
    ws.closeDetail = "shutdown"
  return WsMessage(kind: wmClose, data: "closed")


# ---------------------------------------------------------------------------
# client mode: connectWs — same server object dials out as a WS client
# ---------------------------------------------------------------------------

type WsHandshakeError* = object of ValueError

proc dialWs(srv: WsServer, host: string, port: int, path: string): WsConn {.flow.} =
  ## Client mode: dial out, do the RFC 6455 opening handshake (we send the
  ## upgrade request with a fresh key, validate the 101 + accept key), and
  ## return a WsConn that lives in the same registry and is driven by the
  ## SAME wsRecv/wsSend/wsClose API. Must be called from a flow on one of the
  ## server's worker scopes — the conn is then owned by that worker.
  let s = connectTcp(host, port)
  setBlocking(s.fd, true)   # ring ops need BLOCKING sockets
  var one = 1.cint
  discard setsockopt(s.fd, cint(posix.IPPROTO_TCP), posix.TCP_NODELAY,
                     addr one, SockLen(sizeof(one)))
  applySndBufKb(s.fd, srv.wsconfig.sndBufKb)
  let key = wsClientKey()
  sendAll(s.fd, wsHandshakeRequest(key, path, host & ":" & $port))
  # read the response head (≤4 KiB is plenty for a 101)
  var hdr = ""
  var buf: array[handshakeBufSize, char]
  while "\c\L\c\L" notin hdr:
    let r = ringRecv(int(s.fd), addr buf[0], buf.len)
    if r <= 0:
      s.close()
      raise newException(WsHandshakeError, "connection closed during handshake")
    var chunk = newString(r)
    copyMem(addr chunk[0], addr buf[0], r)
    hdr.add chunk
    if hdr.len > handshakeMaxBytes:
      s.close()
      raise newException(WsHandshakeError, "oversized handshake response")
  let splitAt = hdr.find("\c\L\c\L")
  let head = hdr[0 ..< splitAt]
  let rest = hdr[splitAt + 4 ..< hdr.len]
  let lines = head.split("\c\L")
  if lines.len == 0 or not lines[0].startsWith("HTTP/1.1 101"):
    s.close()
    raise newException(WsHandshakeError, "handshake rejected: " & (if lines.len > 0: lines[0] else: "empty"))
  var acceptOk = false
  for ln in lines[1 ..< lines.len]:
    let c = ln.find(':')
    if c > 0 and cmpIgnoreCase(ln[0 ..< c].strip(), "Sec-WebSocket-Accept") == 0:
      acceptOk = ln[c + 1 ..< ln.len].strip() == wsAcceptKey(key)
  if not acceptOk:
    s.close()
    raise newException(WsHandshakeError, "Sec-WebSocket-Accept mismatch")
  var conn = createShared(WsConnObj)
  conn.server = cast[BaseServer](srv)
  conn.fd = s.fd
  conn.slot = -1
  conn.stallSlot = -1
  conn.open = true
  conn.isClient = true
  conn.inAcc = rest
  conn.connIdx = -1
  initOutq(conn, srv.wsconfig.wsQueueLen)
  if not registerConn(srv, conn):
    srv.logFd(lvlWarn, int(s.fd), "client mode: conn registry full")
  srv.logFd(lvlInfo, int(s.fd), "client mode: connected to " & host & ":" & $port & path)
  conn

proc reportClientErr(srv: WsServer, req: WsClientReq, msg: string) =
  if req.onErr != nil:
    try: req.onErr(msg)
    except Exception as e: srv.log(lvlWarn, "onErr callback error: " & e.msg)
  else:
    srv.log(lvlWarn, "client connect " & req.host & ":" & $req.port & req.path & " failed: " & msg)

proc runClientReq(w: Worker, req: WsClientReq) {.flow.} =
  ## runs ON a worker: connect, spawn the writer, hand the conn to the handler
  let srv = cast[WsServer](w.srv)
  try:
    let ws = dialWs(srv, req.host, req.port, req.path)
    discard w.scope.go wsWriterFlow(w, ws)
    req.handler.call(ws)
    unregisterConn(srv, ws)
    logClose(srv, ws)
  except WsHandshakeError as e:
    reportClientErr(srv, req, e.msg)
  except CancelledError:
    discard   # shutdown scope cancel — normal
  except Exception as e:
    reportClientErr(srv, req, e.msg)

proc clientDispatcherLoop(w: Worker) {.flow.} =
  ## Per-worker: receive client-launch requests cross-thread via SharedChan
  ## and run them on this worker.
  let srv = cast[WsServer](w.srv)
  while not isShuttingDown():
    var req: WsClientReq
    try:
      req = srv.clientCh.recv()
    except SharedChanClosed:
      return
    if isShuttingDown(): return
    discard w.scope.go runClientReq(w, req)

proc connectWs*(srv: WsServer, host: string, port: int, path: string,
                   handler: FlowFn[proc (ws: WsConn)],
                   onErr: proc(msg: string) {.gcsafe.} = nil) =
  ## Launch a client-mode connection FROM ANY THREAD (main included — unlike
  ## scope.go, this is cross-thread safe): the request is queued and some worker
  ## runs connectWs + your handler. This is the client-mode UX entry point:
  ##   connectWs(srv, "127.0.0.1", 8080, "/ws", flowFn(onClientConn), onErr)
  ## Failure reporting: queue full raises ValueError synchronously; async
  ## failures (connect refused/timeout, non-101 reply, accept-key mismatch) are
  ## delivered to `onErr` (or logged at lvlWarn when nil).
  var req = WsClientReq(host: host, port: port, path: path, handler: handler, onErr: onErr)
  if srv.clientCh.tryPush(req) != coOk:
    raise newException(ValueError, "client request queue full")

template connectWs*(srv: WsServer, host: string, port: int, path: string,
                      handler: untyped, onErrBody: untyped) =
  ## syntactic sugar: handler passed bare (flowFn applied here), error handler
  ## as an expression over `msg`:
  ##   connectWs(srv, "127.0.0.1", 8080, "/ws", myClientHandler, (echo "connect failed: ", msg))
  connectWs(srv, host, port, path, flowFn(handler),
               proc(msg {.inject.}: string) {.gcsafe.} = onErrBody)

# ---------------------------------------------------------------------------
# ws-specific per-tick scans (run via the shared stallReaperLoop's tickExtra
# hook — the accept/worker/shutdown/slot machinery itself lives in
# streamserver.nim and is NOT cloned here)
# ---------------------------------------------------------------------------

proc slowClientScan(w: Worker) =
  ## Kill conns whose outbound lane has been full past the grace period so a
  ## stalled receiver cannot pin pool slots forever.
  let srv = cast[WsServer](w.srv)
  let now = nowMs()
  let grace = int64(srv.wsconfig.wsSlowClientGraceSec) * 1000
  withLock srv.conns.lock:
    for i in 0 ..< srv.conns.maxConns:
      let c = srv.conns.slots[i]
      if c == nil: continue
      let fs = c.fullSince
      if fs > 0 and now - fs > grace:
        srv.logFd(lvlDebug, int(c.fd), "slow client: outbound queue full for " &
                  $(now - fs) & "ms > grace " & $grace & "ms")
        c.fullSince = 0
        c.closeCause = wcSlowClient
        c.closeDetail = "outbound queue full " & $(now - fs) & "ms"
        discard posix.shutdown(c.fd, SHUT_RDWR)

proc effectivePingMs(cfg: WsServerConfig, reaperTickMs: int): int64 =
  ## wsPingIntervalSec -> ms, rounded down to a multiple of the reaper tick
  ## (minimum one tick). 0/negative disables (initWsConfig normalizes <0).
  if cfg.wsPingIntervalSec <= 0: return 0
  let raw = int64(cfg.wsPingIntervalSec) * 1000
  let tick = int64(reaperTickMs)
  if tick <= 0: return raw
  max(tick, (raw div tick) * tick)

proc connHealthScan(w: Worker) =
  ## Keepalive on the reaper tick: ping conns idle >= effective ping interval.
  ## A sent ping sets pingOutstanding; any inbound bytes clear it. Drop with
  ## wcNoPong only if an outstanding ping is unanswered for ~2 intervals.
  ## 0 disables.
  let srv = cast[WsServer](w.srv)
  let pingMs = effectivePingMs(srv.wsconfig, srv.config.reaperTickMs)
  if pingMs <= 0: return
  let now = nowMs()
  withLock srv.conns.lock:
    for i in 0 ..< srv.conns.maxConns:
      let c = srv.conns.slots[i]
      if c == nil or not c.open: continue
      if c.pingOutstanding:
        if now - c.lastPing >= 2 * pingMs:
          let age = now - c.lastPing
          srv.logFd(lvlDebug, int(c.fd), "keepalive: ping unanswered for " & $age &
                    "ms (2 x ping interval " & $pingMs & "ms)")
          c.open = false
          c.closeCause = wcNoPong
          c.closeDetail = "ping unanswered " & $age & "ms"
          discard posix.shutdown(c.fd, SHUT_RDWR)
        continue
      let idle = now - c.lastInbound
      if idle >= pingMs and now - c.lastPing >= pingMs:
        if enqueueMsg(c, lnUrgent, opPing, ""):
          c.lastPing = now
          c.pingOutstanding = true

proc wsTickExtra(w: Worker) =
  ## Per-tick WS work (called from the shared reaper loop).
  slowClientScan(w)
  connHealthScan(w)

proc wsSessionFlow*(w: Worker, s: TcpStream) {.flow.} =
  ## One client connection owned by worker `w` for its whole life. Single-shot:
  ## read one request header, then hand the connection to the WS handler.
  let srv = cast[WsServer](w.srv)
  srv.logFd(lvlDebug, int(s.fd), "session start (worker " & $w.id & ")")
  var conn: WsConnObj
  conn.server = w.srv
  conn.worker = w
  conn.fd = s.fd
  conn.stallSlot = -1
  conn.open = false
  conn.isClient = false
  conn.connIdx = -1
  initOutq(addr conn, cast[WsServer](w.srv).wsconfig.wsQueueLen)
  let http = cast[Http](addr conn)
  if not stallRegister(w.srv, http, int(s.fd)):
    srv.logFd(lvlWarn, int(s.fd), "stall registry full — refusing connection")
    s.close()
    return
  var inHandler = false
  try:
    if isShuttingDown():
      conn.closeCause = wcServerClosed
      conn.closeDetail = "shutdown"
      return
    conn.slot = -1
    conn.bodyReceived = 0
    conn.responseStarted = false
    conn.responseFinalized = false
    acquireSlotWait(w, http)
    conn.slot = acquireSlot(srv.memorypool)
    if conn.slot == -1:
      srv.slotSem.release()
      conn.closeCause = wcRefused
      conn.closeDetail = "503 out of memory slots"
      return   # acquireSlotWait timed out and sent 503 — close
    if isShuttingDown():
      conn.closeCause = wcServerClosed
      conn.closeDetail = "shutdown"
      return
    if not socketer.readHeader(http):
      conn.closeCause = wcPeerClosed
      conn.closeDetail = "peer closed before full header"
      return
    discard registerConn(cast[WsServer](w.srv), addr conn)
    srv.logFd(lvlDebug, int(s.fd), "calling ws handler")
    # the single writer runs as a scope child next to the handler
    discard w.scope.go wsWriterFlow(w, addr conn)
    inHandler = true
    srv.wsHandler.call(addr conn)   # handler does accept/rejectUpgrade, then the ws loop
    inHandler = false
    srv.logFd(lvlDebug, int(s.fd), "ws handler returned — closing")
  except CancelledError:
    conn.closeCause = wcServerClosed
    conn.closeDetail = "shutdown"
  except HandlerBug:
    conn.closeCause = wcHandlerError
    conn.closeDetail = "handler bug"
  except Exception as e:
    let fromHandler = inHandler
    inHandler = false
    let kind = classifyFailure(e, fromHandler)
    case kind
    of fkPeerGone:
      conn.closeCause = wcReceiveError
      conn.closeDetail = "peer gone: " & e.msg
    of fkClientProtocol:
      conn.closeCause = wcProtocolError
      conn.closeDetail = e.msg
    of fkCancelled:
      conn.closeCause = wcServerClosed
      conn.closeDetail = "shutdown"
    of fkHandlerError:
      conn.closeCause = wcHandlerError
      conn.closeDetail = e.msg
    of fkHandlerBug:
      conn.closeCause = wcHandlerError
      conn.closeDetail = "handler bug"
    else:
      conn.closeCause = wcReceiveError
      conn.closeDetail = "server I/O: " & e.msg
  finally:
    let wsSrv = cast[WsServer](w.srv)
    unregisterConn(wsSrv, addr conn)
    logClose(wsSrv, addr conn)
    # graceful goodbye: if this was a live websocket, send CLOSE 1001.
    # On shutdown the writer is scope-cancelled and would discard the queue, so
    # send directly (the writer can no longer interleave); otherwise enqueue.
    if conn.open:
      if isShuttingDown():
        # cancelled task: flow ops would re-raise CancelledError, so use a
        # plain blocking posix.send for the 4-byte CLOSE frame
        let cf = wsproto.closeFrame(1001)
        try: discard posix.send(conn.fd, unsafeAddr cf[0], cf.len.cint, 0)
        except Exception: discard
      else:
        discard enqueueMsg(addr conn, lnUrgent, opClose, closeFrameBody(1001))
    # close the outq (writer drains remaining slots and exits), then wait
    # for the writer so the stack `conn` is not used after this frame returns
    withLock conn.outqLock: conn.outqClosed = true
    var tok = 1
    discard conn.outqWake.tryPush(tok)
    try:
      discard conn.writerDone.recv()
    except Exception:
      discard
    if conn.slot >= 0:
      releaseSlot(srv.memorypool, conn.slot)
      srv.slotSem.release()
      conn.slot = -1
    stallUnregister(w.srv, http)
    socketer.closeLinger(s)

proc initWsConfig*(cfg: var WsServerConfig) =
  # Resolve the WS default before base initConfig turns negative into 0.
  if cfg.sndBufKb < 0: cfg.sndBufKb = 64
  initConfig(cast[ptr ServerConfig](addr cfg)[])
  if cfg.wsQueueLen <= 0: cfg.wsQueueLen = 64
  if cfg.wsSlowClientGraceSec <= 0: cfg.wsSlowClientGraceSec = 10
  if cfg.wsPingIntervalSec < 0: cfg.wsPingIntervalSec = 32
  # map WS knobs onto the base ServerConfig part consumed by the shared
  # accept/reaper machinery.
  cast[ptr ServerConfig](addr cfg)[].memoryWaitReplyCode = 503

proc initWsServer*(result: WsServer, port: int,
                   config: WsServerConfig = WsServerConfig()) =
  ## Base-server init: base config goes to server.config, WS knobs to
  ## server.wsconfig.
  var cfg = config
  initWsConfig(cfg)
  result.wsconfig = cfg
  initStreamServer(cast[BaseServer](result), port, cfg)
  let mc = cfg.maxSockets
  result.conns.slots = cast[ptr UncheckedArray[WsConn]](allocShared0(sizeof(WsConn) * mc))
  result.conns.freeStack = cast[ptr UncheckedArray[int32]](allocShared0(sizeof(int32) * mc))
  result.conns.maxConns = mc
  result.conns.freeCount = mc
  for i in 0 ..< mc: result.conns.freeStack[i] = int32(mc - 1 - i)
  initLock(result.conns.lock)
  result.clientCh = newSharedChan[WsClientReq](clientChCap)

proc startWsServerFlows*(server: WsServer, handler: FlowFn[proc (ws: WsConn)]) =
  ## Wire WS-specific hooks onto the shared streamserver machinery.
  server.wsHandler = handler
  server.sessionProc = flowFn(wsSessionFlow)      # dispatchLoop spawns this per conn
  server.tickExtra = wsTickExtra                  # slow-client + keepalive scans per tick
  server.extraLoop = flowFn(clientDispatcherLoop) # client-mode dial-out dispatcher
  spawnWorkers(cast[BaseServer](server), "wsserver-")

proc startWsServer*(port: int, handler: FlowFn[proc (ws: WsConn)],
                  config: WsServerConfig = WsServerConfig()): WsServer {.discardable.} =
  ## Public one-call start for the websocket server. Bound handler data works
  ## like startStreamServer (`flowFn(handleWs, data)`; box shared across workers,
  ## so mutable data needs a ref object with locking/atomics). Port 0 asks the OS
  ## for an ephemeral port; read `srv.port` after start.
  var server = createShared(WsServerObj)
  let effectivePort = if config.port > 0: config.port else: port
  if config.name.len > 0:
    server.name = config.name
  elif effectivePort > 0:
    server.name = "wsserver-" & $effectivePort
  initWsServer(server, port, config)
  startWsServerFlows(server, handler)
  server.log(lvlInfo, "on port " & $server.port & ", memory pool " &
             $server.config.memoryPoolSize & " * " & $server.config.memorySlotSizeKb & " KiB")
  server

{.push discardable.}
template startWsServer*(port: int, handler: untyped,
                        config: WsServerConfig = WsServerConfig()): WsServer =
  ## Bare-handler-name sugar; the proc overload accepts an explicit FlowFn value.
  startWsServer(port, flowFn(handler), config)
{.pop.}
