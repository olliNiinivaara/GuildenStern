import std/[os, posix, nativesockets, monotimes, strutils]
import stagelane, stagelane/[net, uring]
import stern, memorypool, httpparsing

const MAX_SOCKET_TIMEOUT_MS* = 5000
const INITIAL_BACKOFF_MS* = 1
const MAX_BACKOFF_MS* = MAX_SOCKET_TIMEOUT_MS
const maxDrainBytes* = 64 * 1024      ## bounded non-parking drain on close/error paths (anti-RST cap)
const drainScratchSize* = 4096        ## scratch buffer for the drain recv loop
const replyRawBufSize* = 512         ## replyRaw builds its one-shot response in a stack buffer
const sendfileChunkMax* = 1_000_000   ## max bytes per sendfile(2) call
const autoDrainSlots* = 2             ## auto-drain in reply() covers bodies up to this many slots

type
  SocketError* = object of IOError
  HandlerBug* = object of SocketError
    ## reply()/replyFile() called before the whole request body was read —
    ## already logged at lvlWarn at the raise site; session flows close the
    ## conn on this WITHOUT logging it again (no double report).

const
  MSG_DONTWAIT* = when defined(macosx): 0x80.cint else: 0x40.cint
  MSG_MORE* = 0x8000.cint
  intermediateflags: cint = MSG_NOSIGNAL + MSG_DONTWAIT + MSG_MORE
  lastflags: cint = MSG_NOSIGNAL + MSG_DONTWAIT

let
  version = "HTTP/1.1 "
  contentlen = "Content-Length: "
  shortdivider* = "\c\L"
  longdivider* = "\c\L\c\L"

proc wouldBlock(): bool =
  let e = errno
  e == EAGAIN or e == EWOULDBLOCK or e == EINTR

proc sendToSocket(fd: SocketHandle, data: ptr UncheckedArray[char], len: int, flags: cint) {.flow.} =
  var off = 0
  while off < len:
    let r = ringSend(int(fd), unsafeAddr data[off], len - off)
    if r >= 0: off += r
    elif r == -EINTR: continue
    else: raiseOSError(OSErrorCode(-r))

const finishChunked = "0\c\L\c\L"

proc reasonFor(code: int): string {.gcsafe.} =
  case code
  of 200: "OK"
  of 201: "Created"
  of 204: "No Content"
  of 400: "Bad Request"
  of 404: "Not Found"
  of 413: "Payload Too Large"
  of 416: "Range Not Satisfiable"
  of 429: "Too Many Requests"
  of 500: "Internal Server Error"
  else: ""
proc writeStatusLine(slot: var Slot, code: int) {.gcsafe.} =
  ## "HTTP/1.1 <code> <reason>\r\n" appended at slot.len via the memorypool writers.
  ## Uses literals instead of the version/shortdivider globals so it is gcsafe.
  slot.putStr("HTTP/1.1 ")
  slot.putInt(code)
  slot.putStr(" ")
  slot.putStr(reasonFor(code))
  slot.putStr("\c\L")

const chunkDataOffset = 8 ## reserved prefix space in the out-slot for "hex\r\n"

proc flushChunk(http: Http, final: bool) {.flow.} =
  ## Send the buffered out-slot as ONE send(): chunk-size prefix is written into
  ## the reserved prefix area, CRLF (and on final the "0\r\n\r\n" terminator)
  ## appended in-place. Data sits at p[chunkDataOffset ..< chunkDataOffset+n].
  let pool = http.server.memorypool
  let sp = pool.slots[http.slot]
  let n = sp.len
  http.server.logFd(lvlTRACE, int(http.fd), "flushChunk n=" & $n & " final=" & $final)
  if n == 0:
    if final:
      var fc = finishChunked
      sendToSocket(http.fd, cast[ptr UncheckedArray[char]](addr fc[0]), fc.len, lastflags)
    return
  # chunk-size prefix written inline into the reserved prefix area
  var pre: Slot = Slot(p: sp.p, len: 0)
  pre.putHex(n)
  pre.putStr("\c\L")
  let prelen = pre.len
  # data sits at [chunkDataOffset..); move it down right behind the size prefix
  if prelen != chunkDataOffset:
    moveMem(addr sp.p[prelen], addr sp.p[chunkDataOffset], n)
  sp.p[prelen + n] = '\c'
  sp.p[prelen + n + 1] = '\L'
  var total = prelen + n + 2
  var flags = intermediateflags
  if final:
    var fc = finishChunked
    copyMem(addr sp.p[total], unsafeAddr fc[0], fc.len)
    total += fc.len
    flags = lastflags
  sendToSocket(http.fd, sp.p, total, flags)
  pool.slots[http.slot].len = 0

proc prepareBodyForReply(http: Http): bool {.flow.} =
  ## Pre-reply guard for an unread request body. Returns true when the response
  ## must carry `Connection: close` (error reply with the body skipped).
  ## Policy when bodyReceived < contentlen:
  ##   - error code (>= 400): skip the body entirely, reply + close, no drain
  ##   - smallish body (contentlen <= 2 * slotcapacity): drain it into the slot
  ##     (discarded) so the slot can be reused and keep-alive stays valid
  ##   - otherwise (success code + huge unread body): handler bug -> HandlerBug
  result = false
  if http.bodyReceived >= http.contentlen: return false
  let pool = http.server.memorypool
  var code = http.responsecode
  if code == 0: code = 200
  if code >= 400:
    result = true
    # no flag needed: sessionFlow derives "deliberately skipped" from
    # http.responsecode >= 400 at the incomplete-body check
    http.server.logFd(lvlDebug, int(http.fd), "reply " & $code & " with unread body (" &
      $http.bodyReceived & "/" & $http.contentlen & ") — skipping body, Connection: close")
    return true
  if http.contentlen <= autoDrainSlots * pool.slotcapacity:
    http.server.logFd(lvlDebug, int(http.fd), "auto-draining unread body (" &
      $http.bodyReceived & "/" & $http.contentlen & " bytes, <= 2*slot) before reply")
    # body bytes that arrived with the header are already in the slot — count
    # them first (they are discarded, only the total matters here)
    let buffered = pool.slots[http.slot].len - http.headerEnd
    if buffered > 0:
      http.bodyReceived = min(buffered, http.contentlen)
    while http.bodyReceived < http.contentlen:
      let toRead = min(pool.slotcapacity, http.contentlen - http.bodyReceived)
      let r = ringRecv(int(http.fd), unsafeAddr pool.slots[http.slot].p[0], toRead)
      if r > 0:
        http.bodyReceived += r
        stallTouch(http.server, http)
      elif r == 0:
        raise newException(SocketError, "peer closed mid-body: " & $http.bodyReceived &
                           "/" & $http.contentlen & " bytes")
      else:
        raiseOSError(OSErrorCode(-r))
    return false
  http.server.logFd(lvlWarn, int(http.fd), "handler bug: reply() before the whole request body was read (" &
                    $http.bodyReceived & "/" & $http.contentlen & ")")
  raise newException(HandlerBug, "reply before the whole request body was read")

proc close*(http: Http) =
  ## Close this connection — the HTTP counterpart of wsClose(ws). Safe to call
  ## Close this connection NOW — the HTTP counterpart of wsClose(ws). Intended
  ## for rejecting malformed/malicious requests without reading the body:
  ## shutdown(SHUT_RDWR) happens immediately (no fd is freed, so no fd-reuse
  ## race; the unread body is never read), and sessionFlow closes the conn when
  ## the handler returns (no keep-alive, no leftover-bytes notice). If you want
  ## a final response, reply() FIRST, then close() — reply() after close()
  ## fails (the write side is shut down).
  http.closeRequested = true
  discard posix.shutdown(http.fd, SHUT_RDWR)

proc replyRaw*(http: Http, code: int, body: string) {.flow.} =
  ## Bare one-shot response that needs NO memory slot (status line + Content-Length
  ## + Connection: close) — used for 429 when the pool is exhausted and no slot
  ## can be acquired. Marks the response started+finalized.
  var buf: array[replyRawBufSize, char]
  var hdr: Slot = Slot(p: cast[ptr UncheckedArray[char]](addr buf[0]), len: 0)
  hdr.writeStatusLine(code)
  hdr.putStr("Content-Length: ")
  hdr.putInt(body.len)
  hdr.putStr(shortdivider)
  hdr.putStr("Connection: close")
  hdr.putStr(longdivider)
  http.server.logFd(lvlNotice, int(http.fd), "replyRaw: HTTP " & $code & " " & reasonFor(code) & " body=" & snippet(body))
  sendToSocket(http.fd, hdr.p, hdr.len, intermediateflags)
  if body.len > 0:
    sendToSocket(http.fd, cast[ptr UncheckedArray[char]](unsafeAddr body[0]), body.len, lastflags)
  http.responseStarted = true
  http.responseFinalized = true

proc reply*(http: Http, data: string = "", final: bool = false) {.flow.} =
  ## Append `data` to the response (chunked transfer encoding) and send full slots
  ## as chunks. Only allowed after the whole request body was read. The first call
  ## emits the HTTP header (http.responsecode, default 200). final = true also sends
  ## the "0\r\n\r\n" terminator; if the request handler returns without final, the
  ## library sends it automatically (finishReply).
  let pool = http.server.memorypool
  let closeAfter = prepareBodyForReply(http)   # drains smallish bodies, skips+flags error replies
  stallMarkActive(http.server, http)   # send in-flight
  if not http.responseStarted:
    http.responseStarted = true
    pool.slots[http.slot].len = 0   # slot held the request; reuse it as the out-buffer
    var code = http.responsecode
    if code == 0:
      code = if data.len == 0: 204 else: 200
    var sp0 = pool.slots[http.slot]
    sp0.writeStatusLine(code)
    sp0.putStr("Transfer-Encoding: chunked")
    if closeAfter or http.closeRequested: sp0.putStr("Connection: close")
    sp0.putStr(longdivider)
    http.server.logFd(lvlDebug, int(http.fd), "reply: HTTP " & $code & " chunked, data=" & snippet(data))
    sendToSocket(http.fd, sp0.p, sp0.len, intermediateflags)
  var off = 0
  while off < data.len:
    # keep room for prefix (hex+CRLF) + trailing CRLF + terminator headroom
    let room = pool.slotcapacity - chunkDataOffset - 2 - 5 - pool.slots[http.slot].len
    if room <= 0:
      flushChunk(http, final = false)
      continue
    let k = min(room, data.len - off)
    copyMem(addr pool.slots[http.slot].p[chunkDataOffset + pool.slots[http.slot].len],
            unsafeAddr data[off], k)
    pool.slots[http.slot].len += k
    off += k
  if final:
    flushChunk(http, final = true)
    http.responseFinalized = true
    http.server.logFd(lvlDebug, int(http.fd), "reply final: response complete")
  stallMarkPassive(http.server, http)  # everything sent

proc setResponseHeaders*(http: Http, headers: openArray[tuple[name, value: string]]) {.flow.} =
  ## Optional, rare: send the response header block NOW — status line + the given
  ## headers + "Transfer-Encoding: chunked". Must be called before the first
  ## reply() and after the request body was fully read (same guard as reply).
  ## The block is built in the request slot and sent immediately (one extra
  ## send); nothing is stored on HttpObj, so no per-request reset or heap field.
  let pool = http.server.memorypool
  if http.responseStarted:
    raise newException(SocketError, "setResponseHeaders after reply() — response headers must precede the body")
  let closeAfter = prepareBodyForReply(http)
  var code = http.responsecode
  if code == 0: code = 200
  let sp = pool.slots[http.slot]
  var spv = sp
  spv.len = 0
  spv.writeStatusLine(code)
  for (name, value) in headers:
    if name.len == 0: raise newException(SocketError, "empty response header name")
    for c in name:
      if c == '\r' or c == '\n' or c == ':':
        raise newException(SocketError, "illegal char in response header name: " & name)
    for c in value:
      if c == '\r' or c == '\n':
        raise newException(SocketError, "illegal CR/LF in response header value: " & name)
    let nl = toLowerAscii(name)
    if nl == "content-length" or nl == "transfer-encoding":
      raise newException(SocketError, "response header managed by the library: " & name)
    if spv.len + name.len + value.len + 4 > pool.slotcapacity:
      raise newException(SocketError, "response headers too large for one slot")
    spv.putStr(name)
    spv.putStr(": ")
    spv.putStr(value)
    spv.putStr(shortdivider)
  spv.putStr("Transfer-Encoding: chunked")
  if closeAfter or http.closeRequested: spv.putStr("Connection: close")
  spv.putStr(longdivider)
  stallMarkActive(http.server, http)   # send in-flight
  sendToSocket(http.fd, spv.p, spv.len, intermediateflags)
  stallMarkPassive(http.server, http)  # sent
  pool.slots[http.slot].len = 0
  http.responseStarted = true

proc sendFileSyscall(outFd, inFd: cint, off: ptr Off, count: csize_t): int {.
    importc: "sendfile", header: "<sys/sendfile.h>".}

proc contentTypeFor*(path: string): string =
  ## minimal extension -> Content-Type map for file serving.
  ## .txt maps to exactly "text/plain" (no charset) — the plaintext contract of
  ## the-benchmarker/web-frameworks (web-frameworks-benchmark.netlify.app)
  ## requires Content-Type: text/plain with body "Hello, World!".
  case splitFile(path).ext.toLowerAscii
  of ".txt": "text/plain"
  of ".html", ".htm": "text/html; charset=utf-8"
  of ".json": "application/json"
  of ".css": "text/css"
  of ".js": "text/javascript"
  of ".png": "image/png"
  else: "application/octet-stream"

proc replyFile*(http: Http, path: string, offset = 0, finish = -1) {.flow.} =
  ## Send a file as the response body with Content-Length (no chunked framing),
  ## streamed via sendfile(2) — zero user-space copies, constant memory.
  ## Same guards as reply(): after the request body was fully read, and before
  ## any other response part. Missing file -> 404 text reply.
  ## offset > 0 = download resume (Range: bytes=<offset>-...): answers 206 with a
  ## Content-Range response header and streams from that offset.
  ## finish = inclusive last byte to send (Range: bytes=<offset>-<finish>);
  ## finish < 0 (default) or finish >= size means "to end of file".
  ## (stolen from stagecoach's streamBufferedFile; SIGPIPE is ignored server-wide)
  if http.responseStarted:
    http.server.logFd(lvlWarn, int(http.fd), "handler bug: replyFile() after the response already started")
    raise newException(SocketError, "replyFile after the response already started")
  let fd = posix.open(path.cstring, O_RDONLY)
  if fd < 0:
    http.server.logFd(lvlNotice, int(http.fd), "replyFile: not found: " & path & " -> 404")
    http.responsecode = 404
    reply(http, "not found", final = true)
    return
  var st: Stat
  if posix.fstat(fd, st) != 0:
    discard posix.close(fd)
    http.server.logFd(lvlWarn, int(http.fd), "replyFile: fstat failed on " & path & " -> 500")
    http.responsecode = 500
    reply(http, "stat failed", final = true)
    return
  let size = st.st_size
  let last = if finish >= 0 and finish < size - 1: finish else: size - 1
  if offset > 0 and (offset >= size or offset > last):
    discard posix.close(fd)
    http.server.logFd(lvlNotice, int(http.fd), "replyFile: range " & $offset & "-" & $finish &
                      " not satisfiable for size " & $size & " -> 416")
    http.responsecode = 416
    setResponseHeaders(http, [("Content-Range", "bytes */" & $size)])
    reply(http, "range not satisfiable", final = true)
    return
  var code = http.responsecode
  if code == 0: code = if offset > 0: 206 else: 200
  http.server.logFd(lvlDebug, int(http.fd), "replyFile " & path & " bytes " &
                  $offset & "-" & $last & "/" & $size & " -> " & $code)
  let closeAfter = prepareBodyForReply(http)   # after the 404/416 fallbacks, which reply() with an error code
  var hdr = version & $code & " " & reasonFor(code) & shortdivider
  if offset > 0 and offset < size:
    hdr.add "Content-Range: bytes " & $offset & "-" & $last & "/" & $size & shortdivider
    hdr.add "Content-Length: " & $(last - offset + 1) & longdivider
  else:
    hdr.add "Content-Length: " & $size & longdivider
  hdr.add "Content-Type: " & contentTypeFor(path) & longdivider
  if closeAfter or http.closeRequested: hdr.add "Connection: close" & longdivider
  stallMarkActive(http.server, http)   # send in-flight
  sendToSocket(http.fd, cast[ptr UncheckedArray[char]](addr hdr[0]), hdr.len, intermediateflags)
  http.responseStarted = true
  var off = Off(offset)
  while off <= last:
    let sent = sendFileSyscall(cint(http.fd), fd, addr off,
                               min(last - off + 1, sendfileChunkMax).csize_t)
    if sent > 0:
      http.server.logFd(lvlTRACE, int(http.fd), "sendfile sent=" & $sent & " off=" & $off)
      stallTouch(http.server, http)
      continue
    if sent == 0: break
    if wouldBlock(): waitWritable(int(http.fd))
    else:
      let e = osLastError()
      discard posix.close(fd)
      raiseOSError(e)
  discard posix.close(fd)
  http.responseFinalized = true
  stallMarkPassive(http.server, http)  # everything sent

proc closeLinger*(s: TcpStream, maxDrain = maxDrainBytes) {.flow.} =
  ## Closing with unread request bytes makes the kernel send RST, which can
  ## destroy an in-flight response. Half-close, drain what has already arrived
  ## (bounded, never parks), then close. (stolen from stagecoach's lingeringClose)
  discard posix.shutdown(s.fd, SHUT_WR)
  var scratch: array[drainScratchSize, char]
  var drained = 0
  while drained < maxDrain:
    let r = posix.recv(s.fd, addr scratch[0], scratch.len.cint, MSG_DONTWAIT)
    if r <= 0: break
    drained += r
  s.close()

proc finishReply*(http: Http) {.flow.} =
  ## Called by the session after the request handler returns: if a response was
  ## started but not finalized, send the finish chunk; if nothing was sent at
  ## all, send a bare header + empty finish chunk so the client gets an answer.
  if not http.responseStarted:
    http.server.logFd(lvlTRACE, int(http.fd), "finishReply: bare empty response")
    reply(http, "", final = true)
  elif not http.responseFinalized:
    http.server.logFd(lvlTRACE, int(http.fd), "finishReply: sending terminator chunk")
    stallMarkActive(http.server, http)   # send in-flight
    flushChunk(http, final = true)
    stallMarkPassive(http.server, http)  # sent
    http.responseFinalized = true


#[
proc readRequest*(http: Http) {.flow.} =
  let pool = http.server.memorypool
  
  var state: ReadState = rsParsingMethod
  var headerEnd: int = -1
  var firstLineEnd: int = -1
  var contentLength: int = 0
  var remaining: int = 0
  var backoffMs = INITIAL_BACKOFF_MS
  var mStart, mLen, pStart, pLen = 0
  var currentLen = 0
  
  try:
    while true: 
      if currentLen >= pool.slotcapacity:
        raise newException(SocketError,  "Buffer overflow: request too large")
      
      let toRead = case state
        of rsParsingMethod, rsReadingHeaders: pool.slotcapacity - currentLen
        of rsReadingBody: remaining
      if toRead == 0: break

      # ring recv parks the flow on the CQE — no readiness wait, no backoff dance;
      # stalled sockets are reaped by the per-server stall reaper
      let r = ringRecv(int(http.fd), unsafeAddr pool.slots[http.slot].p[currentLen], toRead)

      if r > 0:
        currentLen += r
        case state
        of rsParsingMethod:
          firstLineEnd = findFirstLineEnd(pool, http.slot, currentLen)
          if firstLineEnd == -1: continue
          let rl = parseRequestLine(pool, http.slot, firstLineEnd)
          mStart = rl.mStart; mLen = rl.mLen
          pStart = rl.pStart; pLen = rl.pLen
          if not hasRequestBody(pool.slots[http.slot].p, mStart, mLen):
            state = rsReadingHeaders
            headerEnd = findHeaderEnd(pool, http.slot, currentLen - r, currentLen)
            if headerEnd >= 0:
              state = rsReadingBody
              contentLength = 0
              remaining = 0
              break
        of rsReadingHeaders:
          headerEnd = findHeaderEnd(pool, http.slot, currentLen - r, currentLen)
          if headerEnd == -1: continue
          if not hasRequestBody(pool.slots[http.slot].p, mStart, mLen):
            contentLength = 0
            remaining = 0
            break
          else:
            contentLength = parseContentLength(pool, http.slot, headerEnd)
            if contentLength > pool.slotcapacity - currentLen:
              raise newException(SocketError, "detected larger content-length header value than remaining buffer size")    
            if contentLength > 0:
              state = rsReadingBody
              let bodycount = currentLen - headerEnd
              remaining = contentLength - bodycount   
              if remaining <= 0: break
            else: break
        of rsReadingBody:
          remaining -= r
          if remaining <= 0: break
      elif r == 0:
        raise newException(SocketError, "Connection closed by peer")
      else:
        raiseOSError(OSErrorCode(-r))

    pool.slots[http.slot].len = currentLen
    http.headerEnd = headerEnd
    http.methodStart = mStart
    http.methodLen = mLen
    http.pathStart = pStart
    http.pathLen = pLen
  except:
    raise  # buffer release is the caller's job (socketSession finally)
]#

# ---------------------------------------------------------------------------
# split of readRequest into header + body phases (readRequest above is kept intact)
# ---------------------------------------------------------------------------

proc readHeader*(http: Http): bool {.flow.} =
  ## Reads from the socket until the whole request header (request line + headers,
  ## terminated by "\r\n\r\n") is in `http.slot`. Any body bytes that arrived in the
  ## same TCP segment stay in the slot, right after the header.
  ## On success fills http.headerEnd/method*/path* and returns true;
  ## returns false on a clean connection close, raises SocketError otherwise.
  let pool = http.server.memorypool
  var currentLen = 0
  var headerEnd = -1
  var mStart, mLen, pStart, pLen = 0
  while headerEnd < 0:
    if currentLen >= pool.slotcapacity:
      http.server.logFd(lvlWarn, int(http.fd), "closing: header exceeds " & $pool.slotcapacity &
                        " bytes without terminator — malformed or oversized request")
      raise newException(SocketError, "Buffer overflow: request too large")
    let r = ringRecv(int(http.fd), unsafeAddr pool.slots[http.slot].p[currentLen],
                      pool.slotcapacity - currentLen)
    http.server.logFd(lvlTRACE, int(http.fd), "header recv r=" & $r & " total=" & $(currentLen + max(r, 0)))
    if r > 0:
      let chunkStart = currentLen
      currentLen += r
      stallTouch(http.server, http)
      if chunkStart == 0:
        stallMarkActive(http.server, http)  # first byte: request now in-flight
        let firstLineEnd = findFirstLineEnd(pool, http.slot, currentLen)
        if firstLineEnd == -1: continue
        let rl = parseRequestLine(pool, http.slot, firstLineEnd)
        mStart = rl.mStart; mLen = rl.mLen
        pStart = rl.pStart; pLen = rl.pLen
        http.server.logFd(lvlDebug, int(http.fd), "request: " &
                        spanSnippet(pool.slots[http.slot].p, firstLineEnd))
      headerEnd = findHeaderEnd(pool, http.slot, chunkStart, currentLen)
    elif r == 0:
      return false                        # peer closed before a full header
    else:
      raiseOSError(OSErrorCode(-r))
  pool.slots[http.slot].len = currentLen    # header + any body bytes already read
  http.server.logFd(lvlTRACE, int(http.fd), "header complete, " & $currentLen & " bytes, headerEnd=" & $headerEnd)
  http.headerEnd = headerEnd
  if hasRequestBody(pool.slots[http.slot].p, mStart, mLen):
    http.contentlen = parseContentLength(pool, http.slot, headerEnd)
  else:
    http.contentlen = 0
  if http.contentlen == 0:
    stallMarkPassive(http.server, http)  # no body: request fully received
  http.methodStart = mStart
  http.methodLen = mLen
  http.pathStart = pStart
  http.pathLen = pLen
  result = true

proc isBodyComplete*(http: Http): bool {.inline.} =
  ## true once the whole request body was received (bodyReceived == contentlen)
  http.bodyReceived >= http.contentlen

proc getBody*(http: Http): tuple[body: Span, ok: bool] {.flow.} =
  ## Whole request body as ONE zero-copy span whenever it FITS in the request
  ## slot (header + body <= slotcapacity). Receives (may park) until the whole
  ## body has arrived — so it must be called from a {.flow.} handler.
  ##   ok = true  → `body` is the whole body (slot behind the header), marked
  ##                complete, so reply() is allowed immediately.
  ##   ok = false → body is longer than one slot; use the foreachBodyPart loop
  ##                instead (its first readBodySpan picks up exactly where this
  ##                left off). Never receives on this path.
  ## Raises SocketError if the peer closes mid-body.
  let pool = http.server.memorypool
  if http.contentlen == 0:
    return (Span(p: nil, len: 0), true)
  if http.contentlen > pool.slotcapacity - http.headerEnd:
    return (Span(p: nil, len: 0), false)   # cannot fit behind the header
  let b = pool.slots[http.slot].p
  # body bytes that already arrived with the header count toward the total
  let buffered = pool.slots[http.slot].len - http.headerEnd
  if buffered > 0:
    http.bodyReceived = min(buffered, http.contentlen)
  while http.bodyReceived < http.contentlen:
    let off = http.headerEnd + http.bodyReceived
    let toRead = min(http.contentlen - http.bodyReceived, pool.slotcapacity - off)
    let r = ringRecv(int(http.fd), unsafeAddr b[off], toRead)
    if r > 0:
      http.bodyReceived += r
      stallTouch(http.server, http)
    elif r == 0:
      raise newException(SocketError, "peer closed mid-body: " & $http.bodyReceived &
                         "/" & $http.contentlen & " bytes")
    else:
      raiseOSError(OSErrorCode(-r))
  stallMarkPassive(http.server, http)   # body complete: request fully received
  (Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr b[http.headerEnd])),
        len: http.contentlen), true)

template foreachBodyPart*(http: Http, part: untyped, body: untyped) =
  ## Streaming body read, iterator-style. A template (not a real iterator) on
  ## purpose: it expands to a plain while loop inside the calling {.flow.} proc,
  ## so the park inside readBodySpan interleaves correctly — a real iterator
  ## would go through the flow transform's snapshot path and corrupt the frame
  ## on suspension. `part` is the caller's identifier for the current Span
  ## (valid only until the next iteration — copy with $ if needed later).
  ## Raises SocketError if the peer closes mid-body; sessionFlow logs it and
  ## closes the connection, so handlers don't need to check isBodyComplete.
  while true:
    let part = readBodySpan(http)
    if part.len == 0:
      if not isBodyComplete(http):
        raise newException(SocketError, "incomplete body: " & $http.bodyReceived &
                           "/" & $http.contentlen & " bytes")
      break
    body

proc readBodySpan*(http: Http): Span {.flow.} =
  ## One step of request-body reading, for a plain `while true` loop inside a
  ## {.flow.} proc (typically the requestReader spliced in by startBaseServer).
  ## NOTE: each recv overwrites the span from p[0] — views returned by earlier
  ## calls, and any getHeaderData result, are INVALID after the next call.
  ## Copy them ($/spanStr) before reading on if you need them later.
  ##   while true:
  ##     let s = readBodySpan(http)
  ##     if s.len == 0: break
  ##     ...consume s.p[0 ..< s.len]...   (may itself suspend, e.g. slow output device)
  ## First call returns whatever body bytes are already buffered in the slot
  ## behind the header; later calls do one recv into the slot. Returns a Span
  ## with n == 0 when the body is complete (bodyReceived == contentlen) or the
  ## peer closed. Raises SocketError on oversize Content-Length.
  let pool = http.server.memorypool
  if http.bodyReceived >= http.contentlen:
    stallMarkPassive(http.server, http)  # body complete: request fully received
    return Span(p: nil, len: 0)
  # no content-length cap: the body is streamed slot-by-slot, so arbitrarily
  # large uploads are fine — only the header must fit in the one slot
  let b = pool.slots[http.slot].p
  if http.bodyReceived == 0:
    let buffered = pool.slots[http.slot].len - http.headerEnd  # body bytes already in the slot
    if buffered > 0:
      let n = min(buffered, http.contentlen)
      http.bodyReceived = n
      return Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr b[http.headerEnd])), len: n)
  while http.bodyReceived < http.contentlen:
    let toRead = min(pool.slotcapacity, http.contentlen - http.bodyReceived)
    let r = ringRecv(int(http.fd), unsafeAddr pool.slots[http.slot].p[0], toRead)
    http.server.logFd(lvlTRACE, int(http.fd), "body recv r=" & $r & " received=" & $(http.bodyReceived + max(r, 0)) & "/" & $http.contentlen)
    if r > 0:
      http.bodyReceived += r
      pool.slots[http.slot].len = r
      http.server.logFd(lvlDebug, int(http.fd), "body chunk n=" & $r & " " &
                      spanSnippet(pool.slots[http.slot].p, r))
      stallTouch(http.server, http)
      return Span(p: pool.slots[http.slot].p, len: r)
    elif r == 0:
      return Span(p: nil, len: 0)           # peer closed
    else:
      raiseOSError(OSErrorCode(-r))
  stallMarkPassive(http.server, http)     # body complete
  return Span(p: nil, len: 0)

proc uploadFile*(http: Http, dir, name: string, maxSize = -1): int {.flow.} =
  ## Store the request body as `dir/name`, streamed slot by slot (no whole-file
  ## buffering). Returns the number of bytes stored. `name` is sanitized —
  ## anything that could escape `dir` (empty, ".", "..", containing '/' or
  ## "..") raises SocketError. maxSize >= 0: if the body exceeds it, a 413 with
  ## Connection: close is sent (replyRaw — no slot needed, body not drained),
  ## then SocketError is raised; sessionFlow's closeLinger does the safe close
  ## (SHUT_WR, bounded drain, close) so the 413 is not RST-killed. Also raises
  ## SocketError on a mid-body peer close (via foreachBodyPart). The caller
  ## replies on success (e.g. "stored N bytes").
  if name.len == 0 or name == "." or name == ".." or '/' in name or ".." in name:
    raise newException(SocketError, "bad filename")
  createDir(dir)
  let fd = posix.open((dir / name).cstring, O_WRONLY or O_CREAT or O_TRUNC, 0o644)
  if fd < 0: raise newException(SocketError, "cannot open file")
  try:
    foreachBodyPart(http, part):
      if maxSize >= 0 and result + part.len > maxSize:
        replyRaw(http, 413, "upload exceeds maxSize " & $maxSize & "\n")
        raise newException(SocketError, "upload exceeds maxSize " & $maxSize)
      var off = 0
      while off < part.len:
        let w = posix.pwrite(fd, addr part.p[off], part.len - off, Off(result))
        if w <= 0: break
        off += w
      result += part.len
  finally:
    discard posix.close(fd)

proc readBodyAppend*(http: Http): Span {.flow.} =
  ## One-slot model: like readBodySpan, but body bytes are APPENDED
  ## after the header in the same slot (recv into p[headerEnd + bodyReceived]),
  ## so the parsed header and all request views stay valid for the whole request.
  ## The declared Content-Length must fit in the slot behind the header — raises
  ## SocketError on oversize (caller replies 413 and closes).
  ## Returns len == 0 when the body is complete
  ## (bodyReceived == contentlen) or the peer closed mid-body.
  let pool = http.server.memorypool
  if http.bodyReceived >= http.contentlen:
    stallMarkPassive(http.server, http)  # body complete: request fully received
    return Span(p: nil, len: 0)
  let room = pool.slotcapacity - http.headerEnd   # slot space behind the header
  if http.contentlen > room:
    raise newException(SocketError, "content-length " & $http.contentlen &
      " exceeds slot room behind header (" & $room & ") — too large for one slot")
  let b = pool.slots[http.slot].p
  if http.bodyReceived == 0:
    let buffered = pool.slots[http.slot].len - http.headerEnd  # body bytes already in the slot
    if buffered > 0:
      let n = min(buffered, http.contentlen)
      http.bodyReceived = n
      return Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr b[http.headerEnd])), len: n)
  while http.bodyReceived < http.contentlen:
    let dest = http.headerEnd + http.bodyReceived
    let toRead = min(room - http.bodyReceived, http.contentlen - http.bodyReceived)
    let r = ringRecv(int(http.fd), unsafeAddr b[dest], toRead)
    http.server.logFd(lvlTRACE, int(http.fd), "body-append recv r=" & $r & " received=" &
                      $(http.bodyReceived + max(r, 0)) & "/" & $http.contentlen)
    if r > 0:
      http.bodyReceived += r
      pool.slots[http.slot].len = http.headerEnd + http.bodyReceived  # total bytes in slot
      stallTouch(http.server, http)
      return Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr b[dest])), len: r)
    elif r == 0:
      return Span(p: nil, len: 0)           # peer closed mid-body
    else:
      raiseOSError(OSErrorCode(-r))
  stallMarkPassive(http.server, http)     # body complete
  return Span(p: nil, len: 0)

proc getMethod*(http: Http): Span =
  ## Request method as a view into the request span (e.g. "GET", "POST").
  ## Like getHeaderData: valid until the next readBodySpan recv — copy with $ if needed.
  let sp = http.server.memorypool.slots[http.slot]
  if http.methodLen <= 0: return Span(p: nil, len: 0)
  Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr sp.p[0]) + http.methodStart.uint),
       len: http.methodLen)

proc getPath*(http: Http): Span =
  ## Request path (incl. query string) as a view into the request span.
  ## Same lifetime rule as getHeaderData / getMethod.
  let sp = http.server.memorypool.slots[http.slot]
  if http.pathLen <= 0: return Span(p: nil, len: 0)
  Span(p: cast[ptr UncheckedArray[char]](cast[uint](addr sp.p[0]) + http.pathStart.uint),
       len: http.pathLen)

proc isPath*(http: Http, p: string): bool =
  ## Exact path compare, no string copy (stagehttp's isUri equivalent).
  if http.pathLen != p.len: return false
  let sp = http.server.memorypool.slots[http.slot]
  for i in 0 ..< p.len:
    if sp.p[http.pathStart + i] != p[i]: return false
  true

proc startsPath*(http: Http, prefix: string): bool =
  ## Copy-free prefix compare on the path (stagehttp's startsUri equivalent).
  if http.pathLen < prefix.len: return false
  let sp = http.server.memorypool.slots[http.slot]
  for i in 0 ..< prefix.len:
    if sp.p[http.pathStart + i] != prefix[i]: return false
  true

proc isMethod*(http: Http, m: string): bool =
  ## Copy-free method compare (like stagehttp's isMethod).
  if http.methodLen != m.len: return false
  let sp = http.server.memorypool.slots[http.slot]
  for i in 0 ..< m.len:
    if sp.p[http.methodStart + i] != m[i]: return false
  true

proc getQueryParam*(http: Http, name: string): Span =
  ## raw (not url-decoded) value of query parameter `name` from the path's query
  ## string; empty Span if absent. stagehttp's queryParam equivalent.
  ## Same lifetime rule: view into the request span, read before the body loop.
  let sp = http.server.memorypool.slots[http.slot]
  let base = cast[uint](addr sp.p[0])
  let pathEnd = http.pathStart + http.pathLen
  var qs = -1
  for i in http.pathStart ..< pathEnd:
    if sp.p[i] == '?': qs = i + 1; break
  if qs < 0: return Span(p: nil, len: 0)
  var i = qs
  while i < pathEnd:
    var j = i
    while j < pathEnd and sp.p[j] != '&': inc j
    var e = i
    while e < j and sp.p[e] != '=': inc e
    if e - i == name.len and
       (name.len == 0 or equalMem(addr sp.p[i], unsafeAddr name[0], name.len)):
      if e < j:
        return Span(p: cast[ptr UncheckedArray[char]](base + (e + 1).uint), len: j - e - 1)
      else: return Span(p: nil, len: 0)
    i = j + 1
  Span(p: nil, len: 0)

proc headerNameEq(b: ptr UncheckedArray[char], start: int, name: string): bool {.inline.} =
  for i in 0 ..< name.len:
    if toLowerAscii(b[start + i]) != toLowerAscii(name[i]): return false
  true

proc getHeaderData*(http: Http, name: string): Span =
  ## Case-insensitive lookup of a request header (e.g. getHeaderData(http, "Host")).
  ## Returns a VIEW into the request span; n == 0 means "not present".
  ## The view is only valid until the next readBodySpan recv — deal with headers
  ## BEFORE reading the body, or copy the value first: let v = $getHeaderData(...)
  let pool = http.server.memorypool
  let b = pool.slots[http.slot].p
  let base = cast[uint](addr b[0])
  let hEnd = http.headerEnd
  if hEnd <= 0: return Span(p: nil, len: 0)
  let nl = memchr(cast[pointer](base), '\n'.cint, hEnd.csize_t)
  if nl == nil: return Span(p: nil, len: 0)
  var pos = int(cast[uint](nl) - base) + 1   # skip the request line
  while pos < hEnd:
    let le = memchr(cast[pointer](base + pos.uint), '\n'.cint, (hEnd - pos).csize_t)
    if le == nil: break
    let lineEnd = int(cast[uint](le) - base)          # index of '\n'
    let colon = memchr(cast[pointer](base + pos.uint), ':'.cint, (lineEnd - pos).csize_t)
    if colon != nil:
      let c = int(cast[uint](colon) - base)
      if c - pos == name.len and headerNameEq(b, pos, name):
        var v = c + 1
        while v < lineEnd and (b[v] == ' ' or b[v] == '\t'): inc v
        var vEnd = lineEnd
        while vEnd > v and (b[vEnd - 1] == '\r' or b[vEnd - 1] == ' ' or b[vEnd - 1] == '\t'):
          dec vEnd
        return Span(p: cast[ptr UncheckedArray[char]](base + v.uint), len: vEnd - v)
    pos = lineEnd + 1
  return Span(p: nil, len: 0)

