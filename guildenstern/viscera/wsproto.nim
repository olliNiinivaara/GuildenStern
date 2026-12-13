## wsproto.nim — WebSocket protocol layer (RFC 6455), pure logic, no I/O.
##
## Standalone module for wsserver.nim: frame parsing/serialization,
## the fragmentation/control-frame state machine, close-code validation, and
## the opening-handshake key math. Stolen (and cleaned) from the vendored
## references, all of which implement the same RFC:
##   - hashi/hashi/src/hashi/ws/frame.nim      — parseFrame / frameHeader /
##     serializeFrame / unmask (word-at-a-time)
##   - hashi/hashi/src/hashi/ws/protocol.nim   — WsState / handleFrame /
##     WsAction / close-code validation / UTF-8 rule
##   - hashi/hashi/src/hashi/ws/handshake.nim  — acceptKey (std/sha1+base64)
##   - nim-websock/websock/frame.nim           — mask bit / mask key placement
##     in the serialized header (client-mode frames)
##   - guildenstern wsserver.nim        — 64-bit length bswap encoding
##
## Only std imports; no stagelane, no server types — unit-testable as-is.
## Memory: everything works on caller buffers; parseFrame copies the payload
## out of the inbound buffer into `frame.payload` (the one allocation a frame
## costs — in wsserver the assembled message is bounded by the
## connection's memory slot instead, see wsdesign.md).

import std/[base64, unicode, random, times]
import sha1  ## vendored copy of std/sha1 (std/sha1 is deprecated in Nim 2.4;
            ## checksums pkg not installed) — provides Sha1State/update/finalize

type
  WsOpcode* = enum
    opContinuation = 0x0
    opText = 0x1
    opBinary = 0x2
    opClose = 0x8
    opPing = 0x9
    opPong = 0xA

  WsParseStatus* = enum
    psError       ## protocol violation — close the connection
    psIncomplete  ## need more bytes
    psOk          ## frame parsed, `consumed` bytes used

  WsFrame* = object
    fin*: bool
    opcode*: WsOpcode
    masked*: bool
    payload*: string   ## unmasked

const
  MaxWsPayload* = 64 * 1024 * 1024
    ## largest accepted single-frame payload (DoS guard; the 64-bit length is
    ## attacker-controlled and validated before any allocation)
  MaxWsMessage* = 64 * 1024 * 1024
    ## largest accepted assembled (fragmented) message
  WsGuid* = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  ## RFC 6455 §1.3

# ---------------------------------------------------------------------------
# Handshake key math (hashi ws/handshake.nim, std/sha1 instead of local sha)
# ---------------------------------------------------------------------------

proc wsAcceptKey*(key: string): string =
  ## `Sec-WebSocket-Accept` for a `Sec-WebSocket-Key` (RFC 6455 §4.2.2).
  var ctx = newSha1State()
  ctx.update(key)
  ctx.update(WsGuid)
  result = encode(ctx.finalize())

proc wsClientKey*(): string =
  ## a fresh `Sec-WebSocket-Key`: base64 of 16 random bytes (RFC 6455 §4.1)
  var raw: array[16, byte]
  for i in 0 ..< raw.len: raw[i] = byte(rand(255))
  result = encode(raw)

proc wsHandshakeResponse*(key: string): string =
  ## the server's `101 Switching Protocols` reply for a valid upgrade request
  "HTTP/1.1 101 Switching Protocols\r\n" &
  "Upgrade: websocket\r\n" &
  "Connection: Upgrade\r\n" &
  "Sec-WebSocket-Accept: " & wsAcceptKey(key) & "\r\n\r\n"

proc wsHandshakeRequest*(key, path, host: string): string =
  ## the client's opening GET (client mode)
  "GET " & path & " HTTP/1.1\r\n" &
  "Host: " & host & "\r\n" &
  "Upgrade: websocket\r\n" &
  "Connection: Upgrade\r\n" &
  "Sec-WebSocket-Key: " & key & "\r\n" &
  "Sec-WebSocket-Version: 13\r\n\r\n"

# ---------------------------------------------------------------------------
# Masking (hashi frame.nim unmask; nim-websock frame.nim for the wire format)
# ---------------------------------------------------------------------------

proc unmaskBuf*(buf: pointer; n: int; key: array[4, int]) =
  ## XOR `n` bytes at `buf` with the repeating 4-byte mask, a word at a time
  ## where the buffer is 8-aligned, ends per byte.
  let p = cast[ptr UncheckedArray[char]](buf)
  var i = 0
  when not defined(bigEndian):
    if n >= 16 and (cast[uint](p) and 7'u) == 0'u:
      let m32 = uint32(key[0]) or (uint32(key[1]) shl 8) or
                (uint32(key[2]) shl 16) or (uint32(key[3]) shl 24)
      let m64 = uint64(m32) or (uint64(m32) shl 32)
      let words = cast[ptr UncheckedArray[uint64]](p)
      let nw = n div 8
      var w = 0
      while w < nw:
        words[w] = words[w] xor m64
        inc w
      i = nw * 8
  while i < n:
    p[i] = char(uint8(p[i]).int xor key[i and 3])
    inc i

proc maskPayload*(payload: string; key: array[4, char]): string =
  ## masked copy of a payload for a client→server frame
  ## (explicit copy: `result = payload` would alias a read-only literal under ARC)
  if payload.len == 0: return ""
  result = newString(payload.len)
  copyMem(addr result[0], unsafeAddr payload[0], payload.len)
  var k: array[4, int]
  for i in 0 ..< 4: k[i] = uint8(key[i]).int
  unmaskBuf(addr result[0], payload.len, k)

proc newMaskKey*(): array[4, char] =
  ## fresh 4-byte frame mask key. guildenstern's generateMaskkey() uses
  ## epochTime microseconds alone (predictable); we mix that with rand().
  let t = int(epochTime() * 1_000_000)
  for i in 0 ..< 4:
    result[i] = char(((t shr (i * 8)) and 255) xor rand(255))

# ---------------------------------------------------------------------------
# Frame parsing (hashi ws/frame.nim parseFrame, verbatim logic)
# ---------------------------------------------------------------------------

proc isValidOpcode(o: int): bool =
  case o
  of 0x0, 0x1, 0x2, 0x8, 0x9, 0xA: result = true
  else: result = false

proc opcodeOf(o: int): WsOpcode =
  case o
  of 0x1: result = opText
  of 0x2: result = opBinary
  of 0x8: result = opClose
  of 0x9: result = opPing
  of 0xA: result = opPong
  else: result = opContinuation

proc byteAt(data: string; i: int): int = uint8(data[i]).int

proc parseFrame*(data: string; start: int; frame: var WsFrame;
                 maxPayload = MaxWsPayload): (WsParseStatus, int) =
  ## Parse one frame from `data[start ..]`. Returns `(psOk, consumed)` with
  ## `frame` filled and `consumed` total bytes; `(psIncomplete, 0)` if more
  ## bytes are needed; `(psError, 0)` on a protocol violation (reserved bits,
  ## reserved opcode, fragmented/oversized control frame).
  let avail = data.len - start
  if avail < 2:
    return (psIncomplete, 0)
  let b0 = byteAt(data, start)
  let b1 = byteAt(data, start + 1)
  let fin = (b0 and 0x80) != 0
  let rsv = b0 and 0x70
  let opc = b0 and 0x0F
  let masked = (b1 and 0x80) != 0
  let len7 = b1 and 0x7F
  if rsv != 0:
    return (psError, 0)                          # RSV1-3 must be 0 (no ext)
  if not isValidOpcode(opc):
    return (psError, 0)                          # reserved opcode
  let isControl = opc >= 0x8
  if isControl and (not fin):
    return (psError, 0)                          # control frames can't fragment

  var headerLen = 2
  var payloadLen = 0
  if len7 < 126:
    payloadLen = len7
  elif len7 == 126:
    if avail < 4:
      return (psIncomplete, 0)
    payloadLen = (byteAt(data, start+2) shl 8) or byteAt(data, start+3)
    headerLen = 4
  else:                                          # len7 == 127, 64-bit length
    if avail < 10:
      return (psIncomplete, 0)
    var L = 0
    var k = 0
    while k < 8:
      L = (L shl 8) or byteAt(data, start+2+k)
      k = k + 1
    payloadLen = L
    headerLen = 10
  if isControl and payloadLen > 125:
    return (psError, 0)                          # control payload ≤ 125
  if payloadLen < 0 or payloadLen > maxPayload:
    return (psError, 0)                          # overflow / oversized (DoS guard)

  var maskKey = default(array[4, int])
  if masked:
    if avail < headerLen + 4:
      return (psIncomplete, 0)
    var k = 0
    while k < 4:
      maskKey[k] = byteAt(data, start + headerLen + k)
      k = k + 1
    headerLen = headerLen + 4

  let total = headerLen + payloadLen
  if avail < total:
    return (psIncomplete, 0)

  frame.fin = fin
  frame.opcode = opcodeOf(opc)
  frame.masked = masked
  frame.payload = ""
  if payloadLen > 0:
    result = (psOk, total)
    frame.payload = newString(payloadLen)
    copyMem(addr frame.payload[0], addr data[start + headerLen], payloadLen)
    if masked: unmaskBuf(addr frame.payload[0], payloadLen, maskKey)
    return
  result = (psOk, total)

# ---------------------------------------------------------------------------
# Frame serialization (hashi frameHeader/serializeFrame + nim-websock masking)
# ---------------------------------------------------------------------------

proc frameHeader*(opcode: WsOpcode; payloadLen: int; fin = true;
                  maskKey: array[4, char] = default(array[4, char]);
                  masked = false): string =
  ## Wire header (≤14 bytes). Server→client: unmasked. Client→server:
  ## pass `masked = true` and a fresh `maskKey` (RFC 6455 §5.1/§5.3).
  result = newStringOfCap(14)
  var b0 = ord(opcode)
  if fin: b0 = b0 or 0x80
  result.add char(b0)
  let n = payloadLen
  var b1 = 0
  if n < 126:
    b1 = n
  elif n <= 0xFFFF:
    b1 = 126
  else:
    b1 = 127
  if masked: b1 = b1 or 0x80
  result.add char(b1)
  if n >= 126 and n <= 0xFFFF:
    result.add char((n shr 8) and 0xFF)
    result.add char(n and 0xFF)
  elif n > 0xFFFF:
    var k = 7
    while k >= 0:
      result.add char((n shr (k * 8)) and 0xFF)
      k = k - 1
  if masked:
    for i in 0 ..< 4: result.add maskKey[i]

proc serializeFrame*(opcode: WsOpcode; payload: string; fin = true;
                     maskKey: array[4, char] = default(array[4, char]);
                     masked = false): string =
  ## Encode one frame. Server mode: `masked = false` (default).
  ## Client mode: `masked = true` + fresh `maskKey` — payload is masked in
  ## the result and the key goes into the header.
  result = frameHeader(opcode, payload.len, fin, maskKey, masked)
  if masked and payload.len > 0:
    result.add maskPayload(payload, maskKey)
  else:
    result.add payload

# ---------------------------------------------------------------------------
# Protocol state machine (hashi ws/protocol.nim, verbatim logic)
# ---------------------------------------------------------------------------

type
  WsState* = object
    inMessage*: bool       ## a fragmented data message is in progress
    msgIsText*: bool       ## that message is text (needs UTF-8 validation)
    buf*: string           ## assembled fragment payload

  WsActionKind* = enum
    waNone                 ## nothing to send
    waPong                 ## reply pong with `payload`
    waMessage              ## a complete data message (`opcode`,`payload`)
    waClose                ## close with `closeCode` (+ optional `payload`)

  WsAction* = object
    kind*: WsActionKind
    opcode*: WsOpcode       ## message type for waMessage
    payload*: string        ## pong payload / message data / close reason
    closeCode*: int         ## for waClose

proc isValidUtf8*(s: string): bool =
  ## RFC 3629 validation (rejects overlongs, surrogates, > U+10FFFF).
  validateUtf8(s) < 0

proc validCloseCode(code: int): bool =
  if code >= 3000 and code <= 4999: return true   # registered/private use
  case code
  of 1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011:
    result = true
  else:
    result = false                                # 1004/1005/1006/1015/etc.

proc closeAction(code: int; reason = ""): WsAction =
  WsAction(kind: waClose, closeCode: code, payload: reason)

proc handleClose(f: WsFrame): WsAction =
  ## Validate a CLOSE frame and produce the close to echo (§5.5.1, §7.4).
  let n = f.payload.len
  if n == 0:
    return closeAction(1000)
  if n == 1:
    return closeAction(1002)                      # 1-byte payload is illegal
  let code = (uint8(f.payload[0]).int shl 8) or uint8(f.payload[1]).int
  if not validCloseCode(code):
    return closeAction(1002)
  var reason = ""
  var i = 2
  while i < n:
    reason.add f.payload[i]
    i = i + 1
  if not isValidUtf8(reason):
    return closeAction(1007)
  result = closeAction(1000)

proc assembledLen*(st: WsState): int =
  st.buf.len

proc handleFrame*(st: var WsState; f: WsFrame; maxMessage = MaxWsMessage;
                  maskedRequired = true): WsAction =
  ## Advance the protocol state with one parsed frame, returning the action.
  ## `maskedRequired`: server mode expects masked client frames (RFC 6455
  ## §5.1); client mode (maskedRequired = false) expects UNMASKED server
  ## frames — wrong mask state ⇒ 1002 either way.
  if f.masked != maskedRequired:
    return closeAction(1002)

  case f.opcode
  of opClose:
    result = handleClose(f)
  of opPing:
    result = WsAction(kind: waPong, payload: f.payload)
  of opPong:
    result = WsAction(kind: waNone, payload: "")
  of opText, opBinary:
    if st.inMessage:
      return closeAction(1002)                     # data frame mid-message
    if f.fin:
      if f.opcode == opText and not isValidUtf8(f.payload):
        return closeAction(1007)
      result = WsAction(kind: waMessage, opcode: f.opcode, payload: f.payload)
    else:
      st.inMessage = true
      st.msgIsText = f.opcode == opText
      st.buf = f.payload
      result = WsAction(kind: waNone, payload: "")
  of opContinuation:
    if not st.inMessage:
      return closeAction(1002)                     # continuation with no message
    if st.buf.len + f.payload.len > maxMessage:    # bound the assembled message
      st.buf = ""
      st.inMessage = false
      return closeAction(1009)                     # message too big
    st.buf.add f.payload
    if f.fin:
      let isText = st.msgIsText
      st.inMessage = false
      st.msgIsText = false
      if isText and not isValidUtf8(st.buf):
        st.buf = ""
        return closeAction(1007)
      let op = if isText: opText else: opBinary
      result = WsAction(kind: waMessage, opcode: op, payload: st.buf)
      st.buf = ""
    else:
      result = WsAction(kind: waNone, payload: "")

proc closeFrameBody*(code: int): string =
  ## 2-byte big-endian close code payload for a CLOSE frame.
  result = ""
  result.add char((code shr 8) and 0xFF)
  result.add char(code and 0xFF)

proc closeFrame*(code = 1000, reason = ""): string =
  ## a complete server→client CLOSE frame
  serializeFrame(opClose, closeFrameBody(code) & reason)

proc pongFrame*(payload: string): string =
  serializeFrame(opPong, payload)

when isMainModule:
  ## smoke: RFC 6455 §1.3 accept-key vector + a masked roundtrip
  doAssert wsAcceptKey("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
  let key = newMaskKey()
  let wire = serializeFrame(opText, "hello", masked = true, maskKey = key)
  var f: WsFrame
  let (st, consumed) = parseFrame(wire, 0, f)
  doAssert st == psOk and consumed == wire.len and f.masked and f.payload == "hello"
  echo "wsproto smoke OK"
