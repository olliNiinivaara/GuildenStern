import std/[posix]
import memorypool

proc memchr*(s: pointer, c: cint, n: csize_t): pointer {.importc, header: "<string.h>".} ## libc memchr — SIMD

const
  HEADER_TERMINATOR_LEN = 4

template buffer(): untyped =
  pool.slots[idx].p

proc findFirstLineEnd*(pool: ptr MemoryPool, idx: int, currentLen: int): int =
  ## memchr('\n') jumps in SIMD chunks to the next LF, then verify the preceding CR
  if currentLen < 2: return -1
  let b = pool.slots[idx].p
  let base = cast[uint](addr b[0])
  var pos = 0
  while pos < currentLen:
    let p = memchr(cast[pointer](base + pos.uint), '\n'.cint, (currentLen - pos).csize_t)
    if p == nil: return -1
    let j = int(cast[uint](p) - base)          # position of '\n'
    if j > 0 and b[j - 1] == '\r': return j + 1  # position after "\r\n"
    pos = j + 1
  return -1

proc findHeaderEnd*(pool: ptr MemoryPool, idx: int, currentStart, currentLen: int): int =
  ## memchr('\n') to the last LF of a candidate "\r\n\r\n", verify the 3 bytes before it
  if currentLen < HEADER_TERMINATOR_LEN: return -1
  let searchStart = max(0, currentStart - HEADER_TERMINATOR_LEN - 1)
  let b = pool.slots[idx].p
  let base = cast[uint](addr b[0])
  var pos = searchStart
  while pos < currentLen:
    let p = memchr(cast[pointer](base + pos.uint), '\n'.cint, (currentLen - pos).csize_t)
    if p == nil: return -1
    let j = int(cast[uint](p) - base)
    if j >= max(3, searchStart + 3) and b[j-1] == '\r' and b[j-2] == '\n' and b[j-3] == '\r':
      return j + 1                             # position after "\r\n\r\n"
    pos = j + 1
  return -1

proc parseRequestLine*(pool: ptr MemoryPool, idx: int, length: int): tuple[mStart, mLen, pStart, pLen: int] =
  ## Parse the request line into SPANS into the request buffer — zero allocation.
  ## Format: METHOD /path HTTP/1.1\r\n ; zero spans if unparseable.
  result = (0, 0, 0, 0)
  if length < 3: return
  var methodEnd = 0
  while methodEnd < length and buffer[methodEnd] != ' ' and buffer[methodEnd] != '\r' and buffer[methodEnd] != '\n':
    inc(methodEnd)
  if methodEnd == 0: return
  result.mLen = methodEnd
  var pathStart = methodEnd
  while pathStart < length and buffer[pathStart] == ' ': inc(pathStart)
  if pathStart >= length: return
  var pathEnd = pathStart
  while pathEnd < length and buffer[pathEnd] != ' ' and buffer[pathEnd] != '\r' and buffer[pathEnd] != '\n':
    inc(pathEnd)
  result.pStart = pathStart
  result.pLen = pathEnd - pathStart

# --- strict, line-anchored request header scanning (anti-smuggling) ---

func lowerByte(c: char): char {.inline.} =
  if c >= 'A' and c <= 'Z': chr(ord(c) + 32) else: c

iterator headerFieldLines(pool: ptr MemoryPool, idx: int, headerEnd: int): tuple[start, flen: int] {.raises: [].} =
  ## Field lines within [0, headerEnd): skips the request line, the empty
  ## terminator and obs-fold continuations; spans exclude the CRLF.
  ## Line-anchored: a field name cannot hide inside another header's value.
  let b = pool.slots[idx].p
  var pos = 0
  while pos < headerEnd and b[pos] != '\n': inc pos   # skip the request line
  inc pos
  while pos < headerEnd:
    var e = pos
    while e < headerEnd and b[e] != '\n': inc e
    var flen = e - pos
    if flen > 0 and b[pos + flen - 1] == '\r': dec flen
    if flen > 0 and b[pos] != ' ' and b[pos] != '\t':
      yield (pos, flen)
    pos = e + 1

proc hasHeaderField*(pool: ptr MemoryPool, idx: int, headerEnd: int, name: string): bool {.raises: [].} =
  ## Case-insensitive check whether header field `name` is present
  ## (line-anchored, see [headerFieldLines]).
  let b = pool.slots[idx].p
  for (start, flen) in headerFieldLines(pool, idx, headerEnd):
    if flen <= name.len: continue            # need at least name + ':'
    if b[start + name.len] != ':': continue
    var match = true
    for i in 0 ..< name.len:
      if lowerByte(b[start + i]) != lowerByte(name[i]): match = false; break
    if match: return true
  return false

const ContentLengthFieldName = "content-length"

proc parseContentLengthStrict*(pool: ptr MemoryPool, idx: int, headerEnd: int): int {.raises: [].} =
  ## Line-anchored Content-Length parsing (see [headerFieldLines]):
  ##   >= 0 — the declared body length (0 when absent); duplicate lines must
  ##          carry identical values (RFC 9110); clamped to 1_000_000_000
  ##   -1   — conflicting duplicates, empty value, non-digit or trailing junk
  result = 0
  var found = false
  let b = pool.slots[idx].p
  for (start, flen) in headerFieldLines(pool, idx, headerEnd):
    if flen <= ContentLengthFieldName.len: continue
    if b[start + ContentLengthFieldName.len] != ':': continue
    var match = true
    for i in 0 ..< ContentLengthFieldName.len:
      if lowerByte(b[start + i]) != ContentLengthFieldName[i]: match = false; break
    if not match: continue
    var v = 0
    var i = start + ContentLengthFieldName.len + 1
    let e = start + flen
    while i < e and (b[i] == ' ' or b[i] == '\t'): inc i   # OWS before the value
    var sawDigit = false
    while i < e and b[i] >= '0' and b[i] <= '9':
      sawDigit = true
      if v <= 999_999_999: v = v * 10 + (ord(b[i]) - ord('0'))
      else: v = 1_000_000_000               # clamp; caller rejects oversize
      inc i
    while i < e and (b[i] == ' ' or b[i] == '\t'): inc i   # OWS after the value
    if not sawDigit or i != e: return -1
    if found and result != v: return -1     # conflicting duplicates
    result = v
    found = true

proc methodEq(b: ptr UncheckedArray[char], start, len: int, lit: string): bool {.inline.} =
  len == lit.len and equalMem(b, unsafeAddr lit[0], len)

proc hasRequestBody*(b: ptr UncheckedArray[char], mStart, mLen: int): bool =
  ## Methods are assumed UPPERCASE (RFC 9110 convention)
  ## GET and HEAD do not have bodies (RFC 7231)
  not (methodEq(b, mStart, mLen, "GET") or methodEq(b, mStart, mLen, "HEAD") or
       methodEq(b, mStart, mLen, "DELETE") or methodEq(b, mStart, mLen, "OPTIONS") or
       methodEq(b, mStart, mLen, "TRACE") or methodEq(b, mStart, mLen, "CONNECT"))