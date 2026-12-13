## fileserve.nim — serve files from a directory inside ANY streamserver
## handler (replaces the old fileserver.nim module, whose FileServerObj
## existed only to carry `dir`). Uploads stream the request body slot by
## slot; downloads stream via sendfile(2). See examples/file_example.nim.
import std/[os, posix, strutils, random]
import stagelane, stern, socketer, sha1

var uploadSecret = block:
  ## MAC key for upload tokens. STERN_UPLOAD_SECRET env var, else a random
  ## per-boot value (dev mode — tokens still work, they just don't survive a
  ## restart).
  let e = getEnv("STERN_UPLOAD_SECRET")
  if e.len > 0: e else: $rand(high(int)) & $rand(high(int))

proc uploadToken*(name: string): string =
  ## Stateless resume token: SHA1(secret ++ name ++ secret) — a secret-prefix/
  ## suffix MAC (length-extension-safe). Recomputable by the server, unforgeable
  ## without the secret, no per-upload server state.
  let msg = uploadSecret & ":" & name & ":" & uploadSecret
  var ctx = newSha1State()
  ctx.update(msg.toOpenArray(0, msg.len - 1))
  result = ""
  for b in ctx.finalize():
    result.add toHex(b, 2)
  result = toLowerAscii(result)

proc parseContentRange*(s: string): tuple[start, finish, total: int, ok: bool] =
  ## Parse "bytes <start>-<finish>/<total|*>" from a Content-Range header value.
  if not s.startsWith("bytes "): return (0, 0, 0, false)
  let rest = s[6 ..< s.len]
  let slash = rest.find('/')
  if slash < 0: return (0, 0, 0, false)
  let rangePart = rest[0 ..< slash].strip
  let totalPart = rest[slash + 1 ..< rest.len].strip
  let dash = rangePart.find('-')
  if dash < 0: return (0, 0, 0, false)
  try:
    result.start = parseInt(rangePart[0 ..< dash])
    result.finish = parseInt(rangePart[dash + 1 ..< rangePart.len])
    result.total = if totalPart == "*": -1 else: parseInt(totalPart)
    result.ok = result.start >= 0 and result.finish >= result.start
  except ValueError:
    result = (0, 0, 0, false)

proc parseRange*(s: string): tuple[start, finish: int, ok: bool] =
  ## Parse "Range: bytes=<start>-" or "bytes=<start>-<finish>" (download resume).
  if not s.startsWith("bytes="): return (0, 0, false)
  let rest = s[6 ..< s.len].strip
  let dash = rest.find('-')
  if dash < 0: return (0, 0, false)
  try:
    result.start = parseInt(rest[0 ..< dash])
    let f = rest[dash + 1 ..< rest.len].strip
    result.finish = if f.len == 0: -1 else: parseInt(f)
    result.ok = result.start >= 0
  except ValueError:
    result = (0, 0, false)

proc serveFileRequest*(http: Http, dir: string, name = "", maxSize = -1) {.flow.} =
  ## GET /name            -> download dir/name via replyFile (Range/206, 404, 416)
  ## GET /name&probe=1    -> 200 + X-Upload-Offset: current size (404 if absent)
  ## POST /name           -> store body as dir/name; chunked/resumable via
  ##                         Content-Range (206 + append at offset). A resume
  ##                         (start > 0) must present X-Upload-Token ==
  ##                         HMAC(secret, name), issued on the first 201.
  ## `name` overrides the path basename (for ?name= style endpoints).
  ## maxSize >= 0 caps the declared Content-Range total -> 413.
  ## The name is reduced to a basename, so traversal can never escape `dir`.
  var nm = name
  if nm.len == 0:
    var path = $getPath(http)
    let q = path.find('?')
    if q >= 0: path = path[0 ..< q]          # strip query before basename
    let sl = path.rfind('/')
    nm = if sl >= 0: path[sl + 1 .. ^1] else: path
  if nm.len == 0 or nm == "." or nm == ".." or ".." in nm or '/' in nm:
    foreachBodyPart(http, part): discard part.len      # drain so reply() is allowed
    http.responsecode = 400
    reply(http, "bad filename", final = true)
    return
  let full = dir / nm
  let tok = uploadToken(nm)
  if isMethod(http, "GET"):
    if $getQueryParam(http, "probe") == "1":
      foreachBodyPart(http, part): discard part.len
      if fileExists(full):
        setResponseHeaders(http, [("X-Upload-Offset", $getFileSize(full))])
        reply(http, "offset " & $getFileSize(full), final = true)
      else:
        http.responsecode = 404
        reply(http, "no such file", final = true)
      return
    let rg = parseRange($getHeaderData(http, "Range"))
    foreachBodyPart(http, part): discard part.len      # drain body before replying
    replyFile(http, full, if rg.ok: rg.start else: 0, if rg.ok: rg.finish else: -1)
    return
  let cr = parseContentRange($getHeaderData(http, "Content-Range"))
  let resume = cr.ok and cr.start > 0
  if resume and toLowerAscii($getHeaderData(http, "X-Upload-Token")) != tok:
    foreachBodyPart(http, part): discard part.len
    http.responsecode = 401
    reply(http, "bad or missing upload token", final = true)
    return
  if maxSize >= 0 and cr.ok and cr.total > maxSize:
    foreachBodyPart(http, part): discard part.len
    http.responsecode = 413
    reply(http, "declared total exceeds maxSize " & $maxSize, final = true)
    return
  if resume and not fileExists(full):
    foreachBodyPart(http, part): discard part.len
    http.responsecode = 409
    reply(http, "no such file to resume", final = true)
    return
  if resume:
    # strict sequential resume only: the range must continue the file exactly —
    # a bogus start would sparse-fill or overwrite the middle (corruption)
    if cr.start != getFileSize(full).int:
      foreachBodyPart(http, part): discard part.len
      http.responsecode = 409
      reply(http, "range does not continue the file (have " & $getFileSize(full) & " bytes)", final = true)
      return
    if cr.finish - cr.start + 1 != http.contentlen:
      foreachBodyPart(http, part): discard part.len
      http.responsecode = 400
      reply(http, "Content-Range/Content-Length mismatch", final = true)
      return
  let flags = O_WRONLY or O_CREAT or (if resume: 0 else: O_TRUNC)
  let fd = posix.open(full.cstring, flags, 0o644)
  if fd < 0:
    foreachBodyPart(http, part): discard part.len
    http.responsecode = 500
    reply(http, "cannot open file", final = true)
    return
  var offset = if resume: cr.start else: 0
  var total = 0
  try:
    foreachBodyPart(http, part):
      var off = 0
      while off < part.len:
        let w = posix.pwrite(fd, addr part.p[off], part.len - off, Off(offset))
        if w <= 0: break
        off += w
        offset += w
      total += part.len
  finally:
    discard posix.close(fd)
  # foreachBodyPart raised on a mid-body abort -> partial file is kept,
  # sessionFlow logs + closes (same as the old fileserver behavior)
  if not isBodyComplete(http): return
  http.responsecode = if resume: 206 else: 201
  var hdrs = @[("X-Upload-Token", tok)]
  if resume:
    hdrs.add ("Content-Range", "bytes " & $cr.start & "-" & $(offset - 1) &
      "/" & (if cr.total >= 0: $cr.total else: "*"))
  setResponseHeaders(http, hdrs)
  reply(http, "uploaded " & $total & " bytes", final = true)
