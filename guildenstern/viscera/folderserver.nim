import std/[os, strutils, algorithm]   # main CLI/dev-file-browser only
import std/times as stdtimes
import stern, socketer, fileserve, stagelane

type Entry = object
  name: string
  isDir: bool
  size: int64
  mtime: stdtimes.Time

proc cmpEntries(a, b: Entry): int =
  if a.isDir != b.isDir:
    return if a.isDir: -1 else: 1
  if a.name < b.name: -1
  elif a.name > b.name: 1
  else: 0

proc hexDigit(c: char): int =
  case c
  of '0'..'9': ord(c) - ord('0')
  of 'a'..'f': ord(c) - ord('a') + 10
  of 'A'..'F': ord(c) - ord('A') + 10
  else: -1

proc decodeUrlPath(raw: string): tuple[ok: bool, parts: seq[string]] =
  var decoded = newStringOfCap(raw.len)
  var i = 0
  while i < raw.len:
    let c = raw[i]
    if c == '%':
      if i + 2 >= raw.len: return (false, @[])
      let hi = hexDigit(raw[i + 1])
      let lo = hexDigit(raw[i + 2])
      if hi < 0 or lo < 0: return (false, @[])
      let b = char(hi * 16 + lo)
      if b == '\0' or b == '\r' or b == '\n': return (false, @[])
      decoded.add b
      i += 3
    else:
      if c == '\0' or c == '\r' or c == '\n': return (false, @[])
      decoded.add c
      inc i
  if decoded.len == 0 or decoded[0] != '/': return (false, @[])
  var parts: seq[string] = @[]
  for comp in decoded.split('/'):
    if comp.len == 0 or comp == ".": continue
    if comp == "..": return (false, @[])
    parts.add comp
  (true, parts)

proc urlEncodeSegment(s: string): string =
  const unreserved = {'A'..'Z', 'a'..'z', '0'..'9', '-', '.', '_', '~'}
  for c in s:
    if c in unreserved: result.add c
    else:
      result.add '%'
      result.add toHex(ord(c), 2)

proc encodedDirPath(parts: seq[string]): string =
  result = "/"
  for p in parts:
    result.add urlEncodeSegment(p)
    result.add '/'

proc htmlEscape(s: string): string =
  result = newStringOfCap(s.len)
  for c in s:
    case c
    of '&': result.add "&amp;"
    of '<': result.add "&lt;"
    of '>': result.add "&gt;"
    of '"': result.add "&quot;"
    of '\'': result.add "&#39;"
    else: result.add c

proc handleFolderRequest*(http: Http) {.flow.} =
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
  # Drain any (unusual) GET body up front so reply()/setResponseHeaders are allowed.
  foreachBodyPart(http, part): discard part.len

  var rawPath = $getPath(http)
  let q = rawPath.find('?')
  if q >= 0: rawPath = rawPath[0 ..< q]
  let dec = decodeUrlPath(rawPath)
  if not dec.ok:
    http.responsecode = 400
    reply(http, "bad path\n", final = true)
    return

  var full = getCurrentDir()
  for comp in dec.parts: full = full / comp
  var info: FileInfo
  try:
    info = getFileInfo(full)
  except OSError:
    http.responsecode = 404
    reply(http, "not found\n", final = true)
    return

  if info.kind == pcDir or info.kind == pcLinkToDir:
    # Always list directories (even if index.html exists); click files to view.
    let baseUrl = encodedDirPath(dec.parts)
    var relDisplay = "/" & dec.parts.join("/")
    if dec.parts.len > 0: relDisplay.add '/'
    let title = htmlEscape(relDisplay)
    var body = "<!doctype html><meta charset=\"utf-8\"><title>index of " & title &
               "</title><style>body{font-family:monospace}td{padding:2px 14px 2px 0}</style>" &
               "<h1>index of " & title & "</h1><p>" & htmlEscape(full) & "</p><table>"
    if dec.parts.len > 0:
      let parentParts = dec.parts[0 ..< dec.parts.len - 1]
      body.add "<tr><td><a href=\"" & encodedDirPath(parentParts) &
               "\">../</a></td><td></td><td></td></tr>"
    var entries: seq[Entry] = @[]
    for kind, p in walkDir(full):
      let nm = p.extractFilename
      if nm.len == 0 or nm == "." or nm == "..": continue
      var isDir = kind in {pcDir, pcLinkToDir}
      var sz: int64 = 0
      var mt: stdtimes.Time
      try:
        if not isDir: sz = getFileSize(p)
        mt = getLastModificationTime(p)
      except OSError:
        discard
      entries.add Entry(name: nm, isDir: isDir, size: sz, mtime: mt)
    entries.sort(cmpEntries)
    for e in entries:
      let suffix = if e.isDir: "/" else: ""
      let href = baseUrl & urlEncodeSegment(e.name) & suffix
      let label = htmlEscape(e.name & suffix)
      let sizeStr = if e.isDir: "-" else: $e.size
      let mtStr = stdtimes.format(e.mtime, "yyyy-MM-dd HH:mm")
      body.add "<tr><td><a href=\"" & href & "\">" & label & "</a></td><td>" &
               sizeStr & "</td><td>" & mtStr & "</td></tr>"
    body.add "</table>"
    setResponseHeaders(http, [("Content-Type", "text/html; charset=utf-8"),
                              ("Cache-Control", "no-store")])
    reply(http, body, final = true)
    return

  # regular file: serve via replyFile (Range/206, 404, 416), no browser caching
  let rg = parseRange($getHeaderData(http, "Range"))
  replyFile(http, full, if rg.ok: rg.start else: 0, if rg.ok: rg.finish else: -1,
            headers = @[("Cache-Control", "no-store")])


