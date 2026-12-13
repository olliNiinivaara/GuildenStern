## formdata.nim — consume HTML form submissions (multipart/form-data and
## application/x-www-form-urlencoded) as (name, value) pairs.
## Design: specs/formdata-api.md. Iteration is a TEMPLATE (like foreachBodyPart),
## not a real iterator: a real iterator's body cannot suspend in stagelane v0.3
## (the flow transform snapshots arbitrary iterators), but the body read must
## park — so the template expands to a plain while loop inside the caller's
## {.flow.} proc.
import std/strutils
import stagelane
import memorypool, stern, socketer

proc isFormData*(http: Http): bool =
  ## content-type is multipart/form-data or application/x-www-form-urlencoded
  let ct = $getHeaderData(http, "Content-Type")
  ct.contains("multipart/form-data") or ct.contains("application/x-www-form-urlencoded")

proc hexVal(c: char): int {.inline.} =
  case c
  of '0'..'9': ord(c) - 48
  of 'a'..'f': ord(c) - 87
  of 'A'..'F': ord(c) - 55
  else: -1

proc percentDecode(s: string): string =
  result = newStringOfCap(s.len)
  var i = 0
  while i < s.len:
    if s[i] == '%' and i + 2 < s.len:
      let hi = hexVal(s[i+1]); let lo = hexVal(s[i+2])
      if hi >= 0 and lo >= 0:
        result.add char(hi * 16 + lo); inc i, 3; continue
    if s[i] == '+': result.add ' '
    else: result.add s[i]
    inc i

proc extractBoundary(ct: string): string =
  ## boundary parameter of a multipart/form-data content-type (quoted or bare)
  const key = "boundary="
  let i = ct.find(key)
  if i < 0: raise newException(SocketError, "multipart content-type without boundary")
  var b = ct[i + key.len .. ^1]
  if b.len > 0 and b[0] == '"':
    let e = b.find('"', 1)
    b = if e > 0: b[1 ..< e] else: b[1 .. ^1]
  if b.len == 0: raise newException(SocketError, "empty multipart boundary")
  b

proc parseDisposition(hdrs: string): tuple[name, filename: string] =
  ## Content-Disposition: form-data; name="x"; filename="y" (quoted-string scan)
  result = ("", "")
  for line in hdrs.split("\r\n"):
    if line.toLowerAscii().startsWith("content-disposition:"):
      var rest = line[line.find(':') + 1 .. ^1]
      for part in rest.split(';'):
        let p = part.strip()
        if p.toLowerAscii().startsWith("name="):
          result.name = p[5 .. ^1].strip(leading = true, chars = {'"'})
          if result.name.endsWith('"'): result.name = result.name[0 ..< ^1]
        elif p.toLowerAscii().startsWith("filename="):
          result.filename = p[9 .. ^1].strip(leading = true, chars = {'"'})
          if result.filename.endsWith('"'): result.filename = result.filename[0 ..< ^1]

template foreachFormField*(http: Http, name, value: untyped, body: untyped) =
  ## THE api: yields (name, value) string pairs for either form encoding.
  ##   urlencoded: percent-decoded k=v pairs.
  ##   multipart:  name = Content-Disposition name; text fields yield their
  ##               body as value (accumulated across slot boundaries);
  ##               file parts yield the filename as value (use the raw part
  ##               stream for file content — a value must fit in memory).
  ## Drives the body read itself (parks in readBodySpan); raises SocketError
  ## on a truncated body. `name`/`value` are the caller's identifiers for the
  ## current pair (owned strings — safe to keep).
  let ct = $getHeaderData(http, "Content-Type")
  if ct.contains("application/x-www-form-urlencoded"):
    var raw = ""
    foreachBodyPart(http, part):
      raw.add $part
    for pair in raw.split('&'):
      if pair.len == 0: continue
      let eq = pair.find('=')
      let name = if eq < 0: percentDecode(pair) else: percentDecode(pair[0 ..< eq])
      let value = if eq < 0: "" else: percentDecode(pair[eq + 1 .. ^1])
      body
  elif ct.contains("multipart/form-data"):
    let delim = "--" & extractBoundary(ct)
    var buf = ""          # unconsumed bytes (carry + current chunk)
    var phase = 0         # 0 = seek delimiter, 1 = part headers, 2 = part body
    var curName, curFilename = ""
    var curValue = ""
    var finished = false
    while not finished:
      let chunk = readBodySpan(http)
      if chunk.len == 0:
        if not isBodyComplete(http):
          raise newException(SocketError, "incomplete body: " & $http.bodyReceived &
                             "/" & $http.contentlen & " bytes")
        break
      buf.add $chunk      # copy — the slot is overwritten by the next read
      # consume as much as possible, keep a tail that may hold a split delimiter
      while true:
        if phase == 0:
          let i = buf.find(delim)
          if i < 0:
            if buf.len > delim.len + 4: buf = buf[buf.len - (delim.len + 4) .. ^1]
            break
          buf = buf[i + delim.len .. ^1]
          if buf.startsWith("--"): finished = true; break
          if buf.startsWith("\r\n"): buf = buf[2 .. ^1]; phase = 1
          else: raise newException(SocketError, "malformed multipart: bad delimiter")
        elif phase == 1:
          let i = buf.find("\r\n\r\n")
          if i < 0:
            if buf.len > 65536: raise newException(SocketError, "oversized part headers")
            break   # wait for more data (headers are small)
          let (n, f) = parseDisposition(buf[0 ..< i])
          curName = n; curFilename = f; curValue = ""
          buf = buf[i + 4 .. ^1]
          phase = 2
        else:
          let i = buf.find("\r\n" & delim)
          if i < 0:
            let keep = 2 + delim.len
            if buf.len > keep:
              curValue.add buf[0 ..< buf.len - keep]
              buf = buf[buf.len - keep .. ^1]
            break
          curValue.add buf[0 ..< i]
          buf = buf[i + 2 + delim.len .. ^1]
          let name = curName
          let value = if curFilename.len > 0: curFilename else: curValue
          body
          if buf.startsWith("--"): finished = true; break
          if buf.startsWith("\r\n"): buf = buf[2 .. ^1]; phase = 1
          else: raise newException(SocketError, "malformed multipart: bad part end")
  else:
    raise newException(SocketError, "not a form content-type: " & ct)

proc formField*(http: Http, name: string): string {.flow.} =
  ## convenience: first value for `name`, "" if absent
  ## (no `break` here — inside the template body a break would only exit the
  ## scanner's inner loop, not the read loop)
  result = ""
  var found = false
  foreachFormField(http, fn, fv):
    if not found and fn == name:
      result = fv
      found = true
