import treiber
import std/[atomics, sysatomics]

type
  # BufferOverflow* = object of ValueError

  Span* = object
    ## a non-owning (ptr, len) VIEW into a buffer — what getPath/getHeaderData/
    ## readBodySpan return; valid only until the next read overwrites the buffer
    p*: ptr UncheckedArray[char]
    len*: int

  Slot* = object
    ## one fixed-size memory unit of the pool; a connection holds its index
    ## (http.slot) while processing a request, and the same memory is reused
    ## as the response out-buffer
    p*: ptr UncheckedArray[char]
    len*: int

  MemoryPool* = object
    slots*: seq[Slot]
    slotcapacity*: int
    freestack*: TreiberStack
    refs*: ptr UncheckedArray[Atomic[int]]
      ## per-slot refcount, used ONLY by the websocket outbound path
      ## (acquireSlotRef/shareSlot/releaseSlotRef below). streamserver's
      ## acquireSlot/releaseSlot never touch this — the HTTP hot path is
      ## unchanged (see wsdesign.md).

proc putStr*(slot: var Slot, s: string) {.inline.} =
  if s.len > 0:
    copyMem(addr slot.p[slot.len], unsafeAddr s[0], s.len)
    slot.len += s.len

proc putInt*(slot: var Slot, v: int) {.inline.} =
  ## append decimal digits at slot.len — no heap string (stagehttp putInt pattern)
  var tmp: array[20, char]
  var i = 20
  var x = v
  if x == 0:
    slot.p[slot.len] = '0'
    inc slot.len
    return
  while x > 0:
    dec i
    tmp[i] = char(ord('0') + (x mod 10))
    x = x div 10
  copyMem(addr slot.p[slot.len], addr tmp[i], 20 - i)
  slot.len += 20 - i

proc putHex*(slot: var Slot, v: int) {.inline.} =
  ## append minimal-digit hex at slot.len — no heap string (stagehttp chunk pattern)
  const hexChars = "0123456789ABCDEF"
  var tmp: array[16, char]
  var k = 16
  var x = v
  if x == 0:
    slot.p[slot.len] = '0'
    inc slot.len
    return
  while x > 0:
    dec k
    tmp[k] = hexChars[x and 15]
    x = x shr 4
  copyMem(addr slot.p[slot.len], addr tmp[k], 16 - k)
  slot.len += 16 - k

proc newMemoryPool*(poolsize: int, slotcapacity: int): ptr MemoryPool =
  result = createShared(MemoryPool)
  result.slotcapacity = slotcapacity
  result.slots = newSeq[Slot](poolsize)
  for i in 0..<poolsize:
    result.slots[i].p = cast[ptr UncheckedArray[char]](allocShared(slotcapacity))
  result.freestack = newTreiberStack(poolsize)
  for i in 0..<poolsize:
    result.freestack.push(i)
  result.refs = cast[ptr UncheckedArray[Atomic[int]]](allocShared0(sizeof(Atomic[int]) * poolsize))

proc acquireSlot*(pool: ptr MemoryPool): int =
  {.gcsafe.}:
    result = pool.freestack.pop()
    if result > -1:
      pool.slots[result].len = 0

proc releaseSlot*(pool: ptr MemoryPool, idx: int) {.gcsafe.} =
  {.gcsafe.}:
    pool.freestack.push(idx)

# --- websocket shared-slot refcounting (NOT used by the HTTP hot path) ---

proc acquireSlotRef*(pool: ptr MemoryPool): int =
  ## like acquireSlot, but the slot starts with refcount 1 for the caller
  result = acquireSlot(pool)
  if result > -1:
    pool.refs[result].store(1, moRelaxed)

proc shareSlot*(pool: ptr MemoryPool, idx: int) =
  ## one more queue entry references this slot (broadcast fan-out)
  if idx > -1:
    discard pool.refs[idx].fetchAdd(1, moRelaxed)

proc releaseSlotRef*(pool: ptr MemoryPool, idx: int) =
  ## drop one reference; the slot returns to the pool only at 0
  if idx > -1 and pool.refs[idx].fetchSub(1, moRelaxed) == 1:
    pool.freestack.push(idx)

proc hasMemory*(pool: ptr MemoryPool): bool =
  ## true when at least one slot is free
  not pool.freestack.isEmpty()

proc freeCount*(pool: ptr MemoryPool): int =
  ## approximate number of free slots (ABA tag makes the exact count fuzzy)
  int(atomicLoadN(addr pool.freestack.head, ATOMIC_RELAXED) shr 32)
