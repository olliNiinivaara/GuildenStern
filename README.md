# GuildenStern

Modular multithreading CPS-based HTTP/1.1 + WebSocket servers for Nim 2.2+ and Linux 5.19+.

## User Guide

https://olliniinivaara.github.io/GuildenStern/index.html

## Hello world

```nim
import streamserver
proc handleRequest(http: Http) {.flow.} = http.reply "hello world"
startStreamServer(8080, handleRequest)
waitForShutdown()
```
## Release notes, 10.1.0 (2026-12-26)
- Improved logging, error handing, and error codes
- Custom work thread dispatcher instead of kernel-driven. Of little practical value, but makes Guildenstern competitive in wrk -style ("idle revving") benchmarks
- Other minor improvements here and there

## Release notes, 10.0.0 (2026-12-20)
- this is a major rewrite with streamserver and wsserver replacing and deprecating all previous servers
- due to io_uring, only Linux is supported from now on
- new user guide available
- migration guide in user guide, old servers still work as usual, so transfer is smooth
